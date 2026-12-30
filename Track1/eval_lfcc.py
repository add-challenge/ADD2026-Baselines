from comet_ml import Experiment
from tqdm import tqdm
from sklearn.metrics import roc_curve
from scipy.optimize import brentq
from scipy.interpolate import interp1d
import time
import os
import argparse
import csv
import yaml
import numpy as np

import torch
import torch.nn as nn
from torch.utils import data
# import AM_lcnn
from AM_lcnn_with_bn import LightCNN_9Layers
#from g_spec_CNN_c_bc import spec_CNN

def balance_classes(lines_small, lines_big, np_seed):
        '''
        Balance number of sample per class.
        Designed for Binary(two-class) classification.
        '''

        len_small_lines = len(lines_small)
        len_big_lines = len(lines_big)
        idx_big = list(range(len_big_lines))

        np.random.seed(np_seed)
        np.random.shuffle(lines_big)
        new_lines = lines_small + lines_big[:len_small_lines]
        np.random.shuffle(new_lines)
        #print(new_lines[:5])

        return new_lines


def get_utt_list(src_dir, dir_meta):
        '''
        Designed for ASVspoof2019 LA
        '''
        l_utt = []
        d_meta = {}

        with open(dir_meta, 'r', encoding='utf-8-sig', newline='') as f:
                reader = csv.DictReader(f)
                if reader.fieldnames != ['file_id', 'label']:
                        raise ValueError('Expected file_id,label in ' + dir_meta)
                for row in reader:
                        key = row['file_id'] + '.npy'
                        if row['label'] not in ('genuine', 'impersonation'):
                                raise ValueError('Unknown label for ' + key)
                        if not os.path.isfile(os.path.join(src_dir, key)):
                                raise FileNotFoundError(os.path.join(src_dir, key))
                        d_meta[key] = 1 if row['label'] == 'genuine' else 0
                        l_utt.append(key)


        '''''''''''
        for r, ds, fs in os.walk(src_dir):
                for f in fs:
                        if f[-3:] != 'npy': continue
                        l_utt.append(f.split('.')[0])
        print(l_utt)
        '''''''''
        
        return l_utt, d_meta

def split_genSpoof(l_in, dir_meta, return_dic_meta = False):
        l_gen, l_spo = [], []
        d_meta = {}

        with open(dir_meta, 'r') as f:
                l_meta = f.readlines()
        for line in l_meta:
                key, label = line.strip().split(' ')
                d_meta[key] = 1 if label == '0' else 0

        for k in d_meta.keys():
                if d_meta[k] == 1:
                        l_gen.append(k)
                else:
                        l_spo.append(k)

        if return_dic_meta:
                return l_gen, l_spo, d_meta
        else:
                return l_gen, l_spo


class Dataset_ASVspoof2019_LA(data.Dataset):
        def __init__(self, list_IDs, labels, nb_time, base_dir):
                '''
                self.list_IDs   : list of strings (each string: utt key)
                self.labels             : dictionary (key: utt key, value: label integer)
                self.nb_time    : integer, the number of timesteps for each mini-batch
                '''
                self.list_IDs = list_IDs
                self.labels = labels
                self.nb_time = nb_time
                self.base_dir = base_dir


        def __len__(self):
                return len(self.list_IDs)


        def __getitem__(self, index):
                ID = self.list_IDs[index]
                X = np.load(self.base_dir + ID)

                #print(X.shape)
                #exit()
                #X = X[:,np.newaxis]
                # X = X.T

                nb_time = X.shape[0]
                if nb_time > self.nb_time:
                        start_idx = np.random.randint(low = 0,
                                high = nb_time - self.nb_time)
                        X = X[start_idx:start_idx+self.nb_time, :]
                elif nb_time < self.nb_time:
                        nb_dup = int(self.nb_time / nb_time) + 1
                        X = np.tile(X, (nb_dup, 1))[:self.nb_time, :]
                #print(X.shape)

                y = self.labels[ID]
                X = X.astype('float32')
                return X, y, ID


if __name__ == '__main__':
        cli = argparse.ArgumentParser(description='Evaluate the original LFCC/LightCNN model.')
        cli.add_argument('--features', help='LFCC directory relative to this baseline directory')
        cli.add_argument('--manifest', help='Unlabeled file_id,filename CSV for prediction')
        cli.add_argument('--checkpoint', help='Model checkpoint, relative to this baseline directory')
        cli.add_argument('--output', default='outputs/prediction.csv')
        args = cli.parse_args()
        os.chdir(os.path.dirname(os.path.abspath(__file__)))
	#load yaml file & set comet_ml config
        _abspath = os.path.abspath(__file__)
        dir_yaml = os.path.splitext(_abspath)[0] + '.yaml'
        with open(dir_yaml, 'r') as f_yaml:
                parser = yaml.load(f_yaml,Loader=yaml.FullLoader)
        experiment = Experiment(api_key="YOUR API KEY",
                project_name="YOUR_PROJECT_NAME", workspace="YOUR_WORKSPACE_NAME",
                disabled = bool(parser['comet_disable']))
        experiment.set_name(parser['name'])
        #set save directory
        save_dir = parser['save_dir'] + parser['name'] + '/'
        if not os.path.exists(save_dir):
                os.makedirs(save_dir)
        if not os.path.exists(save_dir  + 'results/'):
                os.makedirs(save_dir + 'results/')
        if not os.path.exists(save_dir  + 'models/'):
                os.makedirs(save_dir + 'models/')

        #device setting
        cuda = torch.cuda.is_available()
        device = torch.device('cuda:%s'%parser['gpu_idx'][0] if cuda else 'cpu')
        if cuda:
                torch.cuda.set_device(device)
#define model
        best_model = model = LightCNN_9Layers().to(device)
        # best_model = model = LightCNN_9Layers().to(device)
        print(best_model)
        best_model.load_state_dict(torch.load(args.checkpoint or parser['checkpoint'], map_location=device, weights_only=True))
	
        #l_gen_eval, l_spo_eval, d_label_eval = split_genSpoof(dir_meta = parser['dir_meta_eval'], return_dic_meta = True)
        #l_eval_utt = balance_classes(l_gen_eval, l_spo_eval, 0) #for speed-up only
        #del l_gen_eval, l_spo_eval
        if args.features:
                parser['DB'] = ''
                parser['DB_eval'] = args.features.rstrip('/\\') + os.sep
        if args.manifest:
                with open(args.manifest, 'r', encoding='utf-8-sig', newline='') as f:
                        reader = csv.DictReader(f)
                        if reader.fieldnames != ['file_id', 'filename']:
                                raise ValueError('Expected file_id,filename in ' + args.manifest)
                        l_eval = [row['file_id'] + '.npy' for row in reader]
                d_label_eval = {key: 0 for key in l_eval}
                for key in l_eval:
                        if not os.path.isfile(os.path.join(parser['DB'] + parser['DB_eval'], key)):
                                raise FileNotFoundError(os.path.join(parser['DB'] + parser['DB_eval'], key))
        else:
                l_eval, d_label_eval = get_utt_list(parser['DB'] + parser['DB_eval'], dir_meta = parser['dir_meta_eval'])
        print(len(l_eval))
        print(len(d_label_eval))
        evalset = Dataset_ASVspoof2019_LA(list_IDs = l_eval,
                labels = d_label_eval,
                nb_time = parser['nb_time'],
                base_dir = parser['DB'] + parser['DB_eval'])
        evalset_gen = data.DataLoader(evalset,
                batch_size = parser['batch_size'],
                shuffle = False,
                drop_last = False,
                num_workers = 0)
        #assert best_model.forward_mode == 'cnn'
        if bool(parser['do_lr_dec']): lr_scheduler.bnfp()
        print('len', len(evalset))
        best_model.eval()
        with torch.set_grad_enabled(False):
                with tqdm(total = len(evalset_gen), ncols = 70) as pbar:
                        name = []
                        y_score = [] # score for each sample
                        genuine_scores = []
                        y = [] # label for each sample 
                        for m_batch, m_label, m_id in evalset_gen:
                                m_batch, m_labels = m_batch.to(device), m_label.to(device)
                                y.extend(list(m_label))
                                #y_hat = np.array(y)
                                #print(y_hat.shape)
                                #print(y)
                                start = time.time()
                                out = best_model(m_batch)
                                end = time.time()
                                #print(out.shape)
                                y_score.extend(out.cpu().detach().numpy()[:,0]) #>>> (16, 64?)
                                genuine_scores.extend(torch.softmax(out, dim=1)[:, 1].cpu().tolist())
                                #y_hat = np.array(y_score)
                                #print(y_score)
                                pbar.update(1)
                                nnet = end - start
                                #print('nnet time:', nnet)
                                name.extend(m_id)
                #calculate EER
                f_res = open(save_dir + 'results/test_result.txt', 'w')
                for _s, _t,_name in zip(y, y_score,name):
                        f_res.write('{name} {target}\n'.format(target=_t,name=_name))
                f_res.close()
                os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
                with open(args.output, 'w', encoding='utf-8', newline='') as f:
                        writer = csv.writer(f, lineterminator='\n')
                        writer.writerow(('file_id', 'score'))
                        writer.writerows((key.removesuffix('.npy'), '%.10f' % score)
                                         for key, score in zip(name, genuine_scores))
                print('prediction:', args.output, 'rows:', len(name))
                
                if not args.manifest:
                        fpr, tpr, thresholds = roc_curve(y, y_score, pos_label=0)
                        eer = brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
                        thresh = interp1d(fpr, thresholds)(eer)
                        print("eer:", eer, "thresh:", thresh)

# 
# eer: 0.499738082765516 thresh: 5.0640826225290265
