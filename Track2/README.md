# Track 2 · EADD: Explainable Audio Deepfake Detector

EADD is the ADD 2026 Track 2 baseline. It fine-tunes Qwen2.5-Omni-7B to classify audio as real or fake and explain its decision in text. The model generates an XML response with acoustic evidence and a decision. The submission exporter turns that response into a label and a text explanation.

## Code layout

- `prepare_data.py` converts the released WAVs and annotations into ms-swift JSONL. It also builds inference prompts from a directory of WAVs.
- `train.sh` runs full supervised fine-tuning with ms-swift.
- `infer.sh` runs inference from a fine-tuned checkpoint and calls `export_submission.py`.
- `export_submission.py` takes the label from `<Decision>` and the explanation text from `<Evidence>`.
- `eval_add2026.py` evaluates predictions against labeled references and reports detection accuracy and the detection-gated BERTScore.

## Setup

The released environment uses Linux, Python 3.11, and PyTorch 2.6.0 with CUDA 12.4. The training script is configured for four 80 GB GPUs. Run commands from `Track2/`.

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Download the original [Qwen/Qwen2.5-Omni-7B base model](https://huggingface.co/Qwen/Qwen2.5-Omni-7B):

```bash
hf download Qwen/Qwen2.5-Omni-7B --local-dir models/Qwen2.5-Omni-7B
```

Download the Track 2 dataset from Zenodo. Place the train and development WAVs in `data/train/` and `data/dev/`. Place the released `train_labels.jsonl` and `dev_labels.jsonl`, with their XML explanations, in `data/labels/`. [Track 2 dataset on Zenodo](https://doi.org/10.5281/zenodo.25707598)

## Train and obtain the baseline weights

The fine-tuned weights are generated from the base model and the released Track 2 train and development splits. The repository contains the training recipe.

```bash
MODEL="$PWD/models/Qwen2.5-Omni-7B" CUDA_VISIBLE_DEVICES=0,1,2,3 bash train.sh
```

The recipe runs three epochs using BF16, DeepSpeed ZeRO-2, and an effective training batch size of 32. It evaluates and saves every 50 steps and uses development loss to select the best checkpoint. After training, use `runs/track2/<run>/best`, which points to the selected full checkpoint. Keep the entire checkpoint directory, including its configuration, processor, tokenizer, and weight shards. The original baseline selected `checkpoint-750`; use the development-selected checkpoint from your own run.

## Run inference and evaluate

Set `BEST_CHECKPOINT` to the `best` path from your run:

```bash
BEST_CHECKPOINT='runs/track2/<run>/best'
bash infer.sh "$BEST_CHECKPOINT" data/dev outputs/dev
python eval_add2026.py outputs/dev/prediction.jsonl \
    --subset data/labels/dev_labels.jsonl \
    --out-json outputs/dev/scores.json
```

Inference saves the model's XML responses in `raw_predictions.jsonl` and the submission-ready records in `prediction.jsonl`. Each exported record has `file_id`, `label` (`real` or `fake`), and `explanation`.

The evaluation score averages explanation BERTScore F1 separately for real and fake audio, with zero credit for incorrect decisions. It then averages the two class scores and scales the result to 100. The first scoring run may download `roberta-large`. Use `--bert-device cpu` to score on CPU or `--no-bert` for a classification-only check.

For test inference, use the test WAV directory and a fresh output directory. For CodaBench, place `prediction.jsonl` at the root of the submission ZIP.
