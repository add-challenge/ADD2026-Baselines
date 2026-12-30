# ADD 2026 Baselines

This repository contains the official baselines for the ADD 2026 Challenge. For challenge details, visit the [official website](http://addchallenge.cn/add2026).

- [Track 1 · AIDN](Track1/) — Audio Impersonation Detection Network. An LFCC–LightCNN system that scores whether a recording is genuine or a human impersonation. Includes the released checkpoints.
- [Track 2 · EADD](Track2/) — Explainable Audio Deepfake Detector. A Qwen2.5-Omni system that predicts whether audio is real or fake and produces a text explanation. The track README explains how to obtain the base model and train the baseline.

The train, development, and test archives are available on Zenodo. [Track 1 dataset](https://doi.org/10.5281/zenodo.25707494) · [Track 2 dataset](https://doi.org/10.5281/zenodo.25707598)

Each track has its own setup, training, and evaluation instructions.
