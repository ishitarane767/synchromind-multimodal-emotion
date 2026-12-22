# Synchromind — Multimodal Emotion Recognition (EEG + Audio + Face)

> Recognising emotion from synchronised EEG, speech and facial-video features with temporal BiLSTM-attention encoders and contrastive cross-modal alignment.

## Overview
Emotion shows up differently in brain activity, voice and facial expression, and each signal is noisy on its own. Synchromind models the **temporal dynamics** of all three modalities, aligns them in a shared embedding space, and fuses them for classification.

## Context & attribution
- Design, implementation and experiments are my own.
- Data: the **PME4** multimodal emotion dataset, used via Kaggle. It is not redistributed here.

## Data
Each trial provides processed EEG (1 kHz), audio MFCCs (`20_10` or `100_50` variants) and per-frame VGG16 face features (7×7×512). Only trials with all three modalities are used, with a stratified 80/20 train/test split (seed 7).

## Method
| Branch | Architecture |
|---|---|
| EEG | Conv1D → **BiLSTM** → temporal attention pooling → projection head |
| Audio | **BiLSTM** over MFCC frames → temporal attention pooling → projection head |
| Face | spatial attention over the 7×7 grid per frame → **BiLSTM** → temporal attention pooling → projection head |
| Fusion | concatenated embeddings → MLP classifier |

- **Loss:** cross-entropy plus a contrastive alignment term that pulls a trial's three modality embeddings together.
- **Engineering:** AMP mixed precision, padding and collation for variable-length sequences, best-checkpoint saving, safe DataLoader settings for Kaggle.
- **Preprocessing:** the dataset paper's EEG and audio preprocessing is reproduced and visualised.

## Results
From the notebook output:
- **Test accuracy: 79.15%**. A per-class classification report and confusion matrix are in the notebook.
- Final training accuracy is around 92–94%.

## Repository structure
```
notebooks/
  synchromind_emotion_recognition.ipynb
README.md
```

## Getting started
Run the notebook on Kaggle (GPU) with the PME4 dataset attached, or set `CFG.DATA_ROOT` and `CFG.CSV_PATH` to a local copy.
```bash
pip install torch librosa soundfile scikit-learn pandas matplotlib tqdm torchinfo
```

## Limitations & next steps
- The best checkpoint is chosen by training loss, and there is no validation split. Validation-based selection would give a less optimistic estimate.
- The split is random by trial. A subject-independent split would test generalisation to new people.
- Next: per-modality ablations, cross-subject evaluation, frame-level emotion trajectories.

## Tech stack
PyTorch · librosa · soundfile · scikit-learn · NumPy/pandas · Matplotlib
