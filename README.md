# SAHANet cross-domain NIR regression

This repository provides a PyTorch implementation of SAHANet for cross-domain near-infrared (NIR) regression. The model combines a CBAM-ResNet-1D feature extractor, adversarial domain alignment, histogram norm alignment (HNA), and label-efficient target-domain regression calibration.

## Requirements

- Python 3.8+
- numpy
- scipy
- scikit-learn
- torch

Install the required packages with:

```bash
pip install numpy scipy scikit-learn torch
```

## Data format

Input data should be stored as MATLAB `.mat` files. The spectra should be preprocessed before training according to the preprocessing procedure described in the manuscript.

Required files:

- `data/source_labelled.mat`: labelled source-domain spectra. Supported fields include `X` and `Y`.
- `data/target_unlabelled.mat`: unlabelled target-domain spectra. Supported fields include `X`.
- `data/target_labelled_5.mat`, `data/target_labelled_10.mat`, or `data/target_labelled_15.mat`: labelled target-domain calibration, validation, and test data.

The target labelled file can contain:

- `X_cal`, `Y_cal`: labelled target calibration samples.
- `X_val`, `Y_val`: target validation samples.
- `X_test`, `Y_test`: independent target test samples.

An optional source validation file can be provided using `--source-val`. If this file is provided, Stage 1 early stopping is based on source validation RMSE. If it is not provided, Stage 1 uses source training loss for early stopping.

## Example

```bash
python train_sahanet_cross_domain.py \
  --source-labelled data/source_labelled.mat \
  --source-val data/source_val.mat \
  --target-unlabelled data/target_unlabelled.mat \
  --target-labelled data/target_labelled_15.mat \
  --target-percent 15 \
  --seed 42 \
  --output results/sahanet_seed42_15.csv \
  --model-output models/sahanet_seed42_15.pt
```

For repeated experiments, run the script with different random seeds and summarize the output CSV files as mean ± standard deviation.

## Notes

Stage 1 learns an attention-enhanced and domain-aligned spectral representation using labelled source spectra and unlabelled target spectra. Stage 2 freezes the feature extractor and updates only the regression head using limited labelled target-domain samples.

The released script is intended for reproducible training with user-prepared data splits. It does not redistribute the experimental datasets.
