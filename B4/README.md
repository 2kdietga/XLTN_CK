# B4: isolated-word MFCC + GMM-HMM

B4 is a standalone word-recognition pipeline. It has its own configuration, MFCC feature chain, GMM-HMM models, speaker-separated CV, grid search, evaluation, and visualization. It uses only low-level shared helpers from `common` for dataset metadata, MFCC numerics, and B4 Silero VAD; it does not import B3 modules.

## Structure

```text
B4/
  configs/base_grid.json
  features/                 MFCC, delta, and feature pipeline
  models/                   GMM-HMM, fast emissions, Bakis variant
  training/
    cross_validation.py     GroupKFold by speaker
    optimization.py         grid search for states and mixtures
  config.py
  data.py                   word labels, Silero trimming, feature cache
  evaluation.py             test evaluation and OOF diagnostics
  state_analysis.py         Viterbi path export
  visualization.py
  run.py
```

The 39-dimensional MFCC setup, FFT 512, 25 ms frame and 10 ms hop are the initial fixed feature settings. Silero VAD runs at 16 kHz using ONNX Runtime; it removes only outer silence and keeps audio between detected speech regions. Cross-validation keeps speakers separated, and any `StandardScaler` is fitted only on that fold's training frames.

## Grid search

Run from the repository root:

```powershell
.\.venv312\Scripts\python.exe -m B4.run grid `
  --config-json B4/configs/base_grid.json `
  --states 3 4 5 --mixes 1 2 3 `
  --topologies bakis_tempered --covariances diag `
  --folds 5 --n-iter 30
```

Grid output is grouped under `B4/results/grid/<run-id>/` and includes all tried configurations, their fold scores, a ranking, and `best_config.json`.

## Cross-validation diagnostics

```powershell
.\.venv312\Scripts\python.exe -m B4.run cv-report `
  --config-json B4/results/grid/<run-id>/best_config.json `
  --folds 5
```

The report contains out-of-fold predictions, a confusion matrix, accuracy per word, and the most common confusions.

## Test evaluation

```powershell
.\.venv312\Scripts\python.exe -m B4.run final `
  --train data/data_4/train --test data/data_4/test `
  --labels data/data_4/labels.csv `
  --config-json B4/results/grid/<run-id>/best_config.json
```

Final output is grouped under `B4/results/final/<run-id>/`: per-file predictions, accuracy, confusion matrix, EM history, a saved model, and Viterbi plots for five test utterances.

## Dependencies

```powershell
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
```
