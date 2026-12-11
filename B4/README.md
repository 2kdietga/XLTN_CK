# B4: isolated-word MFCC + GMM-HMM

## Current verified configuration

`configs/recommended.json` selects a fixed ensemble of three GMM-HMMs:
raw MFCC + spectral augmentation (3 states), pooled covariance (5 states),
and CMVN + spectral augmentation (3 states). Each model uses 39-dimensional
MFCC/delta/delta-delta, tied covariance, 2 mixtures, FFT 512, window 25 ms,
hop 10 ms, and at most 30 EM iterations. Equal weights combine per-utterance
standardized class scores. There are no ensemble weight CLI parameters.

Verified on the existing complete speaker-separated 5-fold OOF predictions:
**836/1040 = 80.38%**, folds **83.65 / 65.87 / 79.33 / 82.69 / 90.38%**.
This is an ensemble selected using CV, not a single HMM reaching 80%, and not
an independent test-set accuracy. Choosing this combination used the CV scores;
future test accuracy or a new-seed result is not guaranteed.

Reproduce that score quickly from the completed OOF runs (no retraining):

```powershell
.\.venv312\Scripts\python.exe -u -m B4.run cv-report `
  --reuse-oof B4/results/research/adaptation_20261211
```

This checks all 1040 paths, labels, speakers, fold IDs, member configurations,
and score/metric consistency. `oof_provenance.json` records source file hashes.
It does not prove that audio files have remained unchanged since the old runs.
If data or preprocessing changed, run fresh CV instead:

```powershell
.\.venv312\Scripts\python.exe -u -m B4.run cv-report
```

Fresh CV trains all three models in every fold and is substantially more
expensive. The fast command above only recombines existing OOF scores.
`configs/single_best.json` retains the best measured single-model configuration
(75.58% CV) for a smaller model. Use `--config-json` to select it.

The research CLI now exposes only `baseline`, `single_best`, and `recommended`.
Unhelpful historical ablations are removed from its menu; their saved results
and low-level configuration support remain for audit/reproduction.

For an unseen teacher test set, train the recommended ensemble and evaluate:

```powershell
.\.venv312\Scripts\python.exe -u -m B4.run final --test data/data_4/test
```

The exported Viterbi paths are explicitly those of the `warp_augmentation`
member for the ensemble-predicted label: an ensemble has no single shared path.
Detailed analysis: `results/research/adaptation_20261211/analysis.md`.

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
