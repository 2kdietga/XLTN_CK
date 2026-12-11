# B4: isolated-word MFCC + GMM-HMM

## Active model

The active workflow uses **one GMM-HMM per word**. It predicts a label by
comparing the word models, then runs Viterbi on the predicted word model for
that utterance. There is one well-defined Viterbi path per audio file.

`configs/recommended.json` uses 39 MFCC/delta/delta-delta features, 7 states,
2 mixtures, tied covariance with 0.5 pooled-covariance shrinkage, Mel
`fmax=4 kHz`, FFT 512, 25 ms frame, 10 ms hop, and at most 30 EM iterations.
Silero `vad_region=primary` keeps the single speech interval with the strongest
VAD confidence. Recognition processes each file independently and does not use
speaker IDs or other test utterances.

The latest 5-fold, speaker-separated grid result is **86.92% (904/1040)** at
7 states / 3 mixtures; its artifacts are in
`results/grid/20261211_164705_187034/`. It was selected from nine configurations
on these same folds, so this is a model-selection CV score, not an independent
test estimate. At the matched 6-state / 2-mixture setting, the primary-VAD run
scored 85.67%, compared with 80.87% in the earlier all-region run. The latter
artifacts were removed during cleanup, so that historical comparison cannot be
reproduced from the current results folder alone.

The codebase contains a single-model word-recognition path. The selected HMM
produces the class score and the Viterbi state sequence for each utterance.

## Grid search

Run from the repository root:

```powershell
.\.venv312\Scripts\python.exe -u -m B4.run grid `
  --config-json B4/configs/recommended.json `
  --states 5 6 7 --mixes 1 2 3 `
  --topologies bakis_tempered --covariances tied `
  --folds 5 --n-iter 30
```

This evaluates 9 state/mixture settings with the same speaker-exclusive folds.
Output is grouped under `B4/results/grid/<run-id>/` and includes fold scores,
ranking, `best_config.json`, OOF predictions, confusion matrix, accuracy by
word, and a state-count × mixture-count heatmap.

## Cross-validation report

```powershell
.\.venv312\Scripts\python.exe -u -m B4.run cv-report `
  --config-json B4/results/grid/<run-id>/best_config.json `
  --folds 5
```

The report contains OOF predictions, a confusion matrix, per-word accuracy,
and the most common word confusions. The confusion matrix and grid heatmap are
useful figures for the report.

## Test evaluation and Viterbi paths

```powershell
.\.venv312\Scripts\python.exe -u -m B4.run final `
  --train data/data_4/train --test data/data_4/test `
  --labels data/data_4/labels.csv `
  --config-json B4/configs/recommended.json
```

Final output is grouped under `B4/results/final/<run-id>/`. It includes
per-file predictions, test accuracy, a confusion matrix, EM history, a saved
model, and `viterbi_state_paths.csv` containing the decoded state sequence for
every test audio file. The `viterbi/` folder contains plots for five random
test utterances, as required by the assignment.

## Structure

```text
B4/
  configs/                  model configurations
  features/                 MFCC, delta, and feature pipeline
  models/                   word GMM-HMM implementations
  training/                 speaker-exclusive CV and grid search
  config.py
  data.py                   word labels, Silero trimming, feature cache
  evaluation.py             test evaluation and OOF diagnostics
  state_analysis.py         Viterbi path utilities
  visualization.py
  run.py
```

B4 owns its model, feature pipeline, CV, grid search, evaluation, and
visualizations. It uses low-level shared helpers from `common` for dataset
metadata and audio numerics, but does not import B3 modules.

## Dependencies

```powershell
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
```
