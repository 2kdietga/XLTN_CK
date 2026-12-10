# B4: isolated Vietnamese word recognition

B4 reuses B3's MFCC extraction, speech segmentation, and GMM-HMM implementation. Dataset records are loaded through `common.dataset.load_word_dataset`; silence removal uses `common.silence_removal` through B3's feature pipeline.

The first B4 search keeps `N_MFCC=39`, `n_fft=512`, `frame_ms=25`, and `hop_ms=10` fixed. It grid-searches `nStates` and `nMixes` using GroupKFold separated by speaker. The default grid is states 3, 4, 5 and mixtures 1, 2, 3.

Run from the repository root:

```powershell
.\.venv312\Scripts\python.exe -m B4.run grid --states 3 4 5 --mixes 1 2 3 --folds 5 --n-iter 100
```

The command writes timestamped `grid_results.csv`, `grid_ranking.csv`, and `best_config.json` under `B4/results_grid/`. When the instructor supplies test data, evaluate the selected configuration with:

```powershell
.\.venv312\Scripts\python.exe -m B4.run final --test data/data_4/test --config-json B4/results_grid/<run>/best_config.json --out B4/results_final
```

The final command writes per-file predictions, accuracy, word-level confusion matrix, EM histories for every word model, and Viterbi plots for five random test utterances.

For a controlled comparison of topology and covariance while keeping the feature and state/mixture settings fixed, pass `--topologies left-right ergodic bakis_tempered --covariances diag tied`. `bakis_tempered` is an exploratory B3 topology variant, not a requirement in the B4 rubric. Use `cv-report` to write out-of-fold predictions, word-level accuracy, and the most confused word pairs for a saved configuration.
