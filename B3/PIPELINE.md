# B3 pipeline

Run from the repository root with Python 3.12:

```powershell
.\.venv312\Scripts\python.exe -m B3.run optimize --top-k 5 --trials 50 --seed 42
```

The default HMM topology is `left-right`. Use `--topology ergodic` for unrestricted state transitions. The chosen topology is saved in `best_config.json` and the final model. Configuration files created before this option existed have no topology field; specify `--topology ergodic` with `final --config-json` when reproducing an older unrestricted model.

Preprocessing segments Speech/Silence with `common.silence_removal.process_wav` and extracts MFCC from the entire longest speech region. Train, cross-validation, test, and Viterbi visualization use the same region.

Each `optimize` run creates a timestamped directory under `B3/results_left-right/`, `B3/results_ergodic/`, or `B3/results_bakis_tempered/`, according to the selected mode. An explicit `--out` overrides these defaults. Grid search evaluates all 27 combinations using speaker-separated GroupKFold. The best K configurations each receive an independent in-memory Optuna study with the requested number of trials. The selected configuration then receives out-of-fold validation and a full-train model evaluated once on the separate test speakers.

Legacy commands remain available: `baseline`, `grid`, `optuna`, and `final --config-json <path>`. `optuna` tunes the three fixed structural parameters passed on the command line. `final` writes evaluation artifacts directly to `--out`.

`best_config.json` contains the entire feature and model configuration. `model.joblib` stores the configuration, fitted `VowelHMM`, and fitted scaler (or `None`). Load it with `joblib.load`, extract features with `FeaturePipeline(config)`, transform with the saved scaler when present, and call `model.predict_one(sequence)`.

With `--tune-covariance`, Optuna chooses `diag` or `tied`. It also tunes pre-emphasis, dropping the first MFCC coefficient, and per-fold scaling. If the first coefficient is dropped, the actual dimensions are 12/24/36. Degenerate HMM trials are pruned. During Top-K optimization, raw MFCC and delta matrices are cached in RAM by file list and feature settings and reused across trials and studies. Each CV fold fits its own scaler (when enabled) and HMM; the test scaler is fitted on all train frames only.

Search starts with the base Grid configuration and the alternative covariance type before multivariate TPE exploration. EM `n_iter` and `tol` stay at the base configuration values (defaults 100 and 0.001); they no longer consume search dimensions. CV and final evaluation limit native numerical libraries to one thread, and Grid also reuses raw features. `optuna_trials.csv` is updated after each trial with `elapsed_seconds`, including failed/pruned trials. These changes apply to newly started processes.

### Post-hoc hidden-state analysis

Analyze saved repeated runs without fitting or tuning models:

```powershell
.\.venv312\Scripts\python.exe -m B3.state_analysis --repeated-root B3/results_repeated --vowel all
```

This decodes each utterance with its known-vowel HMM and saves diagnostics under each `run_*/state_analysis/all_vowels/` directory: speaker-by-state heatmaps and NMI/entropy tables, normalized time-position distributions, frame RMS and delta-MFCC summaries by state, and a two-panel PCA projection colored by state and speaker. Use `--vowel a` for one vowel or `--projection tsne` for a sampled t-SNE view. These are descriptive analyses; state/speaker association does not prove that an HMM state represents speaker identity. The command is independent of Optuna and never refits a model.

For a smaller runtime budget, use `--n-iter 30 --patience 10`. The first option caps EM iterations. The second stops each study after ten consecutive trials without improving CV mean or its standard-deviation tiebreaker, after at least fifteen trials. It can miss a later improvement; leave patience at zero to run the whole budget. Tied Gaussian densities reuse one factorization per state through `FastGMMHMM`, preserving the original likelihood formula.

`search_diagnostics.json` records a small train-only CV comparison at 30 EM iterations. Its best candidate is saved in `configs/cv_candidate.json`; it is a search starting point, not an independently validated final model. To refine it without another Grid search, run `python -m B3.run optuna --config-json B3/configs/cv_candidate.json --trials 30 --tune-covariance --patience 10 --out B3/results_refine_30`. This command only searches train CV and does not evaluate test.
