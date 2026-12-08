# B3 pipeline

Run from the repository root with Python 3.12:

```powershell
.\.venv312\Scripts\python.exe -m B3.run optimize --top-k 5 --trials 50 --seed 42
```

The default HMM topology is `left-right`. Use `--topology ergodic` for unrestricted state transitions. The chosen topology is saved in `best_config.json` and the final model. Configuration files created before this option existed have no topology field; specify `--topology ergodic` with `final --config-json` when reproducing an older unrestricted model.

Each `optimize` run creates a timestamped directory under `B3/results/`. Grid search evaluates all 27 combinations using speaker-separated GroupKFold. The best K configurations each receive an independent in-memory Optuna study with the requested number of trials. The selected configuration then receives out-of-fold validation and a full-train model evaluated once on the separate test speakers.

Legacy commands remain available: `baseline`, `grid`, `optuna`, and `final --config-json <path>`. `optuna` tunes the three fixed structural parameters passed on the command line. `final` writes evaluation artifacts directly to `--out`.

`best_config.json` contains the entire feature and model configuration. `model.joblib` stores both that configuration and the fitted `VowelHMM`; load it with `joblib.load`, extract test features with `FeaturePipeline(config)`, and call `model.predict_one(sequence)`.
