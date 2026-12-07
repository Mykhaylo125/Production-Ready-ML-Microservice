# Fine-tuning

> Detail page of the [project README](../README.md). The experiment results are in the [README](../README.md#fine-tuning-and-results).

`distilbert/distilbert-base-uncased` (pinned commit SHA in `model.revision`) is fine-tuned for 77-way intent classification on the dataset version that ETL loaded. Training reads its rows from SQLite (`db/repository.py: load_samples`), never from a raw file. The `training` section of `configs/default.yaml` drives it, and MLflow records it.

```bash
docker compose up -d mlflow                                 # tracking server, UI http://localhost:5000
uv run python -m ml_service.train run                       # every experiment in training.experiments
uv run python -m ml_service.train run --experiment full_ft  # one experiment (repeatable)
uv run python -m ml_service.train promote                   # register + test once + export the best run
uv run python -m ml_service.train all                       # run, then promote (what the container runs)
```

Quick CPU run: `TRAINING__MAX_SAMPLES_PER_SPLIT=256 TRAINING__EPOCHS=1 uv run python -m ml_service.train all`.

**Why full fine-tuning:** the machine has an Apple GPU (MPS) and the model has only 67 M parameters, so no parameter-efficient method is needed. Partial and head-only training are included as experiments.

## Method

The Hugging Face `Trainer` owns the loop. The project adds only what it has no switch for.

| Concern | Choice |
|---|---|
| Loss | Cross-entropy over the 77 logits in fp32. With `imbalance: weighted_ce`: class weights `w_c = N / (K * n_c)` (inverse frequency), normalized by the sum of the weights in the batch. One imbalance correction at a time. |
| Optimizer | AdamW, weight decay 0.01 (not on biases and LayerNorm). Frozen parameters get no gradient. |
| Schedule | Linear warmup over 6 % of the steps, then linear decay to 0. |
| Regularization | Gradient clipping at global L2 norm 1.0. Dropout stays as in the pretrained config. It is also active in frozen blocks, because `Trainer` calls `model.train()` on the whole model (harmless noise). |
| Batching | Dynamic padding. Tokenization truncates only at the model limit (512), so nothing is cut earlier. The longest sample (98 tokens) is logged as `max_token_len`. |
| Attention | `attn_implementation="eager"`: PyTorch's fused attention rejects attention dropout on MPS. Same math, short inputs. |
| Selection | Validation every epoch; the epoch with the best **macro-F1** is restored. Macro-F1 weighs all 77 intents equally; accuracy would let big classes hide failures on small ones. |
| Test split | Used once, in `promote`, for the chosen model only. It never influences selection. |
| Reproducibility | One seed drives head initialization, shuffling and the optional subsample. The head is seeded right before creation, so every experiment starts from identical weights. MPS is not bit-for-bit deterministic: expect small differences between runs. |

**Experiments.** Same seed, epochs, batch size and data version; only the strategy (and its learning rate) differs.

| Name | Trainable | Learning rate |
|---|---|---|
| `head_only` | `pre_classifier` + `classifier`; encoder frozen (feature-extraction baseline) | 1e-3 |
| `partial_ft` | last 2 of 6 transformer blocks + head | 5e-5 |
| `full_ft` | everything | 5e-5 |
| `full_ft_weighted_ce` | everything, class-weighted cross-entropy (axis 2, on the winner of axis 1) | 5e-5 |

A plain `train run` runs all four (about 35 minutes on CPU with all data).

## What MLflow records

One run per experiment. The tracking URI comes from the config and is passed explicitly (`mlflow.set_tracking_uri(settings.mlflow.tracking_uri)`), never through `MLFLOW_TRACKING_URI`. Under Compose it is `http://mlflow:5000` (the service name).

- **Params:** strategy, learning rate, imbalance method, epochs, batch size, weight decay, warmup ratio, clip norm, seed, sample cap, `max_token_len`, trainable/total parameters, device, base model and revision, `data_version` (the ETL hash).
- **Tags:** `data.version_hash`, `data.source_revision`, `data.rows_train/val`, `base_model.revision`, `stage`, `model_uri`; MLflow adds the git commit.
- **Metrics:** per step `train_loss`, `grad_norm`, `learning_rate`; per epoch `eval_loss`, `eval_accuracy`, `eval_macro_f1`; summary `best_val_macro_f1`, `best_epoch`, `train_seconds`.
- **Artifacts:** model and tokenizer (best epoch), `val_per_class_report.csv`, `label_map.json`.

The server runs with `--serve-artifacts --artifacts-destination /mlflow/artifacts`, so clients upload over HTTP and need no path that exists only inside the training container. MLflow 3 has no file store, so the backend is SQLite; it also rejects unknown `Host` headers, so `docker/Dockerfile.mlflow` lists `mlflow:5000` in `--allowed-hosts`. The model is logged with a pinned `pip_requirements` list, because MLflow's own inference wants packages this project does not use.

## Choosing and registering the best run

Among finished runs with the same data version and sample cap, `promote` takes the highest `best_val_macro_f1`, loads its model, scores it once on the test split, registers it as a new version, exports it, and only then sets the `champion` alias. The registry therefore never points at a version whose export is missing. Each model version carries the tags `data.version_hash`, `data.source_revision`, `base_model.revision`, `run_id`, `val_macro_f1`, `test_macro_f1`: for any version, "which data trained this?" is answered by its tags. Running `promote` again registers another version.

## How the model is loaded at serving time

`promote` exports the registered version to `models/<registered_model>/<version>/`: a standard Hugging Face directory (`model.safetensors`, `config.json`, tokenizer files) plus `manifest.json` (version, run id, data version, base model and revision, metrics, intent names). The API loads exactly that directory with `AutoModelForSequenceClassification.from_pretrained(path)`. It does not contact MLflow. The directory is written under a temporary name and renamed into place, so a reader never sees half a model. Exported versions are immutable: if the target exists, `promote` fails with an explanation instead of replacing it. `manifest.json` is the proof that the API serves the fine-tuned weights.
