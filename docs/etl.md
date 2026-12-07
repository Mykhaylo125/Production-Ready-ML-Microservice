# ETL

> Detail page of the [project README](../README.md).

A standalone batch job. It downloads the dataset, cleans it and loads it into SQLite under a deterministic version. It never creates tables: migrate first. At start it checks that every table and column it writes exists.

```bash
uv run alembic upgrade head
uv run python -m ml_service.etl
```

Settings: the `etl` section of `configs/default.yaml` (`dataset_name`, `dataset_revision`, `val_fraction`, `seed`). `HF_TOKEN` is optional (the dataset is public; it only raises rate limits).

**Extract.** `PolyAI/banking77` (CC BY 4.0) is plain parquet on the Hub, read with `huggingface_hub` and `pyarrow`. The download is pinned to a commit SHA, not a branch, so the same config gives the same bytes. A new SHA gives a new dataset version.

**Transform** (pure functions in `etl/transform.py`; the order matters):

1. Normalize label names to snake_case (two upstream names are inconsistent: `Refund_not_showing_up`, `reverted_card_payment?`).
2. Clean the text: `ftfy` (repairs encoding errors, applies Unicode NFKC), remove zero-width characters, lowercase, collapse whitespace. Punctuation stays (`?` carries signal). There is no stemming, lemmatization or stop-word removal: the DistilBERT tokenizer needs the raw words, and words such as "not" carry intent.
3. Drop empty rows, exact duplicates and texts that appear with conflicting labels (all their rows).
4. Drop train rows whose cleaned text also appears in test (leakage). The test split is the official benchmark, so train shrinks, not test.
5. Split 20 % of train off as validation: stratified, fixed seed (`sklearn.model_selection.train_test_split`). Splitting last means a duplicate cannot land on both sides.

**Dataset version.** SHA-256 over a canonical serialization: a header `{"format": 1, "labels": [[id, name], ...]}`, then one `[split, label_id, text]` JSON line per row, sorted. The same cleaned data gives the same hash on any machine, in any row order. Seed, `val_fraction` and the pinned sklearn version affect it through the split. If the serialization ever changes, bump `HASH_FORMAT_VERSION` (`etl/versioning.py`); a pinned-digest test fails first. Every MLflow run logs this hash.

**Idempotency.** The load is one transaction that starts with `BEGIN IMMEDIATE`, so it holds the write lock before it looks anything up.

- New hash: the version, missing intents and all samples are inserted together. A crash leaves nothing half-loaded.
- Known hash: nothing is inserted, only `loaded_at` is refreshed. First the stored rows are compared with the dataset being loaded; a missing, extra or changed sample, a wrong `row_count` or a renamed intent fails the run with an `EtlError` that says what differs.
- Two runs at the same time queue for the lock (5 s). The second finds the committed version and skips; both exit 0.
- Identical content from a different upstream revision is the same version by definition: it is skipped with a WARNING that shows both revisions.

**Logging.** Rows extracted; rows in, out and dropped per step and split; per-split counts; class count, smallest and largest class and imbalance ratio (per-class counts at DEBUG); time per stage; a final line with the hash and whether the run loaded or skipped. For the pinned revision the train set has 28 to 149 rows per class (ratio about 5.3), which is the starting point of the imbalance experiment.
