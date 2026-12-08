import math
from pathlib import Path

import numpy as np
import pytest
import torch
from sqlalchemy import Engine
from transformers import BertConfig, BertForSequenceClassification, EvalPrediction

from ml_service.config import get_settings
from ml_service.db.models import DatasetVersion, Intent, Sample, Split
from ml_service.db.session import session_scope
from ml_service.train.data import (
    TokenizedDataset,
    class_weights,
    load_split_data,
    resolve_dataset_version,
)
from ml_service.train.errors import TrainingError
from ml_service.train.experiments import select_experiments
from ml_service.train.metrics import compute_metrics, per_class_report_csv
from ml_service.train.model import apply_strategy, count_parameters
from ml_service.train.trainer import build_training_args, weighted_cross_entropy
from tests.helpers.train import INTENT_NAMES, seed_dataset, tiny_model, tiny_tokenizer


def _trainable_names(model: torch.nn.Module) -> set[str]:
    return {name for name, p in model.named_parameters() if p.requires_grad}


def test_head_only_trains_just_the_classification_head():
    model = tiny_model()
    apply_strategy(model, "head_only")

    names = _trainable_names(model)

    assert names
    assert all(n.startswith(("pre_classifier.", "classifier.")) for n in names)


def test_partial_trains_last_two_blocks_and_head():
    model = tiny_model()
    apply_strategy(model, "partial")

    names = _trainable_names(model)

    # the tiny model has 4 blocks: indices 2 and 3 are the "last two"
    assert any(n.startswith("distilbert.transformer.layer.3.") for n in names)
    assert any(n.startswith("distilbert.transformer.layer.2.") for n in names)
    assert not any(n.startswith("distilbert.transformer.layer.1.") for n in names)
    assert not any(n.startswith("distilbert.embeddings.") for n in names)
    assert any(n.startswith("classifier.") for n in names)


def test_full_trains_everything_and_counts_grow_with_the_strategy():
    counts = {}
    for strategy in ("head_only", "partial", "full"):
        model = tiny_model()
        apply_strategy(model, strategy)
        counts[strategy], total = count_parameters(model)
    assert counts["head_only"] < counts["partial"] < counts["full"] == total


def test_strategies_reject_a_model_that_is_not_distilbert():
    other = BertForSequenceClassification(
        BertConfig(
            vocab_size=20,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
        )
    )

    with pytest.raises(TrainingError, match=r"DistilBERT only.*BertForSequenceClassification"):
        apply_strategy(other, "head_only")

    assert all(p.requires_grad for p in other.parameters())  # nothing was frozen on the way out


def test_weighted_loss_matches_the_hand_computed_value():
    logits = torch.tensor([[2.0, 0.0], [0.0, 1.0]])
    labels = torch.tensor([0, 1])
    weights = torch.tensor([1.0, 3.0])
    outputs = type("Outputs", (), {"logits": logits})()

    loss = weighted_cross_entropy(weights)(outputs, labels)

    ce0 = -math.log(math.exp(2) / (math.exp(2) + 1))
    ce1 = -math.log(math.exp(1) / (1 + math.exp(1)))
    expected = (1.0 * ce0 + 3.0 * ce1) / (1.0 + 3.0)  # weighted mean: divided by sum of weights
    assert loss.item() == pytest.approx(expected)


def test_class_weights_are_inverse_frequency_and_one_when_balanced():
    rows = [("a", 0)] * 6 + [("b", 1)] * 2
    weights = class_weights(rows, 3)
    # N / (K * n_c): 8 / (3 * 6), 8 / (3 * 2); a class with no rows gets 0, not infinity
    assert weights.tolist() == pytest.approx([8 / 18, 8 / 6, 0.0])
    assert class_weights([("a", 0), ("b", 1)], 2).tolist() == [1.0, 1.0]


def test_metrics_macro_f1_penalizes_a_missed_small_class():
    labels = np.array([0] * 9 + [1])
    logits = np.array([[1.0, 0.0]] * 10)  # always predicts class 0

    metrics = compute_metrics(EvalPrediction(predictions=logits, label_ids=labels))

    assert metrics["accuracy"] == pytest.approx(0.9)
    assert metrics["macro_f1"] < 0.5  # class 1 has F1 = 0


def test_per_class_report_lists_every_intent():
    report = per_class_report_csv(np.array([0, 1]), np.array([0, 0]), INTENT_NAMES)
    lines = report.strip().splitlines()
    assert lines[0] == "intent_id,intent,precision,recall,f1,support"
    assert len(lines) == 1 + len(INTENT_NAMES)


def test_long_text_is_not_cut_at_a_small_cap(tmp_path: Path):
    tokenizer = tiny_tokenizer(tmp_path)
    tokenizer.model_max_length = 512
    text = " ".join(["w1"] * 300)

    dataset = TokenizedDataset([(text, 0)], tokenizer)

    assert dataset.max_token_len == 302  # 300 words + [CLS] + [SEP], no early truncation


def test_text_beyond_the_model_limit_is_truncated_to_it(tmp_path: Path):
    tokenizer = tiny_tokenizer(tmp_path)
    tokenizer.model_max_length = 512

    dataset = TokenizedDataset([(" ".join(["w1"] * 900), 0)], tokenizer)

    assert dataset.max_token_len == 512


def test_training_args_map_the_config(engine: Engine, tmp_path: Path):
    cfg = get_settings().training
    exp = cfg.experiments[0]

    args = build_training_args(exp, cfg, tmp_path)

    assert args.learning_rate == exp.learning_rate
    assert args.warmup_steps == cfg.warmup_ratio
    assert args.max_grad_norm == cfg.max_grad_norm
    assert args.metric_for_best_model == "macro_f1"
    assert args.load_best_model_at_end
    assert args.lr_scheduler_type == "linear"


def test_load_split_data_reads_the_current_version_and_caps_rows(engine: Engine):
    seed_dataset(engine)
    cfg = get_settings().training

    full = load_split_data(engine, cfg, (Split.TRAIN, Split.VAL))
    capped = load_split_data(
        engine, cfg.model_copy(update={"max_samples_per_split": 5}), (Split.TRAIN, Split.VAL)
    )

    assert full.info.version_hash == "f" * 64
    assert full.info.rows == {"train": 60, "val": 24}
    assert full.intent_names == INTENT_NAMES
    assert capped.info.rows == {"train": 5, "val": 5}
    again = load_split_data(
        engine, cfg.model_copy(update={"max_samples_per_split": 5}), (Split.TRAIN,)
    )
    assert again.splits[Split.TRAIN] == capped.splits[Split.TRAIN]  # same seed, same subset


def test_missing_or_unknown_dataset_version_is_a_clear_error(engine: Engine):
    cfg = get_settings().training
    with pytest.raises(TrainingError, match="run the ETL first"):
        load_split_data(engine, cfg, (Split.TRAIN,))

    seed_dataset(engine)
    pinned = cfg.model_copy(update={"dataset_version": "0" * 64})
    with pytest.raises(TrainingError, match="not in the database"):
        load_split_data(engine, pinned, (Split.TRAIN,))


def test_resolve_prefers_the_pinned_version(engine: Engine):
    seed_dataset(engine, "a" * 64)
    seed_dataset(engine, "b" * 64)
    cfg = get_settings().training
    with session_scope(engine) as session:
        assert resolve_dataset_version(session, cfg).version_hash == "b" * 64  # newest loaded
        pinned = cfg.model_copy(update={"dataset_version": "a" * 64})
        assert resolve_dataset_version(session, pinned).version_hash == "a" * 64


def test_select_experiments_keeps_the_requested_order_and_defaults_to_all(engine: Engine):
    settings = get_settings()
    configured = [e.name for e in settings.training.experiments]

    assert [e.name for e in select_experiments(settings, None)] == configured
    assert [e.name for e in select_experiments(settings, [])] == configured
    reversed_two = list(reversed(configured))[:2]
    assert [e.name for e in select_experiments(settings, reversed_two)] == reversed_two


def test_a_version_without_a_split_is_reported_with_its_row_counts(engine: Engine):
    with session_scope(engine) as session:
        version = DatasetVersion(
            version_hash="c" * 64, source_name="s", source_revision="r", row_count=1
        )
        session.add(version)
        session.add(Intent(id=0, name="only"))
        session.flush()
        session.add(
            Sample(dataset_version_id=version.id, text="t", intent_id=0, split=Split.TRAIN.value)
        )

    with pytest.raises(TrainingError, match=r"empty split.*'val': 0"):
        load_split_data(engine, get_settings().training, (Split.TRAIN, Split.VAL))


def test_non_contiguous_intent_ids_are_rejected(engine: Engine):
    seed_dataset(engine)
    with session_scope(engine) as session:
        session.add(Intent(id=7, name="gap"))  # ids 0,1,2 and 7: output index 3 has no intent

    with pytest.raises(TrainingError, match="not contiguous"):
        load_split_data(engine, get_settings().training, (Split.TRAIN,))
