"""Base model loading and the three "how much to train" strategies."""

from logging import getLogger

from torch import nn
from transformers import (
    AutoModelForSequenceClassification,
    DistilBertForSequenceClassification,
    PreTrainedModel,
)

from ml_service.config import ModelSettings, TrainStrategy
from ml_service.train.errors import TrainingError

logger = getLogger(__name__)

# partial fine-tuning unfreezes the last N of DistilBERT's 6 transformer blocks
PARTIAL_TRAINABLE_BLOCKS = 2


def load_model(cfg: ModelSettings, intent_names: list[str]) -> PreTrainedModel:
    """Pretrained encoder at the pinned revision plus a freshly initialized classification head.

    Seed before calling: the head's random init must be identical across experiments.
    """
    return AutoModelForSequenceClassification.from_pretrained(
        cfg.name,
        revision=cfg.revision,
        # torch's fused SDPA attention rejects attention dropout on MPS; eager is the same math
        # and the inputs are short, so the speed difference is negligible
        attn_implementation="eager",
        num_labels=len(intent_names),
        id2label=dict(enumerate(intent_names)),
        label2id={name: i for i, name in enumerate(intent_names)},
    )


def apply_strategy(model: PreTrainedModel, strategy: TrainStrategy) -> None:
    """Freeze everything the strategy does not train (frozen weights get no gradient or update)."""
    if not isinstance(model, DistilBertForSequenceClassification):
        # the strategies name DistilBERT's modules; model.name in the config can point elsewhere
        raise TrainingError(
            f"Training strategies are implemented for DistilBERT only, but model.name loaded a "
            f"{type(model).__name__}: use a DistilBERT checkpoint or add the strategy for it"
        )
    trainable: list[nn.Module] = [model.pre_classifier, model.classifier]
    if strategy == "partial":
        trainable += list(model.distilbert.transformer.layer[-PARTIAL_TRAINABLE_BLOCKS:])
    elif strategy == "full":
        trainable = [model]

    model.requires_grad_(False)
    for module in trainable:
        module.requires_grad_(True)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """(trainable, total) parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total
