"""Training-stage failures that are expected and explainable, as opposed to bugs."""


class TrainingError(Exception):
    """Precondition for training/promotion is not met (no data, no comparable runs, ...)."""
