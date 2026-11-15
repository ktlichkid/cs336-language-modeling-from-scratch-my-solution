"""Lazy public exports keep configuration imports independent of response models."""

__all__ = [
    "BudgetSummary",
    "SubmitResponse",
    "ExperimentResponse",
    "ExperimentStatus",
    "FinalSubmissionRequest",
    "FinalSubmissionResponse",
]


def __getattr__(name):
    if name in __all__:
        from cs336_scaling.schemas import experiment

        return getattr(experiment, name)
    raise AttributeError(name)
