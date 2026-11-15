from typing import Annotated, Literal

from pydantic import Field

from cs336_scaling.schemas.base import FrozenForbidExtraModel
from cs336_scaling.schemas.experiment import FailReason


class QueueEvent(FrozenForbidExtraModel):
    log_type: Literal["queued"] = "queued"


class DispatchedEvent(FrozenForbidExtraModel):
    run_id: str
    log_type: Literal["dispatched"] = "dispatched"


class CompleteEvent(FrozenForbidExtraModel):
    log_type: Literal["completed"] = "completed"


class FailedEvent(FrozenForbidExtraModel):
    reason: FailReason
    log_type: Literal["failed"] = "failed"


type EventType = Annotated[
    QueueEvent | DispatchedEvent | CompleteEvent | FailedEvent,
    Field(discriminator="log_type"),
]
