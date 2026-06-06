from .record import OriginEntity, PayloadInfo, SeverityLevel, VulnerabilityRecord
from .result import (
    DeduplicationResult,
    FeedbackRequest,
    FeedbackResponse,
    RecordWithGroup,
)

__all__ = [
    "SeverityLevel",
    "PayloadInfo",
    "OriginEntity",
    "VulnerabilityRecord",
    "RecordWithGroup",
    "DeduplicationResult",
    "FeedbackRequest",
    "FeedbackResponse",
]
