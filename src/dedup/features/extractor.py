"""6-component feature vector extractor for a candidate duplicate pair."""

from __future__ import annotations

from datetime import timezone

import numpy as np

from dedup.models import VulnerabilityRecord

# Maximum time window used for normalization (30 days in seconds)
_MAX_DELTA_SECONDS: float = 30 * 24 * 3600.0


def _jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(t.lower() for t in a), set(t.lower() for t in b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _to_utc_timestamp(dt) -> float:  # type: ignore[return]
    try:
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc).timestamp()
        return dt.timestamp()
    except Exception:
        return 0.0


def extract(
    a: VulnerabilityRecord,
    b: VulnerabilityRecord,
    cosine_score: float,
) -> np.ndarray:
    """Return a 6-dimensional feature vector for the pair (a, b).

    Features:
    0 — TF-IDF cosine similarity (pre-computed)
    1 — template_id exact match (0/1)
    2 — ip:port endpoint exact match (0/1)
    3 — Jaccard similarity of tags
    4 — Normalised time delta (1 − |Δt| / 30d), clipped to [0, 1]
    5 — Normalised severity difference (|sev_a − sev_b| / 3)
    """
    # Feature 0: cosine
    f0 = float(np.clip(cosine_score, 0.0, 1.0))

    # Feature 1: template_id match
    f1 = 1.0 if (a.template_id and b.template_id and a.template_id == b.template_id) else 0.0

    # Feature 2: endpoint match
    ep_a, ep_b = a.endpoint, b.endpoint
    f2 = 1.0 if (ep_a and ep_b and ep_a == ep_b) else 0.0

    # Feature 3: Jaccard tags
    f3 = _jaccard(a.payload.tags, b.payload.tags)

    # Feature 4: normalised time closeness
    delta = abs(_to_utc_timestamp(a.timestamp) - _to_utc_timestamp(b.timestamp))
    f4 = float(np.clip(1.0 - delta / _MAX_DELTA_SECONDS, 0.0, 1.0))

    # Feature 5: severity difference (0 = same, 1 = max diff)
    sev_a = a.payload.severity.to_int()
    sev_b = b.payload.severity.to_int()
    f5 = abs(sev_a - sev_b) / 3.0  # max diff is critical(4) − low(1) = 3

    return np.array([f0, f1, f2, f3, f4, f5], dtype=np.float64)
