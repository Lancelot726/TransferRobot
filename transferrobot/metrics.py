from __future__ import annotations

from statistics import mean
from typing import Any


def _mean(values: list[float]) -> float | None:
    return round(mean(values), 4) if values else None


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        return {"episodes": 0}
    arrived = [record for record in records if record["nav"]["arrived"]]
    attempted = [record for record in records if record.get("manipulation")]
    verified = [
        record for record in attempted if record["manipulation"].get("verified")
    ]
    successful = [
        record for record in verified if record["manipulation"].get("success") is True
    ]
    conditional = [
        record
        for record in successful
        if record["nav"]["arrived"]
    ]
    definitive = [
        record
        for record in records
        if record["status"] == "nav_failed"
        or (
            record.get("manipulation")
            and record["manipulation"].get("verified")
        )
    ]
    end_to_end = [
        record for record in definitive if record["end_to_end_success"] is True
    ]
    breakdown: dict[str, int] = {}
    for record in records:
        breakdown[record["status"]] = breakdown.get(record["status"], 0) + 1
    return {
        "episodes": total,
        "navigation": {
            "arrival_rate": round(len(arrived) / total * 100, 2),
            "tc": round(len(arrived) / total * 100, 2),
            "spd": _mean([float(record["nav"]["spd"]) for record in records]),
            "kpa": _mean([float(record["nav"]["kpa"]) * 100 for record in records]),
            "ndtw": _mean([float(record["nav"]["ndtw"]) * 100 for record in records]),
        },
        "manipulation": {
            "attempted": len(attempted),
            "verified": len(verified),
            "unverified": len(attempted) - len(verified),
            "success_rate": (
                round(len(successful) / len(verified) * 100, 2) if verified else None
            ),
            "conditional_success_rate": (
                round(len(conditional) / len([r for r in verified if r["nav"]["arrived"]]) * 100, 2)
                if [r for r in verified if r["nav"]["arrived"]]
                else None
            ),
        },
        "end_to_end_success_rate": (
            round(len(end_to_end) / len(definitive) * 100, 2)
            if definitive and len(definitive) == total
            else None
        ),
        "end_to_end_evaluated": len(definitive),
        "status_breakdown": breakdown,
    }
