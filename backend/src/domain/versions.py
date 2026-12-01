"""Registered model versions and the object fingerprint used in blind tests.

A version is a fixed tree-ensemble specification. Re-tuning means registering a
new version, never editing an existing one: sealed comparisons and readback
records refer to a version by name, so the name must always mean one model.
"""

import hashlib
import json


# An object is recognised by the evidence summary its ticket carries. A ticket
# reissued for an already-trained object reproduces these fields and is kept
# out of every later blind test. Zone and closing countdown are matched against
# nothing here: they never enter the model.
FINGERPRINT_FIELDS = ("receipt_match_pct", "seal_intact", "adjacent_cubby_conflicts", "minutes_since_found")

# The version that shipped with the service and serves until a candidate takes over.
BASELINE = "extratrees-120-leaf3-seed942"

_SPECS = {
    BASELINE: {"n_estimators": 120, "min_samples_leaf": 3, "random_state": 942},
    "extratrees-240-leaf3-seed942": {"n_estimators": 240, "min_samples_leaf": 3, "random_state": 942},
    "extratrees-120-leaf2-seed942": {"n_estimators": 120, "min_samples_leaf": 2, "random_state": 942},
    "extratrees-120-leaf6-seed942": {"n_estimators": 120, "min_samples_leaf": 6, "random_state": 942},
}


def registered(version: str) -> bool:
    return version in _SPECS


def spec(version: str) -> dict:
    if version not in _SPECS:
        raise ValueError(f"Unknown model version: {version}.")
    return dict(_SPECS[version])


def catalogue() -> list[dict]:
    return [
        {"version": version, "baseline": version == BASELINE, **parameters}
        for version, parameters in _SPECS.items()
    ]


def fingerprint(row: dict) -> str:
    payload = json.dumps([row[field] for field in FINGERPRINT_FIELDS], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def digest(payload) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(),
    ).hexdigest()


def predictions_digest(records) -> str:
    """Fingerprint of a prediction set: identifiers, probabilities and routes."""
    return digest([[record["id"], record["second_check_probability"], record["route_reason"]]
                   for record in records])

