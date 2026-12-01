"""Score recovered locker items for second-person verification of reshelving.

A version is a fixed tree-ensemble specification (src/domain/versions.py).
Training rows are the completed tickets the model was fitted on; an item one
fitted model has already learned from is never scored again.
"""

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from src.domain import versions
from src.domain.numeric import matrix, number


EVIDENCE = ("receipt_match_pct", "seal_intact", "adjacent_cubby_conflicts", "minutes_since_found")


def fit(rows, version):
    labels = [row["second_check_confirmed"] for row in rows]
    model = ExtraTreesClassifier(**versions.spec(version))
    return model.fit(matrix(rows, EVIDENCE), labels)


def route(row, probability, params):
    supported = row["seal_intact"] or row["receipt_match_pct"] >= 60
    if row["adjacent_cubby_conflicts"] >= 3 or not supported:
        return "physical-evidence-conflict"
    if probability >= params.recheck_probability:
        return "model-recheck"
    if probability >= params.recheck_probability - 0.12:
        return "near-recheck-threshold"
    return "routine-checklist"


def record(row, probability, params):
    reason = route(row, probability, params)
    return {
        "id": row["id"],
        "second_check_probability": number(probability),
        "zone": row["zone"],
        "minutes_to_close": row["minutes_to_close"],
        "route_reason": reason,
        "review": reason != "routine-checklist",
    }


def _separate(rows, excluded):
    kept = [row for row in rows if versions.fingerprint(row) not in excluded]
    closed = [row for row in kept if row["observed"]]
    waiting = [row for row in kept if not row["observed"]]
    return kept, closed, waiting


def _training_items(rows):
    return [(row["id"], versions.fingerprint(row)) for row in rows]


def evaluate(rows, params, version, excluded=frozenset()):
    ordered = sorted(rows, key=lambda row: row["id"])
    kept, closed, waiting = _separate(ordered, excluded)
    target = [row["second_check_confirmed"] for row in closed]
    if min(np.bincount(target, minlength=2)) < 10:
        raise ValueError("Include at least ten completed locker tickets for each second-check outcome.")
    if any(row["second_check_confirmed"] != 0 for row in waiting):
        raise ValueError("Pending items must use zero for second_check_confirmed.")
    if len(closed) < 4:
        raise ValueError("Too few completed locker tickets remain for a held-out quarter.")
    train, test = train_test_split(closed, test_size=0.25, random_state=versions.spec(version)["random_state"],
                                   stratify=target)
    model = fit(train, version)
    known = [row["second_check_confirmed"] for row in test]
    holdout = model.predict_proba(matrix(test, EVIDENCE))[:, 1]
    if waiting:
        model = fit(closed, version)
        estimates = model.predict_proba(matrix(waiting, EVIDENCE))[:, 1]
        candidates = waiting
    else:
        estimates = holdout
        candidates = test

    records = [record(row, probability, params) for row, probability in zip(candidates, estimates)]
    return {
        "metrics": {
            "holdout_recheck_auc": number(roc_auc_score(known, holdout)),
            "holdout_probability_brier": number(brier_score_loss(known, holdout)),
            "holdout_balanced_accuracy": number(balanced_accuracy_score(known, holdout >= params.recheck_probability)),
        },
        "diagnostics": {
            "holdout_items": len(test),
            "release_source": "pending" if waiting else "held-out-replay",
            "recheck_probability": params.recheck_probability,
            "excluded_trained_items": len(ordered) - len(kept),
            "trained_items": len(closed),
            "model_version": version,
            "gini_feature_importance": dict(zip(EVIDENCE, map(number, model.feature_importances_))),
        },
        "records": records,
        "trained_items": _training_items(closed),
        "predictions_digest": versions.predictions_digest(records),
    }


def sealed(training_rows, blind_rows, params, version):
    """Score a sealed batch with a model fitted only on the training batch.

    Both versions of a comparison run through this same path, so neither can
    tune on the batch it is judged against. Callers pass the exact tickets
    frozen at open time, so both roles fit and score the same sets.
    """
    closed = [row for row in training_rows if row["observed"]]
    if not closed:
        raise ValueError("The training batch has no completed locker tickets to fit.")
    if min(np.bincount(np.asarray([row["second_check_confirmed"] for row in closed], dtype=int), minlength=2)) < 10:
        raise ValueError("Include at least ten completed locker tickets for each second-check outcome.")
    blind = sorted(blind_rows, key=lambda row: row["id"])
    if not blind:
        raise ValueError("No sealed ticket remains for this comparison.")
    if any(not row["observed"] for row in blind):
        raise ValueError("A sealed comparison batch must contain only completed locker tickets.")
    model = fit(closed, version)
    estimates = model.predict_proba(matrix(blind, EVIDENCE))[:, 1]
    records = [record(row, probability, params) for row, probability in zip(blind, estimates)]
    return {
        "records": records,
        "trained_items": _training_items(closed),
        "predictions_digest": versions.predictions_digest(records),
        "diagnostics": {
            "scored_items": len(records),
            "trained_items": len(closed),
            "recheck_probability": params.recheck_probability,
            "model_version": version,
            "gini_feature_importance": dict(zip(EVIDENCE, map(number, model.feature_importances_))),
        },
    }
