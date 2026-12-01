"""Sealed blind handover of model versions.

A gate holds one unopened batch of completed tickets. The candidate and the
version serving at that moment each score that same batch privately; neither
sees the other's predictions or any outcome. Only after both prediction sets are
submitted are the outcomes revealed, at which point the batch opens for training.

Neither version learns from the batch it is judged on: both fit on the batch the
gate records as its training source, and any object one of our models already
learned from is dropped from the comparison by fingerprint, so a reissued ticket
for a trained item cannot smuggle in a remembered answer.

The first approval on a gate hands over scoring. A concurrent second approval on
the same batch keeps its sealed result but cannot serve; it must win a fresh,
still-unopened batch against whoever serves by then.
"""

from sklearn.metrics import roc_auc_score

from src.database import pool
from src.domain import algorithm, versions
from src.domain.contract import Parameters
from src.domain.decision import RULE
from src.errors import Problem
from src.models import audit, datasets, runs, versions as registry


TRAIN_MIN_ROWS = 40


def _thresholds(rule=RULE):
    return {
        "metric": rule["metric"],
        "operator": rule["operator"],
        "threshold": rule["threshold"],
        "win_margin": 0.0,
        "require_strict_win": True,
    }


def _training(conn, dataset_id, closed=frozenset()):
    record = datasets.retrieve(conn, dataset_id)
    if record is None:
        raise Problem(404, "training_missing", "The training batch was not found.")
    rows = [row for row in record["rows"] if row["observed"] and versions.fingerprint(row) not in closed]
    if len(rows) < TRAIN_MIN_ROWS:
        raise Problem(
            422, "training_insufficient",
            "The training batch needs at least forty completed tickets no model has already learned from.",
        )
    return record, rows


def _plan(train_rows, blind_rows, closed):
    """Freeze which tickets each role fits on and which it scores.

    ``closed`` holds objects that must not appear in a blind test: anything a
    model already learned from, anything whose outcome was already opened, and
    anything sitting in another open comparison. A reissued ticket for such an
    object is dropped from the blind set, not counted, but the rest of the batch
    still stands. The blind set also drops tickets that reissue the training
    batch itself, since both versions already know those answers.
    """
    train = sorted(row["id"] for row in train_rows)
    trained_here = {versions.fingerprint(row) for row in train_rows}
    blind = sorted(row["id"] for row in blind_rows
                   if row["observed"]
                   and versions.fingerprint(row) not in closed
                   and versions.fingerprint(row) not in trained_here)
    return {"train_ids": train, "blind_ids": blind}


def open_gate(dataset_id, training_dataset_id, candidate, actor, rule=RULE):
    if not versions.registered(candidate):
        raise Problem(422, "unknown_version", "Unknown candidate model version.")
    with pool.connection() as conn:
        batch = datasets.retrieve(conn, dataset_id)
        if batch is None:
            raise Problem(404, "dataset_missing", "Sealed batch was not found.")
        training = datasets.retrieve(conn, training_dataset_id)
        if training is None:
            raise Problem(404, "training_missing", "The training batch was not found.")
        if batch["checksum"] == training["checksum"]:
            raise Problem(409, "batch_not_independent",
                          "The sealed batch must differ from the batch the models are fitted on.")
        if registry.gate_for_dataset(conn, dataset_id) is not None:
            raise Problem(409, "gate_open", "That sealed batch already has an open comparison.")
        if registry.gate_for_checksum(conn, batch["checksum"]) is not None:
            raise Problem(409, "batch_already_compared",
                          "These exact tickets already served a comparison. Use an unopened batch.")
        incumbent = registry.serving(conn) or registry.ensure_baseline(conn)
        if candidate == incumbent:
            raise Problem(409, "candidate_is_serving", "The candidate already serves this desk.")
        if registry.version_held(conn, candidate):
            raise Problem(409, "version_held", "That version already decided a handover. Register another.")
        closed = registry.closed_fingerprints(conn)
        _, usable = _training(conn, training_dataset_id, closed)
        plan = _plan(usable, batch["rows"], closed)
        if len(plan["blind_ids"]) < 2:
            raise Problem(422, "no_blind_tickets",
                          "No completed ticket in this batch is still unopened after excluding trained and revealed objects.")
        gate_id = registry.create_gate(
            conn, dataset_id, batch["checksum"], training_dataset_id, candidate, incumbent,
            _thresholds(rule), plan, actor,
        )
        audit.record(conn, actor, "gate.opened", gate_id,
                     {"candidate_version": candidate, "incumbent_version": incumbent,
                      "training_usable_tickets": len(plan["train_ids"]), "blind_tickets": len(plan["blind_ids"]),
                      "excluded_tickets": len(batch["rows"]) - len(plan["blind_ids"])})
    return fetch(gate_id)


def _normalise(value):
    return value.item() if hasattr(value, "item") else value


def submit(gate_id, role, actor):
    """Privately score one role. A retry never replaces an already-sealed set."""
    if role not in ("candidate", "incumbent"):
        raise Problem(422, "unknown_role", "Role must be candidate or incumbent.")
    with pool.connection() as conn:
        gate = registry.gate(conn, gate_id)
        if gate is None:
            raise Problem(404, "gate_missing", "Comparison was not found.")
        if gate["state"] != "collecting":
            raise Problem(409, "gate_revealed", "This comparison is already decided; predictions are locked.")
        if registry.gate_submission(conn, gate_id, role) is not None:
            raise Problem(
                409, "submission_locked",
                "A prediction set is already sealed for this role. Retries cannot replace it.",
            )
        version = gate[f"{role}_version"]
        parameters = Parameters()
        plan = gate["plan"]
        batch = datasets.retrieve(conn, gate["dataset_id"])
        train_batch = datasets.retrieve(conn, gate["training_dataset_id"])
        # Fit only the tickets frozen at open, and score only the frozen blind set.
        train_index = {row["id"]: row for row in train_batch["rows"]}
        blind_index = {row["id"]: row for row in batch["rows"]}
        train_rows = [train_index[item] for item in plan["train_ids"]]
        blind_rows = [blind_index[item] for item in plan["blind_ids"]]
        try:
            result = algorithm.sealed(train_rows, blind_rows, parameters, version)
        except ValueError as error:
            raise Problem(422, "invalid_observations", str(error)) from None
        report = {
            "dataset_sha256": gate["dataset_sha256"],
            "observations": len(blind_rows),
            "parameters": parameters.model_dump(),
            "diagnostics": result["diagnostics"],
            # Stored privately. Readback exposes these only after the outcome is revealed.
            "artifact": {"columns": list(result["records"][0]),
                         "records": [{key: _normalise(value) for key, value in record.items()}
                                     for record in result["records"]]},
        }
        run_id = registry.attach_run(
            conn, gate_id, role, gate["dataset_id"], actor, version,
            result["predictions_digest"], report, result["trained_items"],
        )
        registry.attach_test_items(conn, gate_id, result["records"],
                                   {row["id"]: row for row in batch["rows"]})
        registry.record_submission(conn, gate_id, role, run_id, result["predictions_digest"], actor)
        audit.record(conn, actor, "gate.submitted", gate_id,
                     {"role": role, "version": version, "predictions_digest": result["predictions_digest"]})
    return fetch(gate_id)


def reveal(gate_id, actor):
    with pool.connection() as conn:
        gate = registry.gate(conn, gate_id)
        if gate is None:
            raise Problem(404, "gate_missing", "Comparison was not found.")
        if gate["state"] != "collecting":
            raise Problem(409, "gate_revealed", "This comparison is already decided.")
        pending = registry.gate_submissions(conn, gate_id)
        if {row["role"] for row in pending} != {"candidate", "incumbent"}:
            raise Problem(409, "prediction_missing",
                          "Seal both prediction sets before revealing the outcomes.")
        sealed_runs = {row["gate_role"]: row for row in registry.gate_runs(conn, gate_id)}
        for role, submission in ((row["role"], row) for row in pending):
            if role not in sealed_runs or sealed_runs[role]["predictions_digest"] != submission["predictions_digest"]:
                raise Problem(409, "prediction_drift", "Sealed predictions no longer match their runs.")
        batch = datasets.retrieve(conn, gate["dataset_id"])
        blind_ids = gate["plan"]["blind_ids"]
        blind_index = {row["id"]: row for row in batch["rows"]}
        outcome = {item: blind_index[item]["second_check_confirmed"] for item in blind_ids}
        scored = _score(batch["rows"], sealed_runs, outcome, blind_ids)
        result = _verdict(scored, gate["thresholds"])
        registry.reveal(conn, gate_id, result)
        for record in scored["receipts"]:
            registry.record_receipt(conn, gate["dataset_id"], gate_id, record["id"], record["fingerprint"],
                                    {"second_check_confirmed": record["actual"]})
        registry.record_revealed_dataset(conn, gate["dataset_id"], batch["checksum"], gate_id)
        registry.reveal_test_items(conn, gate_id)
        audit.record(conn, actor, "gate.revealed", gate_id,
                     {"candidate_auc": result["candidate"]["auc"],
                      "incumbent_auc": result["incumbent"]["auc"], "passed": result["passed"]})
    return fetch(gate_id)


def _artifact(run):
    report = run["report"]
    return report.get("artifact", report)["records"]


def _score(batch_rows, sealed_runs, outcome, blind_ids):
    receipts = []
    by_id = {row["id"]: row for row in batch_rows}
    role_records = {role: _artifact(run) for role, run in sealed_runs.items()}
    if [record["id"] for record in role_records["candidate"]] != blind_ids \
            or [record["id"] for record in role_records["incumbent"]] != blind_ids:
        raise Problem(409, "prediction_scope",
                      "The two versions did not score the same tickets; reopen with a clean batch.")
    scores = {role: [record["second_check_probability"] for record in records]
              for role, records in role_records.items()}
    labels = [outcome[item] for item in blind_ids]
    if len(set(labels)) < 2:
        raise Problem(409, "outcome_one_sided",
                      "The revealed batch holds a single outcome; no version can be compared.")
    for record in role_records["candidate"]:
        receipts.append({
            "id": record["id"], "fingerprint": versions.fingerprint(by_id[record["id"]]),
            "actual": outcome[record["id"]], "probability": record["second_check_probability"],
            "route_reason": record["route_reason"],
        })
    return {
        "candidate": {"auc": float(round(roc_auc_score(labels, scores["candidate"]), 6)), "items": len(labels)},
        "incumbent": {"auc": float(round(roc_auc_score(labels, scores["incumbent"]), 6)), "items": len(labels)},
        "receipts": receipts,
        "item_ids": blind_ids,
    }


def _verdict(scored, thresholds):
    candidate_auc = float(scored["candidate"]["auc"])
    incumbent_auc = float(scored["incumbent"]["auc"])
    gate_met = bool(candidate_auc >= thresholds["threshold"])
    won = bool(candidate_auc > incumbent_auc if thresholds.get("require_strict_win", True)
              else candidate_auc >= incumbent_auc)
    passed = bool(gate_met and won)
    reason = ("candidate_below_threshold" if not gate_met
              else "candidate_did_not_win" if not won
              else "candidate_clears_gate_and_wins")
    return {
        "metric": thresholds["metric"],
        "threshold": thresholds["threshold"],
        "win_margin": thresholds.get("win_margin", 0.0),
        "candidate": {**scored["candidate"], "gate_met": gate_met, "won": won},
        "incumbent": scored["incumbent"],
        "items": len(scored["item_ids"]),
        "passed": passed,
        "reason": reason,
    }


def approve(gate_id, note, actor):
    with pool.connection() as conn:
        # Serialise handover across gates. Two concurrent approvals on different
        # batches must each re-read who serves; the one that loses keeps its result.
        conn.execute("SELECT pg_advisory_xact_lock(71929)")
        gate = registry.gate(conn, gate_id, lock=True)
        if gate is None:
            raise Problem(404, "gate_missing", "Comparison was not found.")
        if gate["state"] != "revealed":
            raise Problem(409, "gate_not_sealed", "Approve only after both predictions and the outcome are in.")
        if gate["review_verdict"] is not None:
            raise Problem(409, "gate_reviewed", "This comparison already has a final decision.")
        if not gate["result"]["passed"]:
            raise Problem(409, "gate_not_met",
                          "The candidate neither cleared the threshold nor won. Keep the serving version.")
        serving = registry.serving_record(conn)
        if serving is not None and serving["version"] != gate["incumbent_version"]:
            # A concurrent approval already handed over. This sealed result stands
            # as evidence, but the version cannot serve without a fresh blind win.
            registry.decide(conn, gate_id, "approve", note, actor, "retained_blind_result")
            audit.record(conn, actor, "gate.retained", gate_id,
                         {"note": note, "serving_version": serving["version"], "fresh_batch_required": True})
        else:
            candidate_run = next(row for row in registry.gate_runs(conn, gate_id) if row["gate_role"] == "candidate")
            registry.retire_serving(conn)
            registry.install_gate_version(conn, gate["candidate_version"], gate_id, gate["dataset_id"],
                                          candidate_run["id"], actor)
            registry.decide(conn, gate_id, "approve", note, actor, "took_over")
            audit.record(conn, actor, "version.serving", gate["candidate_version"],
                         {"gate_id": str(gate_id), "previous_version": gate["incumbent_version"]})
    return fetch(gate_id)


def reject(gate_id, note, actor):
    with pool.connection() as conn:
        gate = registry.gate(conn, gate_id)
        if gate is None:
            raise Problem(404, "gate_missing", "Comparison was not found.")
        if gate["review_verdict"] is not None:
            raise Problem(409, "gate_reviewed", "This comparison already has a final decision.")
        registry.decide(conn, gate_id, "reject", note, actor, "rejected")
        audit.record(conn, actor, "gate.rejected", gate_id, {"note": note})
    return fetch(gate_id)


def catalogue():
    with pool.connection() as conn:
        serving = registry.serving_record(conn)
        history = registry.version_history(conn)
    return {
        "registered": versions.catalogue(),
        "serving": serving["version"] if serving else None,
        "versions": [
            {"version": row["version"], "status": row["status"], "source": row["source"],
             "gate_id": str(row["gate_id"]) if row["gate_id"] else None,
             "approved_at": row["approved_at"], "retired_at": row["retired_at"]}
            for row in history
        ],
    }


def detail(gate_id):
    return fetch(gate_id)


def listing(state, limit, offset):
    with pool.connection() as conn:
        rows = registry.gate_latest(conn, state, limit, offset)
    return [fetch(str(row["id"])) for row in rows]


def fetch(gate_id):
    with pool.connection() as conn:
        gate = registry.gate(conn, gate_id)
        if gate is None:
            raise Problem(404, "gate_missing", "Comparison was not found.")
        sealed = registry.gate_submissions(conn, gate_id)
        runs_by_role = [run for run in registry.gate_runs(conn, gate_id) if run["gate_role"]]
        serving = registry.serving_record(conn)
        revealed = gate["state"] == "revealed"
        return {
            "gate_id": str(gate["id"]),
            "dataset_id": str(gate["dataset_id"]),
            "dataset_sha256": gate["dataset_sha256"],
            "training_dataset_id": str(gate["training_dataset_id"]),
            "candidate_version": gate["candidate_version"],
            "incumbent_version": gate["incumbent_version"],
            "state": gate["state"],
            "submissions": [
                {"role": row["role"], "run_id": str(row["run_id"]),
                 "predictions_digest": row["predictions_digest"],
                 "submitted_by": row["submitted_by"], "submitted_at": row["submitted_at"]}
                for row in sealed
            ],
            "both_submitted": {row["role"] for row in sealed} == {"candidate", "incumbent"},
            "blind_items": len(gate["plan"]["blind_ids"]),
            "thresholds": gate["thresholds"],
            # Predictions stay hidden until the outcome is revealed.
            "predictions": ([
                {"role": entry["role"], "run_id": str(entry["run_id"]),
                 "predictions_digest": entry["predictions_digest"], "records": _artifact(run)}
                for entry in sealed
                for run in runs_by_role if run["gate_role"] == entry["role"]
            ] if revealed else None),
            "result": gate["result"],
            "review": ({"verdict": gate["review_verdict"], "note": gate["review_note"],
                        "reviewed_by": gate["reviewed_by"], "reviewed_at": gate["reviewed_at"],
                        "outcome": gate["outcome"]}
                       if gate["review_verdict"] else None),
            "revealed_at": gate["revealed_at"],
            "serving": ({"version": serving["version"], "source": serving["source"],
                         "gate_id": str(serving["gate_id"]) if serving["gate_id"] else None,
                         "approved_at": serving["approved_at"]} if serving else None),
            "receipts": ([{"item_id": row["item_id"], "outcomes": row["outcomes"],
                           "revealed_at": row["revealed_at"]}
                          for row in registry.receipts_for_gate(conn, gate_id)] if revealed else None),
        }
