"""Sealed version-handover rules exercised against the real service layer.

Run inside the backend environment against PostgreSQL, on top of the migrated
schema. Each test creates freshly generated batches so comparisons never collide.
"""
import random
import uuid

import pytest

from src.database import migrate, pool
from src.domain import versions
from src.enums import Role
from src.errors import Problem
from src.models import users
from src.schemas.datasets import DatasetInput
from src.security import password_digest
from src.services import datasets as data_service
from src.services import versions as gates


@pytest.fixture(scope="session", autouse=True)
def _schema():
    pool.open(wait=True)
    migrate()
    # The service lets any active account act as an audit subject; tests need
    # analyst and reviewer rows to stand in for the desk and the reviewers.
    with pool.connection() as conn:
        for role in Role:
            if users.by_username(conn, role.value) is None:
                users.insert(conn, role.value, role.value, password_digest("test-password"))
    yield
    pool.close()


@pytest.fixture(autouse=True)
def _fresh_registry():
    # Each test starts from a clean registry and empty collections so fixed-seed
    # batches never collide and every test begins with the baseline serving.
    with pool.connection() as conn:
        conn.execute(
            """TRUNCATE runs, version_submissions, version_gates, run_training_items,
            gate_test_items, revealed_receipts, revealed_datasets, model_versions,
            reviews, audit_events, datasets CASCADE"""
        )
        from src.models import versions as registry
        registry.ensure_baseline(conn)
    yield


def _rows(count, prefix, seed, pending=0):
    rng = random.Random(seed)
    rows = []
    for index in range(count):
        match = round(rng.uniform(25, 100), 1)
        seal = int(rng.random() > 0.24)
        conflicts = int(rng.randint(0, 4))
        age = int(rng.randint(5, 199))
        score = (2.4 * (match < 52) + 2.0 * ((not seal) and conflicts >= 2)
                 + 0.4 * (age > 150) + 2.5 * (conflicts >= 3) + rng.gauss(0, 0.4))
        observed = 1 if index < count - pending else 0
        rows.append({
            "id": f"{prefix}-{index + 1:03d}", "zone": ("east", "court", "studio")[index % 3],
            "receipt_match_pct": match, "seal_intact": seal,
            "adjacent_cubby_conflicts": conflicts, "minutes_since_found": age,
            "minutes_to_close": int(rng.randint(8, 120)),
            "second_check_confirmed": int(score > 2) if observed else 0, "observed": observed,
        })
    return rows


def _ingest(name, rows):
    return data_service.ingest(DatasetInput(name=name, rows=rows), None)


def _user_id(username):
    with pool.connection() as conn:
        return conn.execute("SELECT id FROM users WHERE username=%s", (username,)).fetchone()["id"]


def _open(tag, training_seed, blind_seed, candidate):
    suffix = f"{uuid.uuid4().hex[:8]}-{tag}"
    train = _ingest(f"t-{suffix}.csv", _rows(180, f"t{suffix}", training_seed))
    blind = _ingest(f"s-{suffix}.csv", _rows(120, f"s{suffix}", blind_seed))
    return gates.open_gate(blind["id"], train["id"], candidate, _user_id("analyst"))


def _seal_and_reveal(gate):
    gait = uuid.UUID(gate["gate_id"])
    analyst, reviewer = _user_id("analyst"), _user_id("reviewer")
    gates.submit(gait, "candidate", analyst)
    gates.submit(gait, "incumbent", analyst)
    return gates.reveal(gait, reviewer)


@pytest.fixture(autouse=True)
def _baseline_serving():
    # Registry state is reset per test by _fresh_registry; nothing to re-seed here.
    yield


def test_full_handover_takes_over():
    gate = _open("ho", 300, 1017, "extratrees-240-leaf3-seed942")
    assert gate["incumbent_version"] == versions.BASELINE
    revealed = _seal_and_reveal(gate)
    assert revealed["result"]["passed"] is True
    assert len(revealed["predictions"]) == 2
    assert len(revealed["receipts"]) == revealed["blind_items"]
    approved = gates.approve(uuid.UUID(gate["gate_id"]), "Candidate cleared the gate and won.", _user_id("reviewer"))
    assert approved["review"]["outcome"] == "took_over"
    assert gates.catalogue()["serving"] == "extratrees-240-leaf3-seed942"


def test_retry_cannot_replace_sealed_predictions():
    gate = _open("rt", 300, 1017, "extratrees-240-leaf3-seed942")
    gait, analyst = uuid.UUID(gate["gate_id"]), _user_id("analyst")
    gates.submit(gait, "candidate", analyst)
    with pytest.raises(Problem) as error:
        gates.submit(gait, "candidate", analyst)
    assert error.value.status == 409 and error.value.code == "submission_locked"


def test_reveal_requires_both_predictions():
    gate = _open("pm", 300, 1017, "extratrees-240-leaf3-seed942")
    gait = uuid.UUID(gate["gate_id"])
    gates.submit(gait, "candidate", _user_id("analyst"))
    with pytest.raises(Problem) as error:
        gates.reveal(gait, _user_id("reviewer"))
    assert error.value.code == "prediction_missing"


def test_reissued_trained_ticket_is_excluded_not_scored():
    # A fresh batch that reissues some objects a model already learned from:
    # those tickets are dropped from the blind test, but the rest still stands.
    gate = _open("rs", 300, 1017, "extratrees-240-leaf3-seed942")
    _seal_and_reveal(gate)
    base = _rows(120, "reissued", 1023)
    # Reissue 20 tickets that match the objects the earlier gate's model trained on.
    train_rows = _rows(180, "rtrain", 300)
    copies = [{"id": f"copy-{row['id']}", **{k: v for k, v in row.items() if k != "id"}}
              for row in train_rows[:20]]
    mixed = base[:100] + copies
    train = _ingest(f"t3-{uuid.uuid4().hex[:8]}.csv", _rows(180, "t3", 305))
    blind = _ingest(f"s3-{uuid.uuid4().hex[:8]}.csv", mixed)
    gate2 = gates.open_gate(blind["id"], train["id"], "extratrees-120-leaf2-seed942", _user_id("analyst"))
    # The 20 reissued tickets are excluded, leaving the 100 fresh tickets.
    assert gate2["blind_items"] == 100
    gait = uuid.UUID(gate2["gate_id"])
    gates.submit(gait, "candidate", _user_id("analyst"))
    gates.submit(gait, "incumbent", _user_id("analyst"))
    revealed = gates.reveal(gait, _user_id("reviewer"))
    scored_ids = {receipt["item_id"] for receipt in revealed["receipts"]}
    assert not any(item.startswith("copy-") for item in scored_ids)


def test_candidate_must_beat_serving_not_just_threshold():
    # A clearly weaker candidate can still clear the 0.83 threshold; the gate
    # must refuse it unless it also beats the version serving at that moment.
    gate = _open("lose", 302, 1010, "extratrees-120-leaf6-seed942")
    revealed = _seal_and_reveal(gate)
    candidate = revealed["result"]["candidate"]
    incumbent = revealed["result"]["incumbent"]
    assert candidate["gate_met"] is True
    assert candidate["won"] is False
    with pytest.raises(Problem) as error:
        gates.approve(uuid.UUID(gate["gate_id"]), "Candidate missed a bar.", _user_id("reviewer"))
    assert error.value.code == "gate_not_met"


def _force_pass(gate_id):
    """Simulate a clear-and-win verdict so handover ordering can be tested apart
    from the fragile AUC outcome of any one fixture."""
    with pool.connection() as conn:
        conn.execute(
            """UPDATE version_gates SET result = result || %s WHERE id=%s""",
            ('{"passed": true, "reason": "candidate_clears_gate_and_wins"}', gate_id),
        )


def test_second_approval_on_opened_batch_retains_blind_result():
    a = _open("ca", 300, 1017, "extratrees-240-leaf3-seed942")
    b = _open("cb", 301, 1017, "extratrees-120-leaf2-seed942")
    for gate in (a, b):
        _seal_and_reveal(gate)
        _force_pass(uuid.UUID(gate["gate_id"]))
    reviewer = _user_id("reviewer")
    first = gates.approve(uuid.UUID(a["gate_id"]), "First approval takes over.", reviewer)
    assert first["review"]["outcome"] == "took_over"
    second = gates.approve(uuid.UUID(b["gate_id"]), "Second approval on an opened batch.", reviewer)
    assert second["review"]["outcome"] == "retained_blind_result"
    assert second["review"]["verdict"] == "approve"
    assert gates.catalogue()["serving"] == "extratrees-240-leaf3-seed942"


def _approve_in_thread(gate_id, reviewer, results, key):
    try:
        results[key] = gates.approve(uuid.UUID(gate_id), "Concurrent approval.", reviewer)
    except Problem as error:  # pragma: no cover - surfaced by the assertion below
        results[key] = error


def test_concurrent_approvals_of_two_gates_hand_over_once():
    import threading

    a = _open("ta", 300, 1017, "extratrees-240-leaf3-seed942")
    b = _open("tb", 301, 1017, "extratrees-120-leaf2-seed942")
    for gate in (a, b):
        _seal_and_reveal(gate)
        _force_pass(uuid.UUID(gate["gate_id"]))
    reviewer = _user_id("reviewer")
    results = {}
    threads = [
        threading.Thread(target=_approve_in_thread, args=(gate["gate_id"], reviewer, results, gate["gate_id"]))
        for gate in (a, b)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    outcomes = sorted(result["review"]["outcome"] for result in results.values()
                      if not isinstance(result, Problem))
    # Exactly one takes over; the other keeps its blind result for a fresh batch.
    assert outcomes == ["retained_blind_result", "took_over"]
    version_rows = [row for row in gates.catalogue()["versions"] if row["status"] == "serving"]
    assert len(version_rows) == 1


def test_sealed_batch_hides_outcome_until_revealed():
    gate = _open("hide", 300, 1017, "extratrees-240-leaf3-seed942")
    detail = data_service.detail(uuid.UUID(gate["dataset_id"]))
    assert detail["sealed"] is True and detail["rows"] is None and detail["preview"] == []
