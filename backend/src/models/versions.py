"""Queries for version registration, sealed comparisons and revealed receipts."""

from uuid import uuid4

from psycopg.types.json import Jsonb

from src.domain.versions import BASELINE


def _serving_row(conn):
    return conn.execute(
        """SELECT id, version, status, source, serving_run_id, gate_id, dataset_id, approved_at
        FROM model_versions WHERE status='serving'""",
    ).fetchone()


def serving(conn):
    row = _serving_row(conn)
    return row["version"] if row else None


def ensure_baseline(conn):
    """Register the shipped version as serving until a gate hands over."""
    if _serving_row(conn) is not None:
        return serving(conn)
    conn.execute(
        """INSERT INTO model_versions(id,version,status,source) VALUES (%s,%s,'serving','baseline')
        ON CONFLICT(version) DO NOTHING""",
        (uuid4(), BASELINE),
    )
    return serving(conn)


def serving_record(conn):
    return _serving_row(conn)


def retire_serving(conn):
    conn.execute("UPDATE model_versions SET status='retired', retired_at=now() WHERE status='serving'")


def install_gate_version(conn, version, gate_id, dataset_id, serving_run_id, approved_by):
    conn.execute(
        """INSERT INTO model_versions(id,version,status,source,serving_run_id,gate_id,dataset_id,approved_by)
        VALUES (%s,%s,'serving','gate',%s,%s,%s,%s)""",
        (uuid4(), version, serving_run_id, gate_id, dataset_id, approved_by),
    )
    return _serving_row(conn)


def version_held(conn, version):
    return conn.execute("SELECT 1 FROM model_versions WHERE version=%s", (version,)).fetchone() is not None


def version_history(conn):
    return conn.execute(
        "SELECT * FROM model_versions ORDER BY approved_at, id",
    ).fetchall()


def trained_fingerprints(conn):
    """Every object one of our fitted models has learned from."""
    return {row["item_fingerprint"] for row in conn.execute("SELECT item_fingerprint FROM run_training_items")}


def blind_fingerprints(conn):
    """Objects already scored inside a comparison that has not been revealed."""
    return {row["item_fingerprint"] for row in conn.execute("SELECT item_fingerprint FROM gate_test_items")}


def revealed_fingerprints(conn):
    return {row["item_fingerprint"] for row in conn.execute(
        "SELECT item_fingerprint FROM revealed_receipts")}


def closed_fingerprints(conn):
    """Objects no model may learn from and no later blind test may use: trained
    items (a remembered answer is not a prediction) and already-opened items.
    Tickets under an open comparison are also withheld from training.
    """
    return trained_fingerprints(conn) | revealed_fingerprints(conn) | blind_fingerprints(conn)


def gate_for_dataset(conn, dataset_id):
    return conn.execute(
        "SELECT * FROM version_gates WHERE dataset_id=%s AND state='collecting'", (dataset_id,)
    ).fetchone()


def gate_for_checksum(conn, checksum):
    return conn.execute("SELECT * FROM version_gates WHERE dataset_sha256=%s", (checksum,)).fetchone()


def gate(conn, gate_id, lock=False):
    statement = "SELECT * FROM version_gates WHERE id=%s" + (" FOR UPDATE" if lock else "")
    return conn.execute(statement, (gate_id,)).fetchone()


def gate_latest(conn, state, limit, offset):
    if state is None:
        return conn.execute(
            "SELECT * FROM version_gates ORDER BY created_at DESC, id DESC LIMIT %s OFFSET %s",
            (limit, offset),
        ).fetchall()
    return conn.execute(
        "SELECT * FROM version_gates WHERE state=%s ORDER BY created_at DESC, id DESC LIMIT %s OFFSET %s",
        (state, limit, offset),
    ).fetchall()


def gate_submissions(conn, gate_id):
    return conn.execute(
        """SELECT s.role, s.run_id, s.predictions_digest, s.submitted_at, u.username AS submitted_by
        FROM version_submissions s JOIN users u ON u.id=s.submitted_by
        WHERE s.gate_id=%s ORDER BY s.role""", (gate_id,),
    ).fetchall()


def gate_submission(conn, gate_id, role):
    return conn.execute(
        "SELECT * FROM version_submissions WHERE gate_id=%s AND role=%s", (gate_id, role)
    ).fetchone()


def create_gate(conn, dataset_id, checksum, training_dataset_id, candidate, incumbent, thresholds, plan, actor):
    gate_id = uuid4()
    conn.execute(
        """INSERT INTO version_gates(id,dataset_id,dataset_sha256,training_dataset_id,candidate_version,
            incumbent_version,thresholds,plan,created_by)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
        (gate_id, dataset_id, checksum, training_dataset_id, candidate, incumbent,
         Jsonb(thresholds), Jsonb(plan), actor),
    )
    return gate_id


def record_submission(conn, gate_id, role, run_id, predictions_digest, actor):
    conn.execute(
        """INSERT INTO version_submissions(gate_id,role,run_id,predictions_digest,submitted_by)
        VALUES (%s,%s,%s,%s,%s)""",
        (gate_id, role, run_id, predictions_digest, actor),
    )


def attach_run(conn, gate_id, role, dataset_id, actor, version, digest, report, training_items):
    from src.models import runs as run_models

    run_id = run_models.create_gate_run(conn, dataset_id, actor, gate_id, role, version, report, digest)
    for item_id, item_fingerprint in training_items:
        conn.execute(
            "INSERT INTO run_training_items(run_id,item_id,item_fingerprint) VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
            (run_id, item_id, item_fingerprint),
        )
    return run_id


def attach_test_items(conn, gate_id, records, rows_by_id):
    from src.domain import versions as registry

    for record in records:
        conn.execute(
            """INSERT INTO gate_test_items(gate_id,item_id,item_fingerprint) VALUES (%s,%s,%s)
            ON CONFLICT DO NOTHING""",
            (gate_id, record["id"], registry.fingerprint(rows_by_id[record["id"]])),
        )


def reveal(conn, gate_id, result):
    conn.execute(
        "UPDATE version_gates SET state='revealed', result=%s, revealed_at=now() WHERE id=%s AND state='collecting'",
        (Jsonb(result), gate_id),
    )


def record_receipt(conn, dataset_id, gate_id, item_id, item_fingerprint, outcomes):
    conn.execute(
        """INSERT INTO revealed_receipts(dataset_id,gate_id,item_id,item_fingerprint,outcomes)
        VALUES (%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING""",
        (dataset_id, gate_id, item_id, item_fingerprint, Jsonb(outcomes)),
    )


def record_revealed_dataset(conn, dataset_id, checksum, gate_id):
    conn.execute(
        """INSERT INTO revealed_datasets(dataset_id,dataset_sha256,gate_id) VALUES (%s,%s,%s)
        ON CONFLICT DO NOTHING""",
        (dataset_id, checksum, gate_id),
    )


def reveal_test_items(conn, gate_id):
    """The comparison's ticket outcomes are open; drop the blind-only guard."""
    conn.execute("DELETE FROM gate_test_items WHERE gate_id=%s", (gate_id,))


def decide(conn, gate_id, verdict, note, actor, outcome):
    conn.execute(
        """UPDATE version_gates SET review_verdict=%s, review_note=%s, reviewed_by=%s,
        reviewed_at=now(), outcome=%s WHERE id=%s AND review_verdict IS NULL""",
        (verdict, note, actor, outcome, gate_id),
    )
    return gate(conn, gate_id)


def receipts_for_gate(conn, gate_id):
    return conn.execute(
        """SELECT item_id, item_fingerprint, outcomes, revealed_at FROM revealed_receipts
        WHERE gate_id=%s ORDER BY item_id""", (gate_id,),
    ).fetchall()


def receipts_for_dataset(conn, dataset_id):
    return conn.execute(
        """SELECT item_id, outcomes, revealed_at FROM revealed_receipts
        WHERE dataset_id=%s ORDER BY item_id""", (dataset_id,),
    ).fetchall()


def gate_runs(conn, gate_id):
    return conn.execute(
        "SELECT * FROM runs WHERE gate_id=%s AND gate_role IS NOT NULL ORDER BY gate_role", (gate_id,)
    ).fetchall()
