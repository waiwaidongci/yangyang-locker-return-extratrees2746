from uuid import uuid4

from psycopg.types.json import Jsonb


SUMMARY = ("id, dataset_id, parameters, state, attempts, created_at, finished_at, failure, "
           "model_version, predictions_digest, gate_id, gate_role")


def enqueue(conn, data, actor, key):
    params = Jsonb(data.parameters.model_dump())
    created = conn.execute(
        f"""INSERT INTO runs(id,dataset_id,parameters,created_by,request_key)
        VALUES (%s,%s,%s,%s,%s) ON CONFLICT(created_by,request_key) DO NOTHING RETURNING {SUMMARY}""",
        (uuid4(), data.dataset_id, params, actor, key),
    ).fetchone()
    if created:
        return created, True
    existing = conn.execute(
        f"SELECT {SUMMARY} FROM runs WHERE created_by=%s AND request_key=%s", (actor, key),
    ).fetchone()
    return existing, False


def create_gate_run(conn, dataset_id, actor, gate_id, role, version, report, predictions_digest):
    """A gate scoring run is written whole: it never waits in the worker queue."""
    run_id = uuid4()
    conn.execute(
        """INSERT INTO runs(id,dataset_id,created_by,state,parameters,report,finished_at,model_version,
            predictions_digest,gate_id,gate_role)
        VALUES (%s,%s,%s,'succeeded','{}',%s,now(),%s,%s,%s,%s)""",
        (run_id, dataset_id, actor, Jsonb(report), version, predictions_digest, gate_id, role),
    )
    return run_id


def retrieve(conn, run_id, lock=False):
    statement = "SELECT * FROM runs WHERE id=%s FOR UPDATE" if lock else "SELECT * FROM runs WHERE id=%s"
    return conn.execute(statement, (run_id,)).fetchone()


def latest(conn, state, limit, offset):
    if state is None:
        query = f"SELECT {SUMMARY} FROM runs"
        args = ()
    else:
        query = f"SELECT {SUMMARY} FROM runs WHERE state=%s"
        args = (state,)
    return conn.execute(query + " ORDER BY created_at DESC,id DESC LIMIT %s OFFSET %s", (*args, limit, offset)).fetchall()


def claim(conn):
    job = conn.execute(
        """WITH candidate AS (
            SELECT id FROM runs
            WHERE state='queued' OR (state='running' AND lease_until<now() AND attempts<3)
            ORDER BY created_at,id FOR UPDATE SKIP LOCKED LIMIT 1
        ) UPDATE runs r SET state='running', attempts=r.attempts+1, claim_token=%s,
            lease_until=now()+interval '3 minutes'
        FROM candidate c WHERE r.id=c.id RETURNING r.*""", (uuid4(),),
    ).fetchone()
    if job is None:
        conn.execute(
            """UPDATE runs SET state='failed', failure='Worker lease expired three times.',
            finished_at=now(), claim_token=NULL, lease_until=NULL
            WHERE state='running' AND lease_until<now() AND attempts>=3"""
        )
    return job


def finish(conn, run_id, claim_token, report, failure, version, predictions_digest, trained_items):
    state = "failed" if failure else "succeeded"
    payload = Jsonb(report) if report is not None else None
    saved = conn.execute(
        """UPDATE runs SET state=%s, report=%s, failure=%s, finished_at=now(),
        lease_until=NULL, claim_token=NULL, model_version=%s, predictions_digest=%s
        WHERE id=%s AND claim_token=%s AND state='running' RETURNING id""",
        (state, payload, failure, version, predictions_digest, run_id, claim_token),
    ).fetchone()
    if saved and report is not None:
        # These tickets actually fitted the model; later reuse must exclude them.
        for item_id, item_fingerprint in trained_items:
            conn.execute(
                """INSERT INTO run_training_items(run_id,item_id,item_fingerprint)
                VALUES (%s,%s,%s) ON CONFLICT DO NOTHING""",
                (run_id, item_id, item_fingerprint),
            )
    return saved
