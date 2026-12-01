import json
import logging

from src.database import pool
from src.domain import algorithm, decision, versions
from src.domain.contract import Parameters
from src.models import audit, datasets, runs, versions as registry


logger = logging.getLogger(__name__)


def process_one():
    with pool.connection() as conn:
        job = runs.claim(conn)
        if job is None:
            return False
        dataset = datasets.retrieve(conn, job["dataset_id"])
        version = registry.serving(conn) or registry.ensure_baseline(conn)
        excluded = frozenset(registry.closed_fingerprints(conn))
    report = None
    failure = None
    result = None
    try:
        parameters = Parameters.model_validate(job["parameters"])
        result = algorithm.evaluate(dataset["rows"], parameters, version, excluded=excluded)
        records = result["records"]
        if not records or any(set(record) != set(records[0]) for record in records):
            raise ValueError("Calculation returned inconsistent output rows.")
        report = {
            "dataset_sha256": dataset["checksum"],
            "observations": dataset["row_count"],
            "metrics": result["metrics"],
            "diagnostics": result["diagnostics"],
            "handoff": decision.handoff(result),
            "artifact": {"columns": list(records[0]), "records": records},
        }
        json.dumps(report, allow_nan=False)
    except ValueError as error:
        failure = str(error)[:300]
        report = None
    except Exception:
        logger.exception("Run %s failed", job["id"])
        failure = "Calculation failed. Review the runtime log and submit a new run."
        report = None
    with pool.connection() as conn:
        saved = runs.finish(
            conn, job["id"], job["claim_token"], report, failure,
            version if report is not None else None,
            result["predictions_digest"] if report is not None else None,
            result["trained_items"] if report is not None else [],
        )
        if saved:
            audit.record(conn, job["created_by"], "run.failed" if failure else "run.succeeded",
                         job["id"], {"attempt": job["attempts"],
                                     "model_version": None if report is None else version})
    return True
