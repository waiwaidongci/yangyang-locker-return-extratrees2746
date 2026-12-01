from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query

from src.cache import write_allowed
from src.enums import Role, Verdict
from src.errors import Problem
from src.security import current_user, require
from src.schemas.versions import GateInput, GateReview, GateSubmission, GateView, VersionCatalogue
from src.services import versions as gates


router = APIRouter(prefix="/model-versions", tags=["Version handover"])


@router.get("", response_model=VersionCatalogue)
def catalogue(_user=Depends(current_user)):
    return gates.catalogue()


@router.get("/gates", response_model=list[GateView])
def list_gates(
    state: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
    offset: Annotated[int, Query(ge=0)] = 0,
    _user=Depends(current_user),
):
    if state not in (None, "collecting", "revealed"):
        raise Problem(422, "invalid_state", "State must be collecting or revealed.")
    return gates.listing(state, limit, offset)


@router.post("/gates", response_model=GateView, status_code=201)
def open_gate(data: GateInput, user=Depends(require(Role.ANALYST))):
    if not write_allowed(f"gate:{user['id']}", 10):
        raise Problem(429, "gate_limited", "Comparison quota reached.")
    return gates.open_gate(data.dataset_id, data.training_dataset_id, data.candidate_version, user["id"])


@router.get("/gates/{gate_id}", response_model=GateView)
def gate_detail(gate_id: UUID, _user=Depends(current_user)):
    return gates.detail(gate_id)


@router.post("/gates/{gate_id}/predictions", response_model=GateView)
def submit_prediction(gate_id: UUID, data: GateSubmission, user=Depends(require(Role.ANALYST))):
    if not write_allowed(f"gate-submit:{user['id']}", 20):
        raise Problem(429, "gate_limited", "Submission quota reached.")
    return gates.submit(gate_id, data.role, user["id"])


@router.post("/gates/{gate_id}/reveal", response_model=GateView)
def reveal(gate_id: UUID, user=Depends(require(Role.REVIEWER))):
    return gates.reveal(gate_id, user["id"])


@router.put("/gates/{gate_id}/review", response_model=GateView)
def review(gate_id: UUID, data: GateReview, user=Depends(require(Role.REVIEWER))):
    if data.verdict == Verdict.APPROVE:
        return gates.approve(gate_id, data.note, user["id"])
    return gates.reject(gate_id, data.note, user["id"])
