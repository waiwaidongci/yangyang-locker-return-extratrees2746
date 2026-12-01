from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from src.enums import Verdict


class GateInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_id: UUID
    training_dataset_id: UUID
    candidate_version: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._-]+$")


class GateSubmission(BaseModel):
    role: Literal["candidate", "incumbent"]


class GateReview(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    verdict: Verdict
    note: str = Field(min_length=8, max_length=600)


class SubmissionView(BaseModel):
    role: str
    run_id: UUID
    predictions_digest: str
    submitted_by: str
    submitted_at: datetime


class GateView(BaseModel):
    gate_id: UUID
    dataset_id: UUID
    dataset_sha256: str
    training_dataset_id: UUID
    candidate_version: str
    incumbent_version: str
    state: str
    thresholds: dict[str, Any]
    submissions: list[SubmissionView]
    both_submitted: bool
    blind_items: int
    predictions: list[dict[str, Any]] | None
    result: dict[str, Any] | None
    review: dict[str, Any] | None
    revealed_at: datetime | None
    serving: dict[str, Any] | None
    receipts: list[dict[str, Any]] | None


class VersionCatalogue(BaseModel):
    registered: list[dict[str, Any]]
    serving: str | None
    versions: list[dict[str, Any]]
