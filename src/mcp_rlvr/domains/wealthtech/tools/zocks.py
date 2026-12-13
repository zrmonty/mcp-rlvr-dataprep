"""Zocks pre-scrubbed meeting intelligence tool (strips verbatim transcripts)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .common import DownstreamCredential, ProvenanceModel
from .connectors import fetch_zocks_meeting_prep


class ZocksMeetingPrepInput(BaseModel):
    """Input for Zocks meeting prep topics and follow-ups."""

    model_config = ConfigDict(extra="forbid")
    household_id: str = Field(..., min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


class ZocksMeetingPrepOutput(ProvenanceModel):
    """Strict Pydantic allowlist: strips verbatim audio transcripts and recording URLs."""

    household_id: str
    last_zocks_meeting_date: str
    meeting_title: str
    key_topics: list[str]
    open_follow_ups: list[str]
    client_sentiment: str


async def run_get_zocks_meeting_prep(
    args: dict[str, Any],
    cred: DownstreamCredential,
    *,
    redact_pii: bool = True,
) -> dict[str, Any]:
    """Fetch Zocks meeting topics and open follow-ups without verbatim transcripts."""
    del redact_pii
    parsed = ZocksMeetingPrepInput.model_validate(args)
    raw = await fetch_zocks_meeting_prep(parsed.household_id, cred)
    projected = {
        **raw,
        "source_system": "zocks",
        "as_of_date": str(raw.get("as_of_date") or raw["last_zocks_meeting_date"]),
    }
    return ZocksMeetingPrepOutput.model_validate(projected).model_dump(mode="json")
