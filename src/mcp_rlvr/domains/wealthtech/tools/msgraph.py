"""Microsoft Graph upcoming client calendar meetings tool (allowlist-projected)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .common import DownstreamCredential, ProvenanceModel, _utc_today
from .connectors import fetch_upcoming_meetings


class UpcomingMeetingsInput(BaseModel):
    """Input for reading upcoming advisor calendar meetings."""

    model_config = ConfigDict(extra="forbid")
    days_ahead: int = Field(default=7, ge=1, le=30)


class MeetingItem(BaseModel):
    """Strict Pydantic allowlist: strips raw invite HTML bodies and private dial-in PINs."""

    model_config = ConfigDict(extra="ignore")
    meeting_id: str
    subject: str
    start_utc: str
    household_id: str | None = None
    prep_notes: str


class UpcomingMeetingsOutput(ProvenanceModel):
    """Advisor calendar meeting list with provenance metadata."""

    advisor_oid: str
    days_ahead: int
    meetings: list[MeetingItem]


async def run_get_upcoming_client_meetings(
    args: dict[str, Any],
    cred: DownstreamCredential,
    *,
    redact_pii: bool = True,
) -> dict[str, Any]:
    """Fetch upcoming advisor calendar meetings with strict allowlist stripping."""
    del redact_pii
    parsed = UpcomingMeetingsInput.model_validate(args)
    meetings = await fetch_upcoming_meetings(parsed.days_ahead, cred)
    as_of_date = (
        str(meetings[0]["as_of_date"])
        if meetings and meetings[0].get("as_of_date")
        else _utc_today()
    )
    payload = {
        "source_system": "msgraph",
        "as_of_date": as_of_date,
        "advisor_oid": cred.acting_user_oid,
        "days_ahead": parsed.days_ahead,
        "meetings": meetings,
    }
    return UpcomingMeetingsOutput.model_validate(payload).model_dump(mode="json")
