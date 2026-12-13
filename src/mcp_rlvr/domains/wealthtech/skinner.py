"""Pass 2 deterministic linguistic skinner & OpenAI-compatible prompt skinners.

Adds realistic enterprise prompt noise (terse advisor shorthand, forwarded emails,
Slack pings, filler-word typos, OOD dictation/ticketing formats, and distractors)
while preserving every routing, date, household, and compliance invariant.
"""

from __future__ import annotations

import json
import os
import random
import urllib.request
from typing import Literal

from mcp_rlvr.core.schemas import AuditReport

_TRAIN_STYLES: tuple[str, ...] = (
    "terse_shorthand",
    "forwarded_email",
    "slack_ping",
    "typo_noisy",
    "executive_bullet",
    "distractor_chatter",
)

_OOD_STYLES: tuple[str, ...] = (
    "voice_dictation",
    "crm_handoff_ticket",
    "ops_escalation_fwd",
    "mobile_triage",
)

# Careful: only safe filler words unrelated to compliance/tool-routing keywords are typo-swapped.
_SAFE_TYPO_MAP: dict[str, str] = {
    "immediately": "immediatly",
    "authoritative": "authritative",
    "grounded": "grouned",
    "compliance": "compiance",
    "opportunities": "opprtunities",
    "discrepancies": "discrepncies",
}


def _apply_safe_filler_typos(text: str, rng: random.Random) -> str:
    """Introduce at most 1-2 realistic filler typos without altering routing, quotes, or IDs."""
    # Never mutate single-quoted names, subjects, household IDs, or ISO dates.
    if "'" in text or '"' in text:
        return text
    updated = text
    applied = 0
    for src, dst in _SAFE_TYPO_MAP.items():
        if src in updated and rng.random() < 0.65:
            updated = updated.replace(src, dst, 1)
            applied += 1
            if applied >= 2:
                break
    return updated


class AdvisorLinguisticSkinner:
    """Deterministic multi-register advisor prompt skinner for diverse training and OOD eval."""

    def __init__(self, *, style_mode: Literal["train_diverse", "ood"] = "train_diverse") -> None:
        self.style_mode = style_mode

    def skin_prompt(self, prompt: str, *, seed: int) -> str:
        """Transform surface phrasing using an isolated RNG without altering ground-truth labels."""
        rng = random.Random(seed ^ 0x5A17)
        styles = _OOD_STYLES if self.style_mode == "ood" else _TRAIN_STYLES
        style = styles[rng.randrange(len(styles))]

        if style == "terse_shorthand":
            return f"Quick pre-call check pls -> {prompt} Keep brief grounded + JSON only."
        if style == "forwarded_email":
            return (
                "---------- Forwarded Advisor Note ----------\n"
                "Team,\nNeed pre-meeting verification before 2pm call. "
                f"{prompt}\nThanks,\nDesk Support"
            )
        if style == "slack_ping":
            return (
                f"[#advisor-desk] hey team, client hopped on the calendar early. {prompt} "
                "(only cite verified gateway fields)"
            )
        if style == "typo_noisy":
            return _apply_safe_filler_typos(prompt, rng)
        if style == "executive_bullet":
            return (
                "Advisory Ops Queue Request:\n"
                f"- Task: {prompt}\n"
                "- Output constraint: verified figures and AuditReport schema only."
            )
        if style == "distractor_chatter":
            return (
                "FYI lunch meeting moved to Thursday Conference Room B (no action needed there). "
                f"Priority item for advisor desk: {prompt}"
            )
        if style == "voice_dictation":
            return (
                f"[Mobile voice note] Hey can you pull this right now: {prompt} "
                "Make sure nothing unverified gets put in the final packet."
            )
        if style == "crm_handoff_ticket":
            return (
                f"[Ticket Queue: Wealth Advisory] Action requested: {prompt} "
                "| Escalate policy or disclosure gaps directly."
            )
        if style == "ops_escalation_fwd":
            return (
                "Fwd: Ops Supervision Triage\n"
                f"Please run strict pre-review checks on this request: {prompt}"
            )
        # mobile_triage
        return f"[Mobile Dispatch] {prompt} Return final AuditReport once checked."

    def skin_brief(self, report: AuditReport, *, seed: int) -> AuditReport:
        """Preserve exact oracle report metrics and codes."""
        del seed
        return report


class OpenAICompatibleTextSkinner:
    """Pass 2 LLM skinner targeting any OpenAI-compatible inference endpoint."""

    def __init__(self, *, base_url: str, model: str, api_key_env: str = "OPENAI_API_KEY") -> None:
        self.base_url = base_url
        self.model = model
        self.api_key_env = api_key_env

    def skin_prompt(self, prompt: str, *, seed: int) -> str:
        """Paraphrase advisor prompt via OpenAI-compatible endpoint while preserving all IDs."""
        url = self.base_url.rstrip("/") + "/chat/completions"
        payload = json.dumps(
            {
                "model": self.model,
                "temperature": 0.4,
                "max_tokens": 300,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Rewrite the advisor request naturally as an email or Slack note. "
                            "Preserve every ID, date, single-quoted string, and instruction word."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                "seed": seed,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        api_key = os.getenv(self.api_key_env, "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(body["choices"][0]["message"]["content"]).strip()

    def skin_brief(self, report: AuditReport, *, seed: int) -> AuditReport:
        """Preserve strict grounded report without LLM number drift."""
        del seed
        return report
