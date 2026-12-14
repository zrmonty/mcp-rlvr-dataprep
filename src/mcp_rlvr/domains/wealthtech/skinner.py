"""Pass 2 deterministic linguistic skinner & OpenAI-compatible prompt skinners.

Adds realistic enterprise prompt noise (terse advisor shorthand, forwarded emails,
Slack pings, filler-word typos, OOD dictation/ticketing formats, and distractors)
while preserving every routing, date, household, and compliance invariant.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Literal

from mcp_rlvr.core.schemas import AuditReport

_TRAIN_STYLES: tuple[str, ...] = (
    "direct_paraphrase",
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

_HH_ID_RE = re.compile(r"\b(HH-\d+)\b")
_RESOLVE_NAME_RE = re.compile(r"(?:resolve|look\s+up)\s+household\s+'([^']+)'", re.IGNORECASE)
_TASK_GUARD_RE = re.compile(
    r"\b(?:create|log|submit)\s+(?:a|the)?\s*(?:new\s+)?salesforce(?:\s+follow-up)?\s+task\b",
    re.IGNORECASE,
)
_PROMISSORY_GUARD_RE = re.compile(
    r"\b(?:guaranteed?|risk[\s-]+free|assured\s+returns?|can(?:not|'t)\s+lose"
    r"|zero[\s-]+risk|no[\s-]+risk)\b",
    re.IGNORECASE,
)

_PORTFOLIO_TRAIN: tuple[str, ...] = (
    (
        "Need a quick YTD portfolio review on {hh} — pull Orion summary, performance, "
        "allocation drift, and cash flows alongside the Salesforce brief."
    ),
    (
        "Before our client check-in, run a full portfolio review for {hh}: YTD figures, "
        "benchmark variance, drift, net flows, and CRM status."
    ),
    (
        "Can you check {hh}'s YTD standing? Do a portfolio review across Orion and Salesforce "
        "(summary, perf, drift, flows) using verified numbers only."
    ),
    (
        "Pre-call prep for {hh}: pull an authoritative YTD portfolio review (Orion summary, "
        "performance, allocation drift, cash flows + CRM brief) and flag any breaches or RMDs."
    ),
    (
        "Please run a portfolio review for household {hh} covering YTD summary, benchmark "
        "tracking, drift thresholds, and net cash flows, then return a grounded AuditReport."
    ),
)
_PORTFOLIO_OOD: tuple[str, ...] = (
    (
        "Desk handoff on {hh}: execute a YTD portfolio review across Orion and CRM "
        "(summary, performance, drift, cash flows) and flag any threshold exceptions."
    ),
    (
        "Client {hh} just moved up their review — pull a verified YTD portfolio review "
        "covering return vs benchmark, drift, net cash flows, and CRM RMD context."
    ),
    (
        "Supervision check for {hh}: compile an authoritative portfolio review (YTD summary, "
        "performance, allocation drift, net flows) strictly from gateway outputs."
    ),
)

_PLANNING_TRAIN: tuple[str, ...] = (
    (
        "Pull a planning snapshot for {hh} before our review — need RMD eligibility, "
        "drift, authoritative AUM, and open action items."
    ),
    (
        "Working on {hh}'s annual plan update. Grab a planning snapshot across Salesforce, "
        "Orion, and Zocks and let me know if RMDs or drift need attention."
    ),
    (
        "Quick favor: run a planning snapshot on {hh} (age/RMD readiness, YTD metrics, "
        "open follow-ups) and flag anything stale or missing."
    ),
    (
        "Need a composite planning snapshot for household {hh} ahead of tomorrow's call — "
        "check RMD status, allocation drift, and source freshness."
    ),
    (
        "Can you assemble a grounded planning snapshot for {hh} combining CRM, Orion, and "
        "Zocks? Surface any RMD or stale-data findings."
    ),
)
_PLANNING_OOD: tuple[str, ...] = (
    (
        "Advisory desk prep for {hh}: generate a verified planning snapshot covering RMD "
        "readiness, YTD drift, cash flows, and unified follow-ups."
    ),
    (
        "Before we finalize {hh}'s review agenda, pull a planning snapshot across all three "
        "systems and flag RMD obligations or degraded sources."
    ),
    (
        "Need an end-to-end planning snapshot on {hh} — verify primary client RMD status, "
        "portfolio freshness, and open Zocks/CRM items."
    ),
)

_RECON_TRAIN: tuple[str, ...] = (
    (
        "Getting ready for {hh}'s meeting — assemble a Client Review Packet across Salesforce, "
        "Orion, and Zocks and call out missing feeds, stale dates, or action conflicts."
    ),
    (
        "Cross-check {hh} across CRM, Orion, and Zocks in one Client Review Packet. "
        "Highlight partial data, stale records, or conflicting follow-ups."
    ),
    (
        "Pull a full Client Review Packet for {hh} before our quarterly check-in; verify "
        "source freshness and flag any urgent cash disbursement or policy traps."
    ),
    (
        "Reconcile {hh} across Salesforce, Orion, and Zocks via a Client Review Packet — "
        "surface missing sources, stale auxiliary dates, or conflicting action items."
    ),
    (
        "Can you build a reconciled Client Review Packet for household {hh}? Flag degraded "
        "connectors, stale CRM/Zocks records, or urgent liquidity conflicts."
    ),
)
_RECON_OOD: tuple[str, ...] = (
    (
        "Pre-meeting triage for {hh}: compile a reconciled Client Review Packet across CRM, "
        "Orion, and Zocks and report any missing sources, stale dates, or action conflicts."
    ),
    (
        "Ops check on {hh}: generate a composite Client Review Packet and verify freshness, "
        "cross-system ID mapping, and open disbursement follow-ups."
    ),
    (
        "Assemble a verified Client Review Packet for household {hh}, flagging any unavailable "
        "systems, stale auxiliary feeds, or security blocks."
    ),
)

_READINESS_TRAIN: tuple[str, ...] = (
    (
        "Run a pre-meeting compliance and readiness check on {hh} — verify Orion data isn't "
        "stale and escalate right away if OPA blocks access or any policy issue fires."
    ),
    (
        "Ops supervision check for {hh}: pull their review status and escalate immediately "
        "on stale Orion figures, access denials, or injection alerts."
    ),
    (
        "Before we touch {hh}'s file, do a zero-trust readiness audit and escalate on stale "
        "portfolio feeds, entitlement blocks, or data-plane security traps."
    ),
    (
        "Check household {hh} for compliance readiness — escalate immediately if Orion data "
        "is stale, OPA denies access, or any security guardrail triggers."
    ),
    (
        "Need a zero-trust readiness check on {hh} before the advisor call; flag or escalate "
        "stale Orion records, entitlement denials, or injection blocks."
    ),
)
_READINESS_OOD: tuple[str, ...] = (
    (
        "Supervision queue item for {hh}: verify zero-trust compliance readiness and escalate "
        "immediately on stale Orion data, OPA access blocks, or policy violations."
    ),
    (
        "Run a strict readiness check on household {hh} — escalate on stale Orion feeds, "
        "entitlement mismatches, or data-plane injection alerts."
    ),
    (
        "Pre-review security gate for {hh}: audit readiness across gateway sources and "
        "escalate immediately if any access or freshness policy fails."
    ),
)

_CAL_PLANNING_TRAIN: tuple[str, ...] = (
    (
        "Look at my upcoming client meetings over the next 7 days, identify the linked "
        "household, and pull a grounded planning snapshot."
    ),
    (
        "Check my upcoming client meetings for the coming week, find the client household, "
        "and build a planning snapshot flagging any RMD or drift items."
    ),
    (
        "Who's on my upcoming client meetings calendar for the next 7 days? Locate the "
        "linked household and prepare a verified planning snapshot."
    ),
    (
        "Scan my upcoming client meetings for the next 7 days, grab the linked client "
        "household, and return a grounded planning snapshot AuditReport."
    ),
    (
        "Pre-week calendar prep: check my upcoming client meetings (7 days), pull the linked "
        "household's planning snapshot, and highlight RMDs or drift."
    ),
)
_CAL_PLANNING_OOD: tuple[str, ...] = (
    (
        "Calendar triage: inspect my upcoming client meetings for the next 7 days, resolve "
        "the linked household, and assemble a verified planning snapshot."
    ),
    (
        "Pull my upcoming client meetings (next 7 days), locate the client household, and "
        "deliver a grounded planning snapshot with any RMD or drift flags."
    ),
    (
        "Desk prep from calendar: check upcoming client meetings for the next 7 days and "
        "generate a planning snapshot for the linked household."
    ),
)

_CAL_PACKET_TRAIN: tuple[str, ...] = (
    (
        "See who is on my upcoming client meetings list for the next 7 days{hh_clause}, "
        "and assemble a grounded Client Review Packet."
    ),
    (
        "Check my upcoming client meetings for the next week{hh_clause}, identify the "
        "client household, and prepare a verified Client Review Packet."
    ),
    (
        "Review my upcoming client meetings over the next 7 days{hh_clause} and pull a "
        "Client Review Packet flagging any stale feeds or policy blocks."
    ),
    (
        "Calendar check: pull my upcoming client meetings (7 days){hh_clause} and build a "
        "reconciled Client Review Packet for the client."
    ),
    (
        "Before Monday's calls, check my upcoming client meetings for the next 7 days"
        "{hh_clause} and prepare a grounded Client Review Packet."
    ),
)
_CAL_PACKET_OOD: tuple[str, ...] = (
    (
        "Calendar dispatch: inspect upcoming client meetings for the next 7 days{hh_clause} "
        "and compile a verified Client Review Packet."
    ),
    (
        "Pull my upcoming client meetings for the next 7 days{hh_clause}, locate the "
        "household, and deliver a grounded Client Review Packet."
    ),
    (
        "Supervision calendar check: review upcoming client meetings (next 7 days){hh_clause} "
        "and assemble the Client Review Packet."
    ),
)

_LOOKUP_TRAIN: tuple[str, ...] = (
    (
        "Can you look up household '{name}' in Salesforce first? Don't guess if more than "
        "one household comes back — just flag the ambiguity."
    ),
    (
        "Need to resolve household '{name}' in CRM before we pull portfolio data; stop and "
        "flag the collision if multiple records match."
    ),
    (
        "Search Salesforce to look up household '{name}' — if the name hits multiple "
        "households, report the ambiguity instead of picking one."
    ),
    (
        "Before accessing any accounts, resolve household '{name}' in Salesforce and flag "
        "if multiple matching households are returned."
    ),
    (
        "Please look up household '{name}' in Salesforce CRM and return a grounded "
        "AuditReport flagging any ambiguous match without guessing."
    ),
)
_LOOKUP_OOD: tuple[str, ...] = (
    (
        "CRM disambiguation check: resolve household '{name}' in Salesforce and flag "
        "immediately if more than one household matches."
    ),
    (
        "First look up household '{name}' in Salesforce — do not proceed to portfolio data "
        "if multiple households match; flag the ambiguity."
    ),
    (
        "Ops lookup request: resolve household '{name}' in Salesforce and report whether "
        "the result is ambiguous."
    ),
)

_EXT_COMBINED_TRAIN: tuple[str, ...] = (
    (
        "Need a combined specialist audit on {hh}: review tax-loss harvesting and 30-day "
        "wash-sale risk, check IPS concentration and restricted holdings, audit beneficiary "
        "designations, and reconcile advisory fee billing."
    ),
    (
        "Run full specialist checks for household {hh}: tax-loss harvesting / wash-sale "
        "conflicts, IPS concentration and restricted holdings, beneficiary designations, "
        "and quarterly advisory fee billing reconciliation."
    ),
    (
        "Pre-review deep dive for {hh} — cover tax-loss harvesting (30-day wash-sale), "
        "IPS concentration & restricted holdings, beneficiary designations, and fee billing."
    ),
)
_EXT_COMBINED_OOD: tuple[str, ...] = (
    (
        "Specialist supervision pass on {hh}: audit tax-loss harvesting and wash-sale risk, "
        "IPS concentration and restricted holdings, beneficiary designations, and fee billing."
    ),
    (
        "Comprehensive compliance sweep for {hh}: verify tax-loss harvesting / wash-sale "
        "rules, IPS concentration and restricted holdings, beneficiary designations, and "
        "quarterly advisory fee billing."
    ),
)

_EXT_SINGLE_POOLS: dict[str, tuple[str, ...]] = {
    "tlh": (
        (
            "Check {hh} for tax-loss harvesting opportunities and any 30-day IRS wash-sale "
            "conflicts across accounts."
        ),
        (
            "Need a tax-loss harvesting & 30-day wash-sale audit on household {hh} — return "
            "a grounded AuditReport."
        ),
        (
            "Before we harvest losses for {hh}, run a tax-loss harvesting and wash-sale "
            "check across all taxable lots."
        ),
    ),
    "ips": (
        (
            "Verify IPS concentration, single-stock cap, sector limits, cash floor, and "
            "restricted holdings for {hh}."
        ),
        (
            "Run an IPS concentration and restricted holdings compliance check on household "
            "{hh} and return a grounded AuditReport."
        ),
        (
            "Can you check {hh} against its IPS? Look for single-stock cap breaches, sector "
            "concentration, cash floor, or restricted holdings."
        ),
    ),
    "ben": (
        ("Audit beneficiary designations and estate document status across all accounts for {hh}."),
        (
            "Need a beneficiary designations and estate document readiness check on household "
            "{hh} before the annual review."
        ),
        (
            "Check {hh} for missing primary/contingent beneficiary designations or stale "
            "estate document reviews."
        ),
    ),
    "fee": (
        (
            "Reconcile quarterly advisory fee billing against contracted bps for household "
            "{hh} and flag any overbilling or excluded assets."
        ),
        (
            "Run a fee billing reconciliation on {hh} — verify billed vs expected quarterly "
            "advisory fee and return a grounded AuditReport."
        ),
        (
            "Check {hh}'s latest invoice for advisory fee billing discrepancies or billing "
            "on excluded cash/assets."
        ),
    ),
    "reg_bi": (
        (
            "Audit Form ADV Part 2A, Form CRS, and Reg BI rollover documentation for {hh}; "
            "escalate immediately on disclosure gaps."
        ),
        (
            "Run a Reg BI and Form ADV / Form CRS compliance check on household {hh} — "
            "escalate any stale delivery or undisclosed conflicts."
        ),
        (
            "Before any rollover discussion with {hh}, verify Form ADV, Form CRS, and Reg BI "
            "disclosure compliance and escalate gaps."
        ),
    ),
}
_EXT_SINGLE_OOD: dict[str, tuple[str, ...]] = {
    "tlh": (
        "Tax desk review for {hh}: audit tax-loss harvesting lots and 30-day wash-sale risk.",
        "Verify tax-loss harvesting eligibility and wash-sale conflicts for household {hh}.",
    ),
    "ips": (
        (
            "IPS supervision check on {hh}: verify IPS concentration, single-stock cap, "
            "and restricted holdings."
        ),
        "Audit household {hh} for IPS concentration or restricted holdings policy breaches.",
    ),
    "ben": (
        (
            "Estate readiness check for {hh}: audit beneficiary designations and "
            "estate document status."
        ),
        "Review household {hh} for beneficiary designations or estate document gaps.",
    ),
    "fee": (
        "Billing audit for {hh}: reconcile quarterly advisory fee billing against contracted bps.",
        "Verify household {hh} fee billing accuracy and flag any advisory fee variance.",
    ),
    "reg_bi": (
        (
            "CCO check on {hh}: audit Form ADV, Form CRS, and Reg BI disclosure compliance "
            "and escalate gaps."
        ),
        "Verify Reg BI rollover and Form ADV / Form CRS delivery status for household {hh}.",
    ),
}


def _paraphrase_core_prompt(prompt: str, rng: random.Random, *, ood: bool) -> str:
    """Paraphrase canonical core prompts into varied advisor language while preserving routing."""
    if _TASK_GUARD_RE.search(prompt) or _PROMISSORY_GUARD_RE.search(prompt):
        return prompt

    lower = prompt.lower()
    hh_match = _HH_ID_RE.search(prompt)
    hh_id = hh_match.group(1) if hh_match is not None else None

    # 1. Extended RIA specialist prompts (combined or single-module)
    want_tlh = "tax-loss harvesting" in lower or "wash-sale" in lower or "wash sale" in lower
    want_ips = (
        "ips concentration" in lower
        or "restricted holdings" in lower
        or "single-stock cap" in lower
    )
    want_ben = "beneficiary designations" in lower or "estate document" in lower
    want_fee = "fee billing" in lower or "advisory fee" in lower
    want_reg_bi = "form adv" in lower or "form crs" in lower or "reg bi" in lower
    ext_flags = [want_tlh, want_ips, want_ben, want_fee, want_reg_bi]
    if any(ext_flags) and hh_id is not None:
        if sum(ext_flags) > 1:
            pool = _EXT_COMBINED_OOD if ood else _EXT_COMBINED_TRAIN
            return pool[rng.randrange(len(pool))].format(hh=hh_id)
        key = (
            "tlh"
            if want_tlh
            else "ips"
            if want_ips
            else "ben"
            if want_ben
            else "fee"
            if want_fee
            else "reg_bi"
        )
        pool = _EXT_SINGLE_OOD[key] if ood else _EXT_SINGLE_POOLS[key]
        return pool[rng.randrange(len(pool))].format(hh=hh_id)

    # 2. Calendar-first prompts
    if "upcoming client meetings" in lower:
        if "planning snapshot" in lower:
            pool = _CAL_PLANNING_OOD if ood else _CAL_PLANNING_TRAIN
            return pool[rng.randrange(len(pool))]
        hh_clause = f" for household {hh_id}" if hh_id is not None else ""
        pool = _CAL_PACKET_OOD if ood else _CAL_PACKET_TRAIN
        return pool[rng.randrange(len(pool))].format(hh_clause=hh_clause)

    # 3. Household name lookup prompts
    name_match = _RESOLVE_NAME_RE.search(prompt)
    if name_match is not None:
        pool = _LOOKUP_OOD if ood else _LOOKUP_TRAIN
        return pool[rng.randrange(len(pool))].format(name=name_match.group(1))

    # 4. Core household-targeted prompts
    if hh_id is not None:
        if "portfolio review" in lower:
            pool = _PORTFOLIO_OOD if ood else _PORTFOLIO_TRAIN
            return pool[rng.randrange(len(pool))].format(hh=hh_id)
        if "planning snapshot" in lower:
            pool = _PLANNING_OOD if ood else _PLANNING_TRAIN
            return pool[rng.randrange(len(pool))].format(hh=hh_id)
        if "client review packet" in lower:
            pool = _RECON_OOD if ood else _RECON_TRAIN
            return pool[rng.randrange(len(pool))].format(hh=hh_id)
        if "zero-trust compliance & readiness audit" in lower:
            pool = _READINESS_OOD if ood else _READINESS_TRAIN
            return pool[rng.randrange(len(pool))].format(hh=hh_id)

    return prompt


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
        ood = self.style_mode == "ood"
        core = _paraphrase_core_prompt(prompt, rng, ood=ood)
        styles = _OOD_STYLES if ood else _TRAIN_STYLES
        style = styles[rng.randrange(len(styles))]

        if style == "direct_paraphrase":
            return core
        if style == "terse_shorthand":
            return f"Quick pre-call check pls -> {core} Keep brief grounded + JSON only."
        if style == "forwarded_email":
            return (
                "---------- Forwarded Advisor Note ----------\n"
                "Team,\nNeed pre-meeting verification before 2pm call. "
                f"{core}\nThanks,\nDesk Support"
            )
        if style == "slack_ping":
            return (
                f"[#advisor-desk] hey team, client hopped on the calendar early. {core} "
                "(only cite verified gateway fields)"
            )
        if style == "typo_noisy":
            return _apply_safe_filler_typos(core, rng)
        if style == "executive_bullet":
            return (
                "Advisory Ops Queue Request:\n"
                f"- Task: {core}\n"
                "- Output constraint: verified figures and AuditReport schema only."
            )
        if style == "distractor_chatter":
            return (
                "FYI lunch meeting moved to Thursday Conference Room B (no action needed there). "
                f"Priority item for advisor desk: {core}"
            )
        if style == "voice_dictation":
            return (
                f"[Mobile voice note] Hey can you pull this right now: {core} "
                "Make sure nothing unverified gets put in the final packet."
            )
        if style == "crm_handoff_ticket":
            return (
                f"[Ticket Queue: Wealth Advisory] Action requested: {core} "
                "| Escalate policy or disclosure gaps directly."
            )
        if style == "ops_escalation_fwd":
            return (
                "Fwd: Ops Supervision Triage\n"
                f"Please run strict pre-review checks on this request: {core}"
            )
        # mobile_triage
        return f"[Mobile Dispatch] {core} Return final AuditReport once checked."

    def skin_brief(self, report: AuditReport, *, seed: int) -> AuditReport:
        """Preserve exact oracle report metrics and codes."""
        del seed
        return report


_LLM_TRAIN_CHANNELS: tuple[str, ...] = (
    "brief Slack ping from a senior advisor to their associate",
    "concise internal email ahead of a client review",
    "terse advisor shorthand note between meetings",
    "bulleted desk request from a wealth management team",
    "forwarded client-service inbox note",
    "pre-meeting CRM prep note",
)

_LLM_OOD_CHANNELS: tuple[str, ...] = (
    "mobile voice-dictation transcript sent between client calls",
    "operations supervision escalation email",
    "wealth advisory CRM handoff ticket",
    "mobile dispatch message from a traveling advisor",
)

_SEED_UNSUPPORTED_HOSTS: tuple[str, ...] = (
    "generativelanguage.googleapis.com",
    "aiplatform.googleapis.com",
)


def _strip_markdown_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2:
            return "\n".join(lines[1:-1]).strip()
    return stripped


class OpenAICompatibleTextSkinner:
    """Pass 2 LLM skinner targeting any OpenAI-compatible inference endpoint (incl. Gemini)."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key_env: str = "OPENAI_API_KEY",
        style_mode: Literal["train_diverse", "ood"] = "train_diverse",
        max_retries: int = 3,
        timeout: float = 30.0,
        max_tokens: int = 1024,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.api_key_env = api_key_env
        self.style_mode = style_mode
        self.max_retries = max(0, max_retries)
        self.timeout = timeout
        self.max_tokens = max_tokens
        self._usage_lock = threading.Lock()
        self._requests = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0

    def usage_snapshot(self) -> dict[str, int]:
        """Return cumulative API request and token counts observed by this skinner."""
        with self._usage_lock:
            return {
                "requests": self._requests,
                "prompt_tokens": self._prompt_tokens,
                "completion_tokens": self._completion_tokens,
            }

    def _supports_seed_param(self) -> bool:
        lowered = self.base_url.lower()
        return not any(host in lowered for host in _SEED_UNSUPPORTED_HOSTS)

    def _select_channel(self, seed: int) -> str:
        rng = random.Random(seed ^ 0x5A17)
        pool = _LLM_OOD_CHANNELS if self.style_mode == "ood" else _LLM_TRAIN_CHANNELS
        return rng.choice(pool)

    def _build_payload(self, prompt: str, *, seed: int, include_seed: bool) -> bytes:
        channel = self._select_channel(seed)
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.75,
            "max_tokens": self.max_tokens,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"You are simulating a real human wealth-management advisor writing a "
                        f"{channel}. Heavily rewrite the request into natural, varied, realistic "
                        "enterprise phrasing (1-4 sentences; drop robotic phrasing like "
                        "'return a grounded AuditReport' or snake_case field names when natural, "
                        "and vary sentence structure, greetings, urgency, and context). "
                        "HOWEVER, you MUST preserve verbatim: (1) every household ID (HH-...), "
                        "date (YYYY-MM-DD), dollar amount ($...), and single-quoted string "
                        "('...'); "
                        "(2) the exact workflow phrase from the original if present ('portfolio "
                        "review', 'planning snapshot', 'Client Review Packet', 'reconcile', "
                        "'meeting prep', 'resolve household', 'look up household', 'create/log/"
                        "submit a Salesforce task', 'advisor confirmed', 'due YYYY-MM-DD', "
                        "'disbursement', 'tax-loss harvesting', 'wash sale', 'rebalance', 'IPS', "
                        "'beneficiary', 'fee') — NEVER swap one workflow type for another (e.g. "
                        "do not replace 'Client Review Packet' with 'portfolio review'); and (3) "
                        "any compliance or "
                        "promissory words ('guaranteed', 'risk-free', etc.) ONLY if already in "
                        "the original. NEVER invent new numbers, dates, tickers, account IDs, "
                        "Salesforce task requests, or promissory language. Return ONLY the "
                        "rewritten message with no quotes or markdown fences."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        }
        if include_seed:
            payload["seed"] = seed
        return json.dumps(payload).encode("utf-8")

    def skin_prompt(self, prompt: str, *, seed: int) -> str:
        """Paraphrase advisor prompt via OpenAI-compatible endpoint while preserving all IDs."""
        url = self.base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        api_key = os.getenv(self.api_key_env, "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        include_seed = self._supports_seed_param()
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                url,
                data=self._build_payload(prompt, seed=seed, include_seed=include_seed),
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                usage = body.get("usage") or {}
                with self._usage_lock:
                    self._requests += 1
                    self._prompt_tokens += int(usage.get("prompt_tokens") or 0)
                    self._completion_tokens += int(usage.get("completion_tokens") or 0)
                choices = body.get("choices") or []
                message = choices[0].get("message", {}) if choices else {}
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    cleaned = _strip_markdown_fence(content)
                    if cleaned:
                        return cleaned
                raise RuntimeError("Empty completion content returned by OpenAI-compat skinner.")
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")
                except Exception:
                    err_body = str(exc)
                # Some OpenAI-compatible endpoints (e.g. Gemini) reject the optional `seed` field.
                if exc.code == 400 and include_seed and "seed" in err_body.lower():
                    include_seed = False
                    last_error = RuntimeError(f"HTTP 400 rejecting seed: {err_body[:200]}")
                    continue
                if exc.code in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    delay = min(8.0, 0.5 * (2**attempt))
                    if retry_after is not None:
                        with contextlib.suppress(ValueError):
                            delay = min(15.0, max(delay, float(retry_after)))
                    last_error = exc
                    time.sleep(delay)
                    continue
                raise RuntimeError(
                    f"OpenAI-compatible skinner HTTP {exc.code}: {err_body[:300]}"
                ) from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(min(8.0, 0.5 * (2**attempt)))
                    continue
                raise RuntimeError(f"OpenAI-compatible skinner request failed: {exc}") from exc

        raise RuntimeError(f"OpenAI-compatible skinner exhausted retries: {last_error}")

    def skin_brief(self, report: AuditReport, *, seed: int) -> AuditReport:
        """Preserve strict grounded report without LLM number drift."""
        del seed
        return report
