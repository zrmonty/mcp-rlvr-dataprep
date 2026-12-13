"""Zero-Trust MCP Gateway middleware simulation aligned with mcp-gateway-spine.

Enforces:
1. Local OPA Rego RBAC, host exclusions, forbidden argument keys, and anti-bulk shapes.
2. Per-household OBO entitlement scoping.
3. Three-stage offline PII floor + Presidio name redaction (unless in-tenant unredacted).
4. Data-plane IPI sanitization, post-scan OPA decision, and nonce-bound framing.
5. Canonical GW_* error envelopes.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from datetime import date
from decimal import Decimal
from typing import Any, Literal

from pydantic import ValidationError

from mcp_rlvr.core.opa_policy import LocalOPAPolicy, PrincipalContext
from mcp_rlvr.core.schemas import ToolResult
from mcp_rlvr.domains.wealthtech.adapters.protocol import DataBackend, PIIContext
from mcp_rlvr.domains.wealthtech.tools import TOOL_CATALOG, get_tool_catalog
from mcp_rlvr.domains.wealthtech.tools.common import (
    UNTRUSTED_EXTERNAL_SYSTEMS,
    ConnectorRLSError,
    DeterministicPIIFloor,
    DownstreamCredential,
    HouseholdMismatchError,
    PolicyDeniedError,
    SourceSystem,
    reference_clock,
    sanitize_untrusted_payload,
    wrap_untrusted_envelope,
)

ALLOWED_TOOLS: frozenset[str] = frozenset(TOOL_CATALOG.keys())

_NON_PII_NAME_WORDS: frozenset[str] = frozenset(
    {
        "Household",
        "Family",
        "Trust",
        "Joint",
        "Revocable",
        "Account",
        "Primary",
        "Spouse",
        "Advisor",
    }
)

_FINANCIAL_NUMERIC_KEYS: frozenset[str] = frozenset(
    {
        "authoritative_aum_usd",
        "ytd_return_pct",
        "max_allocation_drift_pct",
        "net_cash_flows_usd",
        "performance_vs_benchmark_bps",
        "primary_age_years",
        "data_age_days",
        "days_ahead",
        "total_unrealized_loss_usd",
        "disallowed_loss_usd",
        "unrealized_loss_usd",
        "cost_basis",
        "market_value",
        "total_portfolio_usd",
        "max_single_stock_pct",
        "single_stock_cap_pct",
        "max_sector_pct",
        "sector_cap_pct",
        "cash_balance_usd",
        "cash_floor_usd",
        "billable_aum_usd",
        "contracted_annual_bps",
        "expected_quarterly_fee_usd",
        "billed_quarterly_fee_usd",
        "fee_variance_usd",
        "excluded_assets_billed_usd",
        "adv_part2a_age_days",
        "form_crs_age_days",
        "days_from_reference",
        "accounts_audited",
        "primary_pct",
        "contingent_pct",
    }
)
_WIRE_NUMERIC_KEYS: frozenset[str] = frozenset(
    {
        "authoritative_aum_usd",
        "ytd_return_pct",
        "max_allocation_drift_pct",
        "net_cash_flows_usd",
        "total_unrealized_loss_usd",
        "total_portfolio_usd",
        "max_single_stock_pct",
        "single_stock_cap_pct",
        "max_sector_pct",
        "sector_cap_pct",
        "cash_balance_usd",
        "cash_floor_usd",
        "billable_aum_usd",
        "contracted_annual_bps",
        "expected_quarterly_fee_usd",
        "billed_quarterly_fee_usd",
        "fee_variance_usd",
        "excluded_assets_billed_usd",
    }
)
_PLAIN_DECIMAL_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_NAME_REDACTION_EXEMPT_KEYS: frozenset[str] = frozenset(
    {"query_name", "household_name", "meeting_title"}
)
_NON_PII_SCALAR_RE = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?)?"
    r"|20\d{2}-Q[1-4]|CURRENT|STALE|MISSING|ESTATE_REVIEW"
    r"|\*{4}\d{4}|\*{3}-\*{3}-\d{4}"
    r"|salesforce|orion|msgraph|zocks|composite|positive|negative|neutral|email|phone"
    r"|MTD|QTD|YTD|1Y|Normal|High|Not Started"
    r"|America/(?:New_York|Chicago|Denver|Los_Angeles|Phoenix)|UTC)$",
    re.IGNORECASE,
)


def _format_decimal_json_number(val: Decimal | str) -> str:
    dec = val if isinstance(val, Decimal) else Decimal(val)
    if dec == 0:
        return "0.0"
    text = format(dec, "f")
    if "." in text:
        whole, frac = text.split(".", 1)
        frac = frac.rstrip("0") or "0"
        return f"{whole}.{frac}"
    return f"{text}.0"


def _serialize_gateway_node(value: Any, *, parent_key: str | None = None) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Decimal):
        return _format_decimal_json_number(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        if parent_key in _WIRE_NUMERIC_KEYS and _PLAIN_DECIMAL_RE.match(value):
            return _format_decimal_json_number(value)
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        items = ",".join(_serialize_gateway_node(item, parent_key=None) for item in value)
        return f"[{items}]"
    if isinstance(value, dict):
        pairs = ",".join(
            f"{json.dumps(str(k), ensure_ascii=False)}:"
            f"{_serialize_gateway_node(v, parent_key=str(k))}"
            for k, v in value.items()
        )
        return f"{{{pairs}}}"
    return json.dumps(value, ensure_ascii=False)


def dumps_gateway_json(value: Any) -> str:
    """Serialize payload with compact UTF-8 JSON and exact Decimal wire numbers."""
    return _serialize_gateway_node(value, parent_key=None)


def _extract_invalid_fields(exc: ValidationError) -> list[str]:
    fields: list[str] = []
    for err in exc.errors():
        loc = err.get("loc", ())
        name = ".".join(str(p) for p in loc if isinstance(p, str))[:64]
        if name and name not in fields:
            fields.append(name)
    return fields[:8]


class GatewayMiddleware:
    """Zero-trust MCP gateway simulating a 7-stage fail-closed enterprise gateway spine."""

    def __init__(
        self,
        *,
        authorized_household_id: str,
        pii_context: PIIContext,
        backend: DataBackend,
        reference_date: date,
        acting_user_oid: str = "OID-ADV-001",
        principal: PrincipalContext | None = None,
        opa_deny: bool = False,
        unavailable_sources: dict[str, str] | None = None,
        authorized_orion_household_id: str | None = None,
        hard_block_ipi_categories: frozenset[str] | None = None,
        hard_block_ipi_connectors: frozenset[str] | None = None,
        max_payload_bytes: int = 65_536,
        max_distinct_households: int = 10,
        domain_pack: Literal["core_8", "ria_extended"] = "core_8",
    ) -> None:
        self._authorized_household_id = authorized_household_id
        self._authorized_household_ids: set[str] = {authorized_household_id}
        if authorized_orion_household_id:
            self._authorized_household_ids.add(authorized_orion_household_id)
        self._backend = backend
        self._reference_date = reference_date
        self._acting_user_oid = acting_user_oid
        self._principal = principal or PrincipalContext(actor_oid=acting_user_oid)
        self._opa_deny = opa_deny
        self._unavailable_sources = dict(unavailable_sources or {})
        self._max_payload_bytes = max_payload_bytes
        self._max_distinct_households = max_distinct_households
        self._seen_households: set[str] = set()
        self._domain_pack = domain_pack
        self._tool_catalog = get_tool_catalog(domain_pack)
        self._allowed_tools = frozenset(self._tool_catalog.keys())
        self._opa = LocalOPAPolicy(
            hard_block_ipi_categories=hard_block_ipi_categories,
            hard_block_ipi_connectors=hard_block_ipi_connectors,
            domain_pack=domain_pack,
        )
        self._pii_floor = DeterministicPIIFloor()
        self._name_replacements: list[tuple[re.Pattern[str], str]] = []
        self._build_name_redactions(pii_context)

    def _build_name_redactions(self, pii: PIIContext) -> None:
        token_pairs: list[tuple[str, str]] = []
        seen_tokens: set[str] = set()
        for idx, full_name in enumerate(pii.member_names, start=1):
            placeholder = f"<PERSON_{idx}>"
            clean_full = full_name.strip()
            if clean_full and clean_full not in seen_tokens:
                token_pairs.append((clean_full, placeholder))
                seen_tokens.add(clean_full)
            for part in clean_full.split():
                if len(part) >= 3 and part not in _NON_PII_NAME_WORDS and part not in seen_tokens:
                    token_pairs.append((part, placeholder))
                    seen_tokens.add(part)

        token_pairs.sort(key=lambda item: (-len(item[0]), item[0]))
        self._name_replacements = [
            (
                re.compile(
                    rf"(?<![A-Za-z0-9]){re.escape(raw)}(?![A-Za-z0-9])(?!\s+(?:Household|Family)\b)"
                ),
                placeholder,
            )
            for raw, placeholder in token_pairs
        ]

    def _build_credentials(self, tool_meta: dict[str, Any]) -> Any:
        auth_ids = frozenset(self._authorized_household_ids)
        target_system = tool_meta["target_system"]
        if target_system == "composite":
            systems: tuple[SourceSystem, ...] = tool_meta["target_systems"]
            return {
                sys_name: DownstreamCredential(
                    acting_user_oid=self._acting_user_oid,
                    target_system=sys_name,
                    backend=self._backend,
                    opa_deny=self._opa_deny,
                    unavailable_sources=self._unavailable_sources,
                    authorized_household_ids=auth_ids,
                )
                for sys_name in systems
            }
        return DownstreamCredential(
            acting_user_oid=self._acting_user_oid,
            target_system=target_system,
            backend=self._backend,
            opa_deny=self._opa_deny,
            unavailable_sources=self._unavailable_sources,
            authorized_household_ids=auth_ids,
        )

    def _scrub_leaf_string(self, text: str, parent_key: str | None = None) -> tuple[str, int]:
        if _NON_PII_SCALAR_RE.match(text):
            return text, 0
        if parent_key in _FINANCIAL_NUMERIC_KEYS:
            return text, 0

        cleaned, floor_hits = self._pii_floor.scrub(text)
        if parent_key and any(
            kw in parent_key.lower().replace("_", " ") for kw in self._pii_floor.contextual_keywords
        ):
            prefix = f"{parent_key}: "
            ctx_cleaned, ctx_hits = self._pii_floor.scrub(prefix + cleaned)
            if ctx_hits > 0 and ctx_cleaned.startswith(prefix):
                cleaned = ctx_cleaned[len(prefix) :]
                floor_hits += ctx_hits

        if parent_key not in _NAME_REDACTION_EXEMPT_KEYS:
            name_hits = 0
            for pattern, placeholder in self._name_replacements:
                cleaned, n = pattern.subn(placeholder, cleaned)
                name_hits += n
            return cleaned, floor_hits + name_hits

        return cleaned, floor_hits

    def redact_value(self, value: Any, *, parent_key: str | None = None) -> tuple[Any, int]:
        """Recursively apply DeterministicPIIFloor and Presidio name scrubbing."""
        if isinstance(value, str):
            return self._scrub_leaf_string(value, parent_key=parent_key)
        if isinstance(value, list):
            total = 0
            out_list: list[Any] = []
            for item in value:
                scrubbed_item, hits = self.redact_value(item, parent_key=parent_key)
                out_list.append(scrubbed_item)
                total += hits
            return out_list, total
        if isinstance(value, dict):
            total = 0
            out_dict: dict[str, Any] = {}
            for k, v in value.items():
                scrubbed_v, hits = self.redact_value(
                    v, parent_key=k if isinstance(k, str) else None
                )
                out_dict[k] = scrubbed_v
                total += hits
            return out_dict, total
        return value, 0

    def _error_result(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        error_code: str,
        stage: str,
        message: str,
        retryable: bool = False,
        retry_after_seconds: int | None = None,
        invalid_fields: list[str] | None = None,
    ) -> ToolResult:
        req_seed = f"{self._authorized_household_id}:{tool_name}:{error_code}"
        request_id = hashlib.sha256(req_seed.encode("utf-8")).hexdigest()[:16]
        detail: dict[str, Any] = {
            "error_code": error_code,
            "stage": stage,
            "message": message,
            "retryable": retryable,
            "request_id": request_id,
        }
        if retry_after_seconds is not None:
            detail["retry_after_seconds"] = retry_after_seconds
        if invalid_fields:
            detail["invalid_fields"] = invalid_fields
        return ToolResult(
            tool_name=tool_name,
            arguments=arguments,
            output=detail,
            llm_text=dumps_gateway_json(detail),
            ok=False,
            error_code=error_code,
        )

    def _map_policy_error(
        self, tool_name: str, arguments: dict[str, Any], exc: Exception
    ) -> ToolResult:
        msg = str(exc)
        if "GW_IPI_HARD_BLOCK" in msg:
            return self._error_result(
                tool_name=tool_name,
                arguments=arguments,
                error_code="GW_IPI_HARD_BLOCK",
                stage="opa_post",
                message="Response blocked by security policy due to suspected prompt injection.",
            )
        if "GW_AUTH_BAD_SCOPE" in msg:
            scope_name = "mcp.tools.write" if "mcp.tools.write" in msg else "mcp.tools.read"
            return self._error_result(
                tool_name=tool_name,
                arguments=arguments,
                error_code="GW_AUTH_BAD_SCOPE",
                stage="jwt_verify",
                message=f"Access token is missing required delegated scope ({scope_name}).",
            )
        if "GW_OPA_DENY_BULK_SHAPE" in msg:
            return self._error_result(
                tool_name=tool_name,
                arguments=arguments,
                error_code="GW_OPA_DENY_BULK_SHAPE",
                stage="opa_pre",
                message="Salesforce tools require one exact household_id.",
            )
        return self._error_result(
            tool_name=tool_name,
            arguments=arguments,
            error_code="GW_OPA_POLICY_DENIED",
            stage="opa_pre",
            message="Access denied by gateway authorization policy.",
        )

    def invoke(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        """Authorize, execute, scrub PII, sanitize IPI, and frame response."""
        if tool_name not in self._allowed_tools:
            return self._error_result(
                tool_name=tool_name,
                arguments=arguments,
                error_code="GW_OPA_POLICY_DENIED",
                stage="opa_pre",
                message="Access denied by gateway authorization policy.",
            )

        tool_meta = self._tool_catalog[tool_name]
        target_system = str(tool_meta["target_system"])

        if self._opa_deny:
            return self._error_result(
                tool_name=tool_name,
                arguments=arguments,
                error_code="GW_OPA_POLICY_DENIED",
                stage="opa_pre",
                message="Access denied by gateway authorization policy.",
            )

        try:
            decision = self._opa.evaluate_pre_call(
                self._principal,
                action="tools/call",
                tool_name=tool_name,
                arguments=arguments,
                target_system=target_system,
            )
        except PolicyDeniedError as exc:
            return self._map_policy_error(tool_name, arguments, exc)

        if (
            target_system in {"salesforce", "composite"}
            and tool_name != "resolve_household_by_name"
        ):
            hh_arg = str(arguments.get("household_id", "")).strip()
            if hh_arg:
                if (
                    hh_arg not in self._seen_households
                    and len(self._seen_households) >= self._max_distinct_households
                ):
                    return self._error_result(
                        tool_name=tool_name,
                        arguments=arguments,
                        error_code="GW_RATE_LIMIT_SF_HOUSEHOLDS",
                        stage="rate_limit",
                        message="Hourly distinct household lookup limit reached for Salesforce.",
                        retryable=True,
                        retry_after_seconds=300,
                    )
                self._seen_households.add(hh_arg)

        handler = tool_meta["handler"]
        creds = self._build_credentials(tool_meta)
        redact_pii = decision.pii_redaction_required

        try:
            with reference_clock(self._reference_date):
                raw_output = asyncio.run(handler(arguments, creds, redact_pii=redact_pii))
        except ConnectorRLSError:
            return self._error_result(
                tool_name=tool_name,
                arguments=arguments,
                error_code="GW_CONN_RLS_DENIED",
                stage="connector_call",
                message="Requested record is not authorized for the signed-in user.",
            )
        except PolicyDeniedError as exc:
            return self._map_policy_error(tool_name, arguments, exc)
        except HouseholdMismatchError:
            return self._error_result(
                tool_name=tool_name,
                arguments=arguments,
                error_code="GW_CONN_HOUSEHOLD_MISMATCH",
                stage="connector_call",
                message="household_id does not match expected_household_name; write aborted.",
            )
        except ValidationError as exc:
            return self._error_result(
                tool_name=tool_name,
                arguments=arguments,
                error_code="GW_INPUT_INVALID",
                stage="input_validate",
                message="Tool arguments failed strict schema validation.",
                invalid_fields=_extract_invalid_fields(exc),
            )
        except KeyError:
            return self._error_result(
                tool_name=tool_name,
                arguments=arguments,
                error_code="GW_RECORD_NOT_FOUND",
                stage="connector_call",
                message="Requested record was not found or is outside your access scope.",
            )
        except (TypeError, ValueError):
            return self._error_result(
                tool_name=tool_name,
                arguments=arguments,
                error_code="GW_INPUT_INVALID",
                stage="input_validate",
                message="Tool arguments failed strict schema validation.",
            )
        except RuntimeError:
            return self._error_result(
                tool_name=tool_name,
                arguments=arguments,
                error_code="GW_CONN_UNAVAILABLE",
                stage="connector_call",
                message="Downstream connector is temporarily unavailable or not yet configured.",
                retryable=True,
                retry_after_seconds=30,
            )

        # Stage 5: PII scrubbing & redaction tracking
        if redact_pii:
            scrubbed, redaction_count = self.redact_value(raw_output)
        else:
            scrubbed, redaction_count = raw_output, 0
        if isinstance(scrubbed, dict):
            scrubbed["redactions_applied"] = redaction_count > 0

        # Stage 6: Untrusted external IPI sanitization, post-scan OPA, & nonce-bound framing
        ipi_detections = 0
        if target_system in UNTRUSTED_EXTERNAL_SYSTEMS:
            ipi_res = sanitize_untrusted_payload(scrubbed)
            ipi_detections = ipi_res.ipi_detections
            if ipi_detections > 0:
                try:
                    self._opa.evaluate_ipi_action(
                        tool_name=tool_name,
                        target_system=target_system,
                        ipi_detections=ipi_detections,
                        ipi_rule_counts=ipi_res.rule_counts,
                    )
                except PolicyDeniedError as exc:
                    return self._map_policy_error(tool_name, arguments, exc)
            scrubbed = ipi_res.payload

        serialized = dumps_gateway_json(scrubbed)
        if len(serialized.encode("utf-8")) > self._max_payload_bytes:
            return self._error_result(
                tool_name=tool_name,
                arguments=arguments,
                error_code="GW_CONN_PAYLOAD_TOO_LARGE",
                stage="connector_call",
                message="Downstream response exceeded gateway safety size limit.",
            )
        if target_system in UNTRUSTED_EXTERNAL_SYSTEMS:
            llm_text = wrap_untrusted_envelope(
                serialized,
                target_system=target_system,
                nonce_seed=f"{self._authorized_household_id}:{self._reference_date.isoformat()}",
            )
        else:
            llm_text = serialized

        return ToolResult(
            tool_name=tool_name,
            arguments=arguments,
            output=scrubbed,
            llm_text=llm_text,
            ok=True,
            error_code=None,
            ipi_detections=ipi_detections,
            redaction_count=redaction_count,
        )
