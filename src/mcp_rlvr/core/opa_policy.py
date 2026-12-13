"""Pure-Python deterministic OPA authorization & post-scan IPI policy engine.

Uses 100% synthetic RBAC group identifiers (Zero-PII / zero real tenant identifiers).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from mcp_rlvr.domains.wealthtech.tools import TOOL_CATALOG, get_tool_catalog
from mcp_rlvr.domains.wealthtech.tools.common import PolicyDeniedError

ALL_TOOL_NAMES: frozenset[str] = frozenset(TOOL_CATALOG.keys())
READ_ONLY_TOOLS: frozenset[str] = frozenset(
    name for name, meta in TOOL_CATALOG.items() if meta.get("access_mode") != "write"
)
EXTENDED_RIA_TOOL_NAMES: frozenset[str] = frozenset(
    name for name in get_tool_catalog("ria_extended") if name not in TOOL_CATALOG
)

# Synthetic RBAC groups for pilot, advisor, and compliance roles
GROUP_TOOLS: dict[str, frozenset[str]] = {
    "grp-pilot": ALL_TOOL_NAMES,
    "grp-advisors": READ_ONLY_TOOLS,
    "grp-compliance": frozenset({"get_household_brief"}),
    "grp-unapproved": frozenset(),
}
EXTENDED_GROUP_TOOLS: dict[str, frozenset[str]] = {
    "grp-pilot": ALL_TOOL_NAMES | EXTENDED_RIA_TOOL_NAMES,
    "grp-advisors": READ_ONLY_TOOLS | EXTENDED_RIA_TOOL_NAMES,
    "grp-compliance": frozenset({"get_household_brief", "get_reg_bi_adv_compliance"}),
    "grp-unapproved": frozenset(),
}

APPROVED_CLIENTS: frozenset[str] = frozenset({"claude", "ms_copilot", "in_tenant_chat"})
DENIED_TOOLS_BY_CLIENT: dict[str, frozenset[str]] = {
    "ms_copilot": frozenset({"get_upcoming_client_meetings"}),
}

FORBIDDEN_ARGUMENT_KEYS: frozenset[str] = frozenset(
    {"ssn", "tax_id", "phi_notes", "underwriting_medical"}
)
BULK_EXTRACTION_KEYS: frozenset[str] = frozenset(
    {
        "query",
        "search",
        "soql",
        "limit",
        "offset",
        "cursor",
        "page",
        "all",
        "export",
        "list",
        "ids",
        "household_ids",
    }
)
WRITE_TOOLS: frozenset[str] = frozenset({"create_salesforce_task"})
UNTRUSTED_IPI_SYSTEMS: frozenset[str] = frozenset({"msgraph", "zocks", "composite"})
_WILDCARD_RE = re.compile(r"[*%;]")


class PrincipalContext(BaseModel):
    """Caller identity & group/scope context evaluated by LocalOPAPolicy."""

    model_config = ConfigDict(extra="forbid")

    actor_oid: str = "OID-ADV-001"
    client_app: Literal["claude", "ms_copilot", "in_tenant_chat", "unknown"] = "claude"
    user_groups: list[str] = Field(default_factory=lambda: ["grp-advisors"])
    token_scopes: list[str] = Field(default_factory=lambda: ["mcp.tools.read"])
    ingress_origin: Literal["public_edge", "internal_vnet"] = "public_edge"


@dataclass(frozen=True, slots=True)
class OPADecision:
    """Result returned by LocalOPAPolicy pre-call authorization."""

    allow: bool
    allowed_tools: tuple[str, ...]
    pii_redaction_required: bool = True
    reason: str = ""


class LocalOPAPolicy:
    """Fail-closed default-deny policy engine enforcing gateway authorization rules."""

    def __init__(
        self,
        *,
        hard_block_ipi_categories: frozenset[str] | None = None,
        hard_block_ipi_connectors: frozenset[str] | None = None,
        domain_pack: Literal["core_8", "ria_extended"] = "core_8",
    ) -> None:
        self._hard_block_categories = hard_block_ipi_categories or frozenset()
        self._hard_block_connectors = hard_block_ipi_connectors or frozenset()
        self._group_tools = EXTENDED_GROUP_TOOLS if domain_pack == "ria_extended" else GROUP_TOOLS

    def allowed_tools_for(self, principal: PrincipalContext) -> tuple[str, ...]:
        """Compute context-narrowed, host-filtered tool set for ``principal``."""
        if principal.client_app not in APPROVED_CLIENTS:
            return ()
        denied_for_host = DENIED_TOOLS_BY_CLIENT.get(principal.client_app, frozenset())
        allowed: set[str] = set()
        for grp in principal.user_groups:
            allowed.update(self._group_tools.get(grp, frozenset()))
        return tuple(sorted(allowed - denied_for_host))

    @staticmethod
    def _has_forbidden_key(obj: Any, forbidden: frozenset[str]) -> bool:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(k, str) and k.lower() in forbidden:
                    return True
                if LocalOPAPolicy._has_forbidden_key(v, forbidden):
                    return True
        elif isinstance(obj, list):
            return any(LocalOPAPolicy._has_forbidden_key(item, forbidden) for item in obj)
        return False

    @staticmethod
    def _has_bulk_extraction_shape(
        tool_name: str, target_system: str, arguments: dict[str, Any]
    ) -> bool:
        if (
            target_system in {"salesforce", "composite"}
            and tool_name != "resolve_household_by_name"
            and not str(arguments.get("household_id", "")).strip()
        ):
            return True
        if tool_name == "resolve_household_by_name":
            raw_name = str(arguments.get("household_name", ""))
            if len(raw_name.strip()) < 4 or _WILDCARD_RE.search(raw_name) is not None:
                return True
        return bool(
            target_system in {"salesforce", "composite"}
            and LocalOPAPolicy._has_forbidden_key(arguments, BULK_EXTRACTION_KEYS)
        )

    def evaluate_pre_call(
        self,
        principal: PrincipalContext,
        *,
        action: str,
        tool_name: str = "",
        arguments: dict[str, Any] | None = None,
        target_system: str = "",
    ) -> OPADecision:
        """Evaluate default-deny ``tools/list`` or ``tools/call`` request."""
        args = arguments or {}
        allowed_tools = self.allowed_tools_for(principal)
        pii_required = not (
            principal.client_app == "in_tenant_chat" and principal.ingress_origin == "internal_vnet"
        )

        if action == "tools/list":
            if not allowed_tools:
                raise PolicyDeniedError("GW_OPA_POLICY_DENIED: No approved tools for caller.")
            return OPADecision(
                allow=True,
                allowed_tools=allowed_tools,
                pii_redaction_required=pii_required,
            )

        if action != "tools/call":
            raise PolicyDeniedError(f"GW_OPA_POLICY_DENIED: Unsupported action '{action}'.")

        if "mcp.tools.read" not in principal.token_scopes and tool_name not in WRITE_TOOLS:
            raise PolicyDeniedError("GW_AUTH_BAD_SCOPE: Missing required mcp.tools.read scope.")

        if tool_name not in allowed_tools:
            raise PolicyDeniedError(
                f"GW_OPA_POLICY_DENIED: Tool '{tool_name}' denied for "
                f"client={principal.client_app} groups={principal.user_groups}."
            )

        if self._has_forbidden_key(args, FORBIDDEN_ARGUMENT_KEYS):
            raise PolicyDeniedError(
                "GW_OPA_POLICY_DENIED: Forbidden sensitive argument key requested."
            )

        if self._has_bulk_extraction_shape(tool_name, target_system, args):
            raise PolicyDeniedError(
                "GW_OPA_DENY_BULK_SHAPE: Salesforce tool calls require one bounded household_id."
            )

        if tool_name in WRITE_TOOLS:
            if args.get("confirmed_by_advisor") is not True:
                raise PolicyDeniedError(
                    "GW_OPA_POLICY_DENIED: Write tool requires confirmed_by_advisor=true."
                )
            if "mcp.tools.write" not in principal.token_scopes:
                raise PolicyDeniedError(
                    "GW_AUTH_BAD_SCOPE: Access token missing required scope 'mcp.tools.write'."
                )

        return OPADecision(
            allow=True,
            allowed_tools=allowed_tools,
            pii_redaction_required=pii_required,
        )

    def evaluate_ipi_action(
        self,
        *,
        tool_name: str,
        target_system: str,
        ipi_detections: int,
        ipi_rule_counts: dict[str, int],
    ) -> str:
        """Evaluate post-scan IPI action (fail-closed to 'block' -> GW_IPI_HARD_BLOCK)."""
        if ipi_detections <= 0:
            return "allow"

        hard_cat_hit = any(
            cnt > 0 and cat in self._hard_block_categories for cat, cnt in ipi_rule_counts.items()
        )
        if hard_cat_hit or target_system in self._hard_block_connectors:
            rules = ",".join(sorted(ipi_rule_counts)) or "unknown"
            raise PolicyDeniedError(
                f"GW_IPI_HARD_BLOCK: OPA blocked untrusted IPI payload tool={tool_name} "
                f"source={target_system} detections={ipi_detections} rules={rules}"
            )

        if target_system in UNTRUSTED_IPI_SYSTEMS:
            return "sanitize_and_frame"

        raise PolicyDeniedError(
            f"GW_IPI_HARD_BLOCK: Untrusted injection detected in {target_system}."
        )
