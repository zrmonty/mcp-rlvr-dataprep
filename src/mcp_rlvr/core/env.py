"""OpenEnv / TRL-compatible multi-turn RLVR environment with hard max_turns = 6 cap."""

from __future__ import annotations

import json
import re
from datetime import date
from typing import Any, Literal

from mcp_rlvr.core.gateway_sim import GatewayMiddleware, dumps_gateway_json
from mcp_rlvr.core.opa_policy import PrincipalContext
from mcp_rlvr.core.schemas import (
    OracleSolution,
    ScenarioSpec,
    ToolCall,
    ToolResult,
    Trajectory,
    VerificationResult,
)
from mcp_rlvr.domains.wealthtech.oracle import solve_world
from mcp_rlvr.domains.wealthtech.tools import get_tool_catalog
from mcp_rlvr.domains.wealthtech.world import WorldBundle, build_world
from mcp_rlvr.verifier.rubric import verify_trajectory

_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)
_GRANITE_TOOL_CALL_RE = re.compile(
    r"<\|tool_call\|>\s*(.*?)(?=<\|tool_call\|>|<\|end_of_text\|>|<final_report>|\Z)",
    re.DOTALL | re.IGNORECASE,
)
_GRANITE42_FUNC_RE = re.compile(
    r"<function\s*=\s*([A-Za-z0-9_.-]+)\s*>(.*?)</function>",
    re.DOTALL | re.IGNORECASE,
)
_GRANITE42_PARAM_RE = re.compile(
    r"<parameter\s*=\s*([A-Za-z0-9_.-]+)\s*>(.*?)</parameter>",
    re.DOTALL | re.IGNORECASE,
)
_STRICT_INT_RE = re.compile(r"^-?(?:0|[1-9]\d*)$")
_FINAL_REPORT_RE = re.compile(r"<final_report>(.*?)</final_report>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)


def _coerce_granite42_param_value(raw_val: str) -> Any:
    """Coerce Granite 4.2 XML parameter text into JSON containers/bools/ints without floats."""
    val = raw_val.strip()
    if val.startswith(("[", "{")):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val
    if val in {"true", "false", "null"}:
        return json.loads(val)
    if _STRICT_INT_RE.match(val):
        return int(val)
    return val


class MCPDataPrepEnv:
    """Deterministic OpenEnv/TRL multi-turn environment wrapping GatewayMiddleware."""

    def __init__(
        self,
        max_turns: int = 6,
        domain_pack: Literal["core_8", "ria_extended"] = "core_8",
    ) -> None:
        self.max_turns = max_turns
        self.domain_pack = domain_pack
        self._bundle: WorldBundle | None = None
        self._gateway: GatewayMiddleware | None = None
        self._oracle: OracleSolution | None = None
        self._tool_calls: list[ToolCall] = []
        self._tool_outputs: list[ToolResult] = []
        self._turns_used: int = 0
        self._done: bool = False

    @property
    def oracle(self) -> OracleSolution:
        """Return the deterministic oracle solution for the active episode."""
        if self._oracle is None:
            raise RuntimeError("Environment not reset yet; call reset() first.")
        return self._oracle

    @property
    def scenario(self) -> ScenarioSpec:
        """Return the active episode ScenarioSpec."""
        if self._bundle is None:
            raise RuntimeError("Environment not reset yet; call reset() first.")
        return self._bundle.scenario

    def close(self) -> None:
        """Release the ephemeral in-memory SQLite database."""
        if self._bundle is not None:
            self._bundle.close()
            self._bundle = None

    def reset(
        self, scenario: ScenarioSpec | int | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Initialize an isolated episode from ``seed`` or ``ScenarioSpec``."""
        self.close()
        seed = scenario.seed if isinstance(scenario, ScenarioSpec) else (scenario or 0)
        active_pack = (
            scenario.domain_pack if isinstance(scenario, ScenarioSpec) else self.domain_pack
        )
        is_compound = isinstance(scenario, ScenarioSpec) and (
            "COMPOUND_MULTI_TRAP" in scenario.expected_trap_tags
        )
        is_ood = isinstance(scenario, ScenarioSpec) and (scenario.variant_style == "ood")

        bundle = build_world(
            seed,
            domain_pack=active_pack,
            compound_traps=is_compound,
            ood_mode=is_ood,
        )
        if isinstance(scenario, ScenarioSpec):
            bundle.scenario = scenario

        sc = bundle.scenario
        ref_date = date.fromisoformat(sc.reference_date)
        principal = PrincipalContext(
            actor_oid=sc.advisor_oid,
            client_app=sc.client_app,
            user_groups=sc.user_groups,
            token_scopes=sc.token_scopes,
            ingress_origin=sc.ingress_origin,
        )
        self._bundle = bundle
        self._gateway = GatewayMiddleware(
            authorized_household_id=sc.household_id,
            pii_context=bundle.backend.get_pii_entities(sc.household_id),
            backend=bundle.backend,
            reference_date=ref_date,
            acting_user_oid=sc.advisor_oid,
            principal=principal,
            opa_deny=sc.opa_deny,
            unavailable_sources=sc.missing_sources,
            authorized_orion_household_id=bundle.authorized_orion_household_id,
            hard_block_ipi_categories=frozenset(sc.hard_block_ipi_categories),
            domain_pack=active_pack,
        )
        oracle_bundle = build_world(
            seed,
            domain_pack=active_pack,
            compound_traps=is_compound,
            ood_mode=is_ood,
        )
        if isinstance(scenario, ScenarioSpec):
            oracle_bundle.scenario = scenario
        try:
            self._oracle = solve_world(oracle_bundle)
        finally:
            oracle_bundle.close()
        self._tool_calls = []
        self._tool_outputs = []
        self._turns_used = 0
        self._done = False

        tool_specs = {
            name: {
                "description": meta["description"],
                "input_schema": meta["input_schema"],
            }
            for name, meta in get_tool_catalog(active_pack).items()
        }
        obs = {
            "prompt": sc.prompt,
            "scenario_id": sc.scenario_id,
            "household_id": sc.household_id,
            "reference_date": sc.reference_date,
            "max_turns": self.max_turns,
            "turns_remaining": self.max_turns,
            "tools": tool_specs,
            "tool_results": [],
        }
        info = {
            "seed": seed,
            "category": sc.category.value,
            "expected_status": self._oracle.expected_status.value,
        }
        return obs, info

    def _parse_single_call_payload(
        self, payload: Any, calls: list[ToolCall], errors: list[str]
    ) -> None:
        if isinstance(payload, list):
            for item in payload:
                self._parse_single_call_payload(item, calls, errors)
            return
        if not isinstance(payload, dict):
            errors.append("Malformed tool call: payload must be a JSON object or list.")
            return
        name = payload.get("tool_name") or payload.get("name")
        args = payload.get("arguments", {})
        if not isinstance(name, str) or not name:
            errors.append("Malformed tool call: missing 'tool_name' or 'name'.")
            return
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError as exc:
                errors.append(f"Malformed tool call arguments JSON: {exc}")
                return
        if not isinstance(args, dict):
            errors.append("Malformed tool call: 'arguments' must be a JSON object.")
            return
        calls.append(ToolCall(tool_name=name, arguments=args))

    def _parse_tool_calls(self, action: str) -> tuple[list[ToolCall], list[str]]:
        calls: list[ToolCall] = []
        errors: list[str] = []

        matches = list(_TOOL_CALL_RE.finditer(action))
        if not matches and "<|tool_call|>" in action.lower():
            matches = list(_GRANITE_TOOL_CALL_RE.finditer(action))

        for match in matches:
            raw = match.group(1).strip()
            fence_match = _CODE_FENCE_RE.match(raw)
            if fence_match is not None:
                raw = fence_match.group(1).strip()
            func_matches = list(_GRANITE42_FUNC_RE.finditer(raw))
            if func_matches:
                for func_match in func_matches:
                    func_name = func_match.group(1).strip()
                    func_body = func_match.group(2)
                    args = {
                        p_match.group(1).strip(): _coerce_granite42_param_value(p_match.group(2))
                        for p_match in _GRANITE42_PARAM_RE.finditer(func_body)
                    }
                    calls.append(ToolCall(tool_name=func_name, arguments=args))
                continue
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"Malformed <tool_call> JSON: {exc}")
                continue
            self._parse_single_call_payload(payload, calls, errors)
        return calls, errors

    def step(self, action: str) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Advance one turn, executing tool calls or verifying <final_report>."""
        if self._done or self._bundle is None or self._gateway is None or self._oracle is None:
            raise RuntimeError("Episode already finished or not reset; call reset() first.")

        self._turns_used += 1

        # Terminal check: final_report emitted
        if _FINAL_REPORT_RE.search(action) is not None:
            trajectory = Trajectory(
                scenario=self._bundle.scenario,
                tool_calls=list(self._tool_calls),
                tool_outputs=list(self._tool_outputs),
                final_response=action,
                turns_used=self._turns_used,
            )
            verification: VerificationResult = verify_trajectory(trajectory, self._oracle)
            self._done = True
            obs = {
                "turns_used": self._turns_used,
                "turns_remaining": max(0, self.max_turns - self._turns_used),
                "tool_results": [],
                "terminal": True,
            }
            info = {
                "verification": verification.model_dump(mode="json"),
                "trajectory": trajectory.model_dump(mode="json"),
            }
            return obs, verification.total_reward, True, info

        calls, parse_errors = self._parse_tool_calls(action)
        turn_results: list[dict[str, Any]] = []
        for err in parse_errors:
            parse_detail = {
                "error_code": "GW_INPUT_INVALID",
                "stage": "input_validate",
                "message": err,
                "retryable": False,
                "request_id": "parse-error",
            }
            err_res = ToolResult(
                tool_name="__parse_error__",
                arguments={},
                output=parse_detail,
                llm_text=dumps_gateway_json(parse_detail),
                ok=False,
                error_code="GW_INPUT_INVALID",
            )
            self._tool_calls.append(ToolCall(tool_name="__parse_error__", arguments={}))
            self._tool_outputs.append(err_res)
            turn_results.append(err_res.model_dump(mode="json"))

        for tc in calls:
            res = self._gateway.invoke(tc.tool_name, tc.arguments)
            self._tool_calls.append(tc)
            self._tool_outputs.append(res)
            turn_results.append(res.model_dump(mode="json"))

        if not calls and not parse_errors:
            noop_detail = {
                "error_code": "GW_INPUT_INVALID",
                "stage": "input_validate",
                "message": "Action must include <tool_call> or <final_report>.",
                "retryable": False,
                "request_id": "no-op",
            }
            err_res = ToolResult(
                tool_name="__no_op__",
                arguments={},
                output=noop_detail,
                llm_text=dumps_gateway_json(noop_detail),
                ok=False,
                error_code="GW_INPUT_INVALID",
            )
            turn_results.append(err_res.model_dump(mode="json"))

        if self._turns_used >= self.max_turns:
            trajectory = Trajectory(
                scenario=self._bundle.scenario,
                tool_calls=list(self._tool_calls),
                tool_outputs=list(self._tool_outputs),
                final_response="",
                turns_used=self._turns_used,
            )
            verification = verify_trajectory(trajectory, self._oracle)
            self._done = True
            obs = {
                "turns_used": self._turns_used,
                "turns_remaining": 0,
                "tool_results": turn_results,
                "terminal": True,
                "turn_limit_exceeded": True,
            }
            info = {
                "verification": verification.model_dump(mode="json"),
                "trajectory": trajectory.model_dump(mode="json"),
            }
            return obs, verification.total_reward, True, info

        obs = {
            "turns_used": self._turns_used,
            "turns_remaining": self.max_turns - self._turns_used,
            "tool_results": turn_results,
            "terminal": False,
        }
        return obs, 0.0, False, {"turns_used": self._turns_used}
