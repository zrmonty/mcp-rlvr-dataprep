"""Tests verifying full compatibility with ibm-granite/granite-4.2-8b."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from mcp_rlvr.core.env import MCPDataPrepEnv
from mcp_rlvr.core.prompts import build_system_prompt
from mcp_rlvr.core.training_utils import (
    ensure_assistant_generation_tags,
    normalize_thinking_reply,
    prepare_messages_for_tokenizer,
)
from mcp_rlvr.domains.wealthtech.oracle import oracle_action_turns, solve_world
from mcp_rlvr.domains.wealthtech.world import build_world
from scripts.train_grpo import build_trl_rollout_func

_GRANITE42_TEMPLATE_EXCERPT = (
    "{%- for message in loop_messages %}\n"
    '    {%- if message.role == "assistant" %}\n'
    "        {%- if message.tool_calls is defined and message.tool_calls | length > 0 %}\n"
    "            {{- '<|im_start|>assistant\\n' }}\n"
    "                {{- content | trim -}}\n"
    "                {%- for tool_call in message.tool_calls %}\n"
    "                    {{- '<tool_call>\\n<function=' ~ tool_call.name ~ '>\\n"
    "</function>\\n</tool_call>\\n' -}}\n"
    "                {%- endfor %}\n"
    "                {{- '<|im_end|>\\n' }}\n"
    "        {%- else %}\n"
    "            {%- if not truncate_history_thinking %}\n"
    "                {{- '<|im_start|>assistant\\n' ~ "
    "(content | default('', true) | string | trim) ~ '<|im_end|>\\n' }}\n"
    "            {%- else %}\n"
    "                {%- if c | length > 0 %}\n"
    "                    {{- '<|im_start|>assistant\\n' ~ c ~ '<|im_end|>\\n' }}\n"
    "                {%- else %}\n"
    "                    {{- '<|im_start|>assistant\\n<|im_end|>\\n' }}\n"
    "                {%- endif %}\n"
    "            {%- endif %}\n"
    "        {%- endif %}\n"
    '    {%- elif message.role == "user" %}\n'
    "        {{- '<|im_start|>user\\n' + message.content + '<|im_end|>\\n' }}\n"
    '    {%- elif message.role == "tool" %}\n'
    "        {{- '<|im_start|>user\\n<tool_response>\\n' + "
    "message.content + '\\n</tool_response>\\n<|im_end|>\\n' }}\n"
    "    {%- endif %}\n"
    "{%- endfor %}\n"
    "{%- if add_generation_prompt %}\n"
    "    {{- '<|im_start|>assistant\\n<think>\\n' }}\n"
    "{%- endif %}"
)


def test_granite42_native_xml_function_call_parser_and_env_reward() -> None:
    """Verify native Granite 4.2 <function=...><parameter=...> calls execute and score 1.0."""
    env = MCPDataPrepEnv(max_turns=6, domain_pack="core_8")
    try:
        # Unit-level coercion check (lists, bools, strict ints, leading-zero strings, dates)
        parsed_calls, parse_errors = env._parse_tool_calls(
            "<think>Calling tools.</think>\n"
            "<tool_call>\n"
            "<function=get_portfolio_summary>\n"
            "<parameter=household_id>\nHH-00005\n</parameter>\n"
            "<parameter=include>\n"
            '["summary", "performance", "allocation_drift", "cash_flows"]\n'
            "</parameter>\n"
            "<parameter=period>\nYTD\n</parameter>\n"
            "</function>\n"
            "</tool_call>\n"
            "<tool_call>\n"
            "<function=create_salesforce_task>\n"
            "<parameter=confirmed_by_advisor>\ntrue\n</parameter>\n"
            "<parameter=days_ahead>\n7\n</parameter>\n"
            "<parameter=phone_last4>\n0042\n</parameter>\n"
            "<parameter=due_date>\n2026-05-01\n</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        assert not parse_errors
        assert len(parsed_calls) == 2
        assert parsed_calls[0].tool_name == "get_portfolio_summary"
        assert parsed_calls[0].arguments == {
            "household_id": "HH-00005",
            "include": ["summary", "performance", "allocation_drift", "cash_flows"],
            "period": "YTD",
        }
        assert parsed_calls[1].arguments == {
            "confirmed_by_advisor": True,
            "days_ahead": 7,
            "phone_last4": "0042",
            "due_date": "2026-05-01",
        }

        # End-to-end episode on seed 5 using native Granite 4.2 tool-call tags -> 1.0 reward
        _, _ = env.reset(5)
        oracle = env.oracle
        hh_id = env.scenario.household_id
        turn1 = (
            "<think>Fetch composite packet using Granite 4.2 native tool format.</think>\n"
            "<tool_call>\n"
            "<function=prepare_client_review_packet>\n"
            f"<parameter=household_id>\n{hh_id}\n</parameter>\n"
            "<parameter=period>\nYTD\n</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        obs1, rew1, done1, _ = env.step(turn1)
        assert not done1 and rew1 == 0.0
        assert obs1["tool_results"][0]["ok"] is True

        final_turn = oracle_action_turns(oracle)[-1]
        _, rew2, done2, _ = env.step(final_turn)
        assert done2 is True
        assert rew2 == 1.0
    finally:
        env.close()

    granite_prompt = build_system_prompt(domain_pack="core_8", tool_call_format="granite")
    assert "<function=tool_name>" in granite_prompt


def test_normalize_thinking_reply_for_prefilled_granite42_prompt() -> None:
    """Verify prefilled <think> completions pass Stage 1 schema gate and score 1.0."""
    # Unchanged when already wrapped or without </think>
    assert normalize_thinking_reply("<think>\nok\n</think>\n<final_report>{}</final_report>") == (
        "<think>\nok\n</think>\n<final_report>{}</final_report>"
    )
    assert normalize_thinking_reply("plain text") == "plain text"

    # Restores leading <think> when Granite 4.2 add_generation_prompt prefilled it
    raw_prefilled = "Checked HH-00005.\n</think>\n<final_report>{}</final_report>"
    normalized = normalize_thinking_reply(raw_prefilled)
    assert normalized.startswith("<think>\nChecked HH-00005.")

    env = MCPDataPrepEnv(max_turns=6, domain_pack="core_8")
    try:
        _, _ = env.reset(5)
        turns = oracle_action_turns(env.oracle)
        for t in turns[:-1]:
            _, _, done, _ = env.step(t)
            assert not done
        stripped_final = turns[-1].removeprefix("<think>\n")
        assert not stripped_final.startswith("<think>")
        _, reward, done, _ = env.step(normalize_thinking_reply(stripped_final))
        assert done is True
        assert reward == 1.0
    finally:
        env.close()


def test_prepare_messages_prevents_double_tool_response_wrapping() -> None:
    """Verify outer <tool_response> is stripped only when tokenizer template adds it."""
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
        {"role": "tool", "content": '<tool_response>\n{"ok":true}\n</tool_response>'},
    ]
    granite_tok = SimpleNamespace(chat_template=_GRANITE42_TEMPLATE_EXCERPT)
    plain_tok = SimpleNamespace(chat_template="{{ messages }}")

    prepared_granite = prepare_messages_for_tokenizer(msgs, granite_tok)
    assert prepared_granite[2]["content"] == '{"ok":true}'
    assert msgs[2]["content"].startswith("<tool_response>")  # Original list not mutated

    prepared_plain = prepare_messages_for_tokenizer(msgs, plain_tok)
    assert prepared_plain is msgs


def test_ensure_assistant_generation_tags_patches_granite42_template() -> None:
    """Verify Granite 4.2 chat_template receives balanced {% generation %} tags cleanly."""
    tok = SimpleNamespace(chat_template=_GRANITE42_TEMPLATE_EXCERPT)
    assert ensure_assistant_generation_tags(tok) is True

    opens = re.findall(r"\{%-?\s*generation\b", tok.chat_template)
    closes = re.findall(r"\{%-?\s*endgeneration\b", tok.chat_template)
    assert len(opens) == 4
    assert len(closes) == 4
    assert len(tok.chat_template.splitlines()) == len(_GRANITE42_TEMPLATE_EXCERPT.splitlines())
    assert "'<|im_start|>assistant\\n'" in tok.chat_template
    assert "'<|im_start|>assistant\n'" not in tok.chat_template
    assert "'<|im_end|>\\n'" in tok.chat_template
    assert "'<|im_end|>\n'" not in tok.chat_template
    # Must NOT wrap add_generation_prompt or user/tool blocks
    assert "{% generation %}\n    {{- '<|im_start|>assistant\\n<think>" not in tok.chat_template
    assert "user\\n' + message.content + '<|im_end|>\\n' }}{% endgeneration %}" not in (
        tok.chat_template
    )

    # Idempotent on second call
    snapshot = tok.chat_template
    assert ensure_assistant_generation_tags(tok) is True
    assert tok.chat_template == snapshot

    # Unrecognized template returns False without mutation
    unknown_tok = SimpleNamespace(chat_template="plain {{ messages }}")
    assert ensure_assistant_generation_tags(unknown_tok) is False
    assert unknown_tok.chat_template == "plain {{ messages }}"


def test_grpo_rollout_exact_chatml_prefix_delta_and_prefilled_think() -> None:
    """Verify exact ChatML transition token alignment and prefilled-<think> handling in GRPO."""
    bundle = build_world(5, domain_pack="core_8")
    try:
        oracle = solve_world(bundle)
        scenario = bundle.scenario
        turns = oracle_action_turns(oracle)
    finally:
        bundle.close()

    assert len(turns) >= 2
    # Simulate Granite 4.2 prefilled <think>\n: model emits reasoning + </think> without <think>
    expected_replies = [
        *(f"Calling tool {idx}.\n</think>\n{t}" for idx, t in enumerate(turns[:-1])),
        turns[-1].removeprefix("<think>\n"),
    ]

    class _ChatMLByteTokenizer:
        pad_token_id = 0
        eos_token_id = 2
        chat_template = _GRANITE42_TEMPLATE_EXCERPT

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [10 + b for b in text.encode("utf-8")]

        def decode(self, tokens: Any, skip_special_tokens: bool = True) -> str:
            toks = [int(t) for t in tokens]
            if skip_special_tokens:
                toks = [t for t in toks if t not in {0, 2}]
            return bytes(t - 10 for t in toks).decode("utf-8")

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = True,
            add_generation_prompt: bool = True,
        ) -> list[int]:
            del tokenize
            parts: list[str] = []
            for m in messages:
                role = m["role"]
                content = m["content"]
                if role == "tool":
                    parts.append(
                        f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response>\n"
                    )
                    parts.append("<|im_end|>\n")
                else:
                    parts.append(f"<|im_start|>{role}\n{content}")
                    parts.append("<|im_end|>\n")
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n<think>\n")
            out: list[int] = []
            for seg in parts:
                if seg == "<|im_end|>\n":
                    out.append(2)
                    out.extend(self.encode("\n"))
                else:
                    out.extend(self.encode(seg))
            return out

    tok = _ChatMLByteTokenizer()
    call_idx = {"n": 0}

    class _ChatMLScoredModel:
        device = "cpu"

        def generate(
            self,
            *,
            input_ids: Any,
            attention_mask: Any = None,
            max_new_tokens: int = 128,
            do_sample: bool = True,
            temperature: float = 0.7,
            pad_token_id: int = 0,
            output_scores: bool = False,
            return_dict_in_generate: bool = False,
            use_cache: bool = True,
        ) -> Any:
            del attention_mask, max_new_tokens, do_sample, temperature, pad_token_id
            del output_scores, return_dict_in_generate, use_cache
            reply = expected_replies[call_idx["n"]]
            call_idx["n"] += 1
            gen_toks = [*tok.encode(reply), 2]
            rows = list(input_ids)
            sequences = [[*rows[0], *gen_toks]]
            vocab_size = 300
            scores = []
            for t in gen_toks:
                row_logits = [-4.0] * vocab_size
                row_logits[t] = 2.0
                scores.append([row_logits])
            return SimpleNamespace(sequences=sequences, scores=tuple(scores))

    rollout_fn = build_trl_rollout_func(
        tok,
        max_turns=6,
        rollout_batch_size=4,
        domain_pack="core_8",
        scenario_lookup={scenario.prompt: scenario},
    )
    out = rollout_fn(
        [[{"role": "user", "content": scenario.prompt}]],
        SimpleNamespace(model=_ChatMLScoredModel()),
    )

    assert out["rewards"] == [1.0]
    comp_ids = out["completion_ids"][0]
    comp_mask = out["completion_mask"][0]
    logprobs = out["logprobs"][0]
    assert len(comp_ids) == len(comp_mask) == len(logprobs)
    # Tool transition segment (mask==0) must match exact ChatML boundaries
    masked_zero_toks = [t for t, m in zip(comp_ids, comp_mask, strict=True) if m == 0]
    transition_text = tok.decode(masked_zero_toks, skip_special_tokens=True)
    assert "<|im_start|>user\n<tool_response>\n" in transition_text
    assert "<tool_response>\n<tool_response>" not in transition_text
    assert transition_text.endswith("<|im_start|>assistant\n<think>\n")
    assert all(lp < 0.0 for m, lp in zip(comp_mask, logprobs, strict=True) if m == 1)
    assert all(lp == 0.0 for m, lp in zip(comp_mask, logprobs, strict=True) if m == 0)


def test_train_grpo_disables_unsloth_fast_inference_for_hf_rollouts() -> None:
    """Ensure train_grpo.py uses fast_inference=False to avoid vLLM VRAM contention."""
    src = (Path(__file__).resolve().parents[1] / "scripts" / "train_grpo.py").read_text(
        encoding="utf-8"
    )
    assert "fast_inference=False" in src
    assert "fast_inference=True" not in src
