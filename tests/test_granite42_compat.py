"""Tests verifying full compatibility with ibm-granite/granite-4.2-8b."""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from mcp_rlvr.core.env import MCPDataPrepEnv
from mcp_rlvr.core.prompts import build_system_prompt
from mcp_rlvr.core.training_utils import (
    apply_chat_template_compat,
    build_filtered_hf_config,
    configure_tokenizer_for_training,
    ensure_assistant_generation_tags,
    from_pretrained_dtype_kwargs,
    inference_mode_for_generation,
    is_peft_adapter_dir,
    normalize_thinking_reply,
    prepare_messages_for_tokenizer,
    prepare_model_for_gradient_checkpointing,
    read_adapter_base_model,
    reconstruct_openai_compat_reply,
    resolve_latest_checkpoint_dir,
    resolve_model_device,
    resolve_runtime_optimizer,
    resolve_sft_learning_rate,
    sync_model_pad_token_id,
)
from mcp_rlvr.domains.wealthtech.oracle import oracle_action_turns, solve_world
from mcp_rlvr.domains.wealthtech.skinner import AdvisorLinguisticSkinner
from mcp_rlvr.domains.wealthtech.world import build_world
from scripts.eval_model import _parse_args as parse_eval_args
from scripts.generate_dataset import generate_dataset
from scripts.train_grpo import GRPOTrainingConfig, build_trl_rollout_func, load_scenario_pool
from scripts.train_grpo import _parse_args as parse_grpo_args
from scripts.train_sft import SFTWarmupConfig
from scripts.train_sft import _parse_args as parse_sft_args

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
    expected_replies = [t.removeprefix("<think>\n") for t in turns]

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


def test_configure_tokenizer_protects_eos_loss_and_clamps_sentinel() -> None:
    """Verify Granite 4.2 <|im_end|> EOS is separated from <|fim_pad|> and 1e30 is clamped."""

    class _GraniteTok:
        eos_token = "<|im_end|>"
        eos_token_id = 100257
        pad_token = "<|im_end|>"
        pad_token_id = 100257
        padding_side = "left"
        model_max_length = 1e30

        def get_vocab(self) -> dict[str, int]:
            return {"<|im_end|>": 100257, "<|fim_pad|>": 100261}

    tok = _GraniteTok()
    meta = configure_tokenizer_for_training(tok, padding_side="right", max_seq_length=8192)
    assert tok.eos_token == "<|im_end|>"
    assert tok.eos_token_id == 100257
    assert tok.pad_token == "<|fim_pad|>"
    assert tok.pad_token_id == 100261
    assert tok.padding_side == "right"
    assert tok.model_max_length == 131_072
    assert meta["pad_token_id"] != meta["eos_token_id"]

    # Unrelated tokenizer without <|fim_pad|> keeps its existing pad_token
    class _OtherTok:
        eos_token = "</s>"
        eos_token_id = 2
        pad_token = "</s>"
        pad_token_id = 2
        padding_side = "right"
        model_max_length = 4096

        def get_vocab(self) -> dict[str, int]:
            return {"</s>": 2}

    other = _OtherTok()
    configure_tokenizer_for_training(other, padding_side="left", max_seq_length=8192)
    assert other.pad_token == "</s>"
    assert other.padding_side == "left"
    assert other.model_max_length == 4096


def test_reconstruct_openai_compat_reply_for_vllm_sglang_granite42() -> None:
    """Verify vLLM/SGLang reasoning_content + tool_calls reassembly passes MCPDataPrepEnv."""
    tool_reply = reconstruct_openai_compat_reply(
        {
            "reasoning_content": "Need household brief first.",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "get_household_brief",
                        "arguments": '{"household_id": "HH-00005"}',
                    }
                }
            ],
        }
    )
    assert tool_reply.startswith("<think>\nNeed household brief first.\n</think>\n")
    assert '"tool_name": "get_household_brief"' in tool_reply

    env = MCPDataPrepEnv(max_turns=6, domain_pack="core_8")
    try:
        calls, errs = env._parse_tool_calls(tool_reply)
        assert not errs and len(calls) == 1
        assert calls[0].tool_name == "get_household_brief"
        assert calls[0].arguments == {"household_id": "HH-00005"}

        _, _ = env.reset(5)
        turns = oracle_action_turns(env.oracle)
        for t in turns[:-1]:
            _, _, done, _ = env.step(t)
            assert not done
        final_report_only = turns[-1].split("</think>", 1)[1].strip()
        reassembled = reconstruct_openai_compat_reply(
            {
                "reasoning_content": "Verified HH-00005 portfolio and CRM.",
                "content": final_report_only,
            }
        )
        _, reward, done, _ = env.step(reassembled)
        assert done is True
        assert reward == 1.0
    finally:
        env.close()


def test_granite42_official_decoding_defaults_and_cli_flags() -> None:
    """Verify official Granite 4.2 decoding defaults, --no-unsloth, and --reasoning-effort."""
    grpo_cfg = GRPOTrainingConfig()
    assert grpo_cfg.rollout_temperature == 1.0
    assert grpo_cfg.rollout_top_p == 0.95
    assert grpo_cfg.rollout_max_new_tokens == 2048
    assert grpo_cfg.reasoning_effort == "full"
    assert grpo_cfg.use_unsloth is True

    sft_cfg = SFTWarmupConfig()
    assert sft_cfg.use_unsloth is True

    sft_ns = parse_sft_args(["--no-unsloth"])
    assert sft_ns.no_unsloth is True

    grpo_ns = parse_grpo_args(
        [
            "--no-unsloth",
            "--reasoning-effort",
            "low",
            "--rollout-temperature",
            "1.0",
            "--rollout-top-p",
            "0.95",
            "--rollout-max-new-tokens",
            "2048",
        ]
    )
    assert grpo_ns.no_unsloth is True
    assert grpo_ns.reasoning_effort == "low"
    assert grpo_ns.rollout_top_p == 0.95

    eval_ns = parse_eval_args(
        ["--reasoning-effort", "low", "--temperature", "1.0", "--top-p", "0.95"]
    )
    assert eval_ns.reasoning_effort == "low"
    assert eval_ns.temperature == 1.0
    assert eval_ns.top_p == 0.95
    assert eval_ns.max_new_tokens == 2048


def test_pyproject_requires_transformers_457_for_granite42() -> None:
    """Verify optional [train] dependency pins transformers>=4.57.1 for Granite 4.2."""
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert "transformers>=4.57.1" in pyproject


def test_peft_adapter_dir_detection_and_base_model_resolution(tmp_path: Path) -> None:
    """Verify local PEFT adapter dirs are distinguished from full/merged model dirs and Hub IDs."""
    adapter_dir = tmp_path / "sft-adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "ibm-granite/granite-4.2-8b"}),
        encoding="utf-8",
    )
    assert is_peft_adapter_dir(adapter_dir) is True
    assert read_adapter_base_model(adapter_dir) == "ibm-granite/granite-4.2-8b"

    # Merged directory containing config.json is NOT treated as an adapter-only dir
    merged_dir = tmp_path / "merged-model"
    merged_dir.mkdir()
    (merged_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    (merged_dir / "config.json").write_text("{}", encoding="utf-8")
    assert is_peft_adapter_dir(merged_dir) is False

    # HF repo IDs are not local adapter dirs
    assert is_peft_adapter_dir("ibm-granite/granite-4.2-8b") is False

    # Missing base_model_name_or_path raises clear ValueError
    broken_dir = tmp_path / "broken-adapter"
    broken_dir.mkdir()
    (broken_dir / "adapter_config.json").write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(ValueError, match="base_model_name_or_path"):
        read_adapter_base_model(broken_dir)


def test_prepare_model_for_gradient_checkpointing_pad_sync_and_device_utils() -> None:
    """Verify non-reentrant GC, input grads for PEFT, pad sync, device lookup, and dtype kwargs."""

    class _FakeModel:
        def __init__(self) -> None:
            self.config = SimpleNamespace(use_cache=True, pad_token_id=100257)
            self.generation_config = SimpleNamespace(pad_token_id=100257)
            self.gc_kwargs: dict[str, Any] | None = None
            self.input_grads_enabled = False

        def gradient_checkpointing_enable(
            self, gradient_checkpointing_kwargs: dict[str, Any] | None = None
        ) -> None:
            self.gc_kwargs = gradient_checkpointing_kwargs

        def enable_input_require_grads(self) -> None:
            self.input_grads_enabled = True

        def parameters(self) -> Any:
            yield SimpleNamespace(device="cuda:0")

    peft_base = _FakeModel()
    prepare_model_for_gradient_checkpointing(peft_base, is_peft_base=True)
    assert peft_base.config.use_cache is False
    assert peft_base.gc_kwargs == {"use_reentrant": False}
    assert peft_base.input_grads_enabled is True

    full_model = _FakeModel()
    prepare_model_for_gradient_checkpointing(full_model, is_peft_base=False)
    assert full_model.config.use_cache is False
    assert full_model.gc_kwargs == {"use_reentrant": False}
    assert full_model.input_grads_enabled is False

    sync_model_pad_token_id(peft_base, SimpleNamespace(pad_token_id=100261))
    assert peft_base.config.pad_token_id == 100261
    assert peft_base.generation_config.pad_token_id == 100261

    assert resolve_model_device(peft_base) == "cuda:0"
    assert resolve_model_device(SimpleNamespace(device="cuda:1")) == "cuda:1"
    assert resolve_model_device(SimpleNamespace()) == "cpu"

    def _v5_loader(name: str, *, dtype: Any = None) -> None:
        del name, dtype

    def _v4_loader(name: str, *, torch_dtype: Any = None) -> None:
        del name, torch_dtype

    assert from_pretrained_dtype_kwargs(_v5_loader, "bf16") == {"dtype": "bf16"}
    assert from_pretrained_dtype_kwargs(_v4_loader, "bf16") == {"torch_dtype": "bf16"}


def test_transformers_v5_batch_encoding_and_filtered_hf_config() -> None:
    """Verify transformers>=5.x BatchEncoding unwrap and v4/v5 + TRL 1.20 config filtering."""

    class _V5Tokenizer:
        chat_template = "{{ messages }}"
        seen_return_dict: bool | None = None

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = True,
            add_generation_prompt: bool = True,
            return_dict: bool = True,
            **kwargs: Any,
        ) -> Any:
            del messages, tokenize, add_generation_prompt, kwargs
            self.seen_return_dict = return_dict
            return [101, 102, 103] if not return_dict else {"input_ids": [101, 102, 103]}

    v5_tok = _V5Tokenizer()
    assert apply_chat_template_compat(v5_tok, [{"role": "user", "content": "hi"}]) == [
        101,
        102,
        103,
    ]
    assert v5_tok.seen_return_dict is False

    # Even if a custom tokenizer ignores return_dict and returns a Mapping, unwrap input_ids
    class _AlwaysMappingTokenizer:
        chat_template = "{{ messages }}"

        def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
            del messages, kwargs
            return {"input_ids": [7, 8, 9], "attention_mask": [1, 1, 1]}

    assert apply_chat_template_compat(
        _AlwaysMappingTokenizer(), [{"role": "user", "content": "hi"}]
    ) == [7, 8, 9]

    @dataclasses.dataclass
    class _V5Trl120Config:
        output_dir: str
        warmup_steps: float = 0.0
        max_completion_length: int = 512

    @dataclasses.dataclass
    class _V4LegacyConfig:
        output_dir: str
        warmup_ratio: float = 0.0
        save_safetensors: bool = True
        max_prompt_length: int = 1024

    v5_cfg = build_filtered_hf_config(
        _V5Trl120Config,
        {
            "output_dir": "out",
            "save_safetensors": True,
            "max_prompt_length": 2048,
            "max_completion_length": 4096,
        },
        warmup_ratio=0.05,
    )
    assert v5_cfg.warmup_steps == 0.05
    assert v5_cfg.max_completion_length == 4096

    v4_cfg = build_filtered_hf_config(
        _V4LegacyConfig,
        {
            "output_dir": "out",
            "save_safetensors": True,
            "max_prompt_length": 2048,
        },
        warmup_ratio=0.05,
    )
    assert v4_cfg.warmup_ratio == 0.05
    assert v4_cfg.save_safetensors is True
    assert v4_cfg.max_prompt_length == 2048


def test_grpo_rollout_env_mask_length_caps_empty_guard_unwrap_and_chatml_string() -> None:
    """Verify env_mask, unwrap_model, ChatML string prompt, empty guard, and length cap."""
    bundle = build_world(5, domain_pack="core_8")
    try:
        scenario = bundle.scenario
    finally:
        bundle.close()

    class _MiniTok:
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
            return bytes(t - 10 for t in toks).decode("utf-8", errors="ignore")

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = True,
            add_generation_prompt: bool = True,
            return_dict: bool = True,
        ) -> Any:
            del tokenize, add_generation_prompt
            ids = self.encode(messages[-1]["content"])
            return {"input_ids": ids} if return_dict else ids

    tok = _MiniTok()

    # Case 1: Empty generation + pre-templated ChatML string + Accelerate unwrap_model
    class _EmptyGenModel:
        device = "cpu"

        def generate(
            self,
            *,
            input_ids: Any,
            attention_mask: Any = None,
            max_new_tokens: int = 16,
            do_sample: bool = True,
            temperature: float = 1.0,
            pad_token_id: int = 0,
            output_scores: bool = False,
            return_dict_in_generate: bool = False,
            use_cache: bool = True,
        ) -> Any:
            del attention_mask, max_new_tokens, do_sample, temperature, pad_token_id
            del output_scores, return_dict_in_generate, use_cache
            rows = list(input_ids)
            return SimpleNamespace(sequences=rows, scores=())

    inner_empty = _EmptyGenModel()
    unwrapped_calls: list[Any] = []
    wrapped_trainer = SimpleNamespace(
        model=SimpleNamespace(module=inner_empty),
        accelerator=SimpleNamespace(
            unwrap_model=lambda m: unwrapped_calls.append(m) or m.module,
        ),
    )
    chatml_prompt = (
        f"<|im_start|>system\nRules.<|im_end|>\n"
        f"<|im_start|>user\n{scenario.prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n"
    )
    rollout_empty = build_trl_rollout_func(
        tok,
        max_turns=1,
        max_completion_length=32,
        rollout_batch_size=2,
        domain_pack="core_8",
        scenario_lookup={scenario.prompt: scenario},
    )
    out_empty = rollout_empty([chatml_prompt], wrapped_trainer)
    assert len(unwrapped_calls) == 1
    assert out_empty["env_mask"] == out_empty["completion_mask"]
    assert out_empty["completion_ids"] == [[2]]
    assert out_empty["env_mask"] == [[0]]
    assert out_empty["logprobs"] == [[0.0]]

    # Case 2: Over-length completion is synchronously capped at max_completion_length
    class _LongGenModel:
        device = "cpu"
        calls = 0

        def generate(
            self,
            *,
            input_ids: Any,
            attention_mask: Any = None,
            max_new_tokens: int = 64,
            do_sample: bool = True,
            temperature: float = 1.0,
            pad_token_id: int = 0,
            output_scores: bool = False,
            return_dict_in_generate: bool = False,
            use_cache: bool = True,
        ) -> Any:
            del attention_mask, max_new_tokens, do_sample, temperature, pad_token_id
            del output_scores, return_dict_in_generate, use_cache
            self.calls += 1
            gen_toks = [*tok.encode("A" * 50), 2]
            rows = list(input_ids)
            scores = []
            for t in gen_toks:
                row_logits = [-4.0] * 300
                row_logits[t] = 2.0
                scores.append([row_logits])
            return SimpleNamespace(sequences=[[*rows[0], *gen_toks]], scores=tuple(scores))

    long_model = _LongGenModel()
    rollout_capped = build_trl_rollout_func(
        tok,
        max_turns=6,
        max_completion_length=20,
        rollout_batch_size=2,
        domain_pack="core_8",
        scenario_lookup={scenario.prompt: scenario},
    )
    out_capped = rollout_capped([chatml_prompt], SimpleNamespace(model=long_model))
    assert long_model.calls == 1
    assert len(out_capped["completion_ids"][0]) == 20
    assert len(out_capped["env_mask"][0]) == 20
    assert len(out_capped["completion_mask"][0]) == 20
    assert len(out_capped["logprobs"][0]) == 20
    assert out_capped["env_mask"] == out_capped["completion_mask"]


def test_grpo_config_vram_defaults_cli_flags_and_divisibility_validator() -> None:
    """Verify H100 VRAM-safe GRPO batch defaults, CLI flags, and num_generations divisibility."""
    cfg = GRPOTrainingConfig()
    assert cfg.per_device_train_batch_size == 2
    assert cfg.gradient_accumulation_steps == 8
    assert cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps == 16

    with pytest.raises(ValidationError, match="must be divisible by num_generations"):
        GRPOTrainingConfig(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            num_generations=16,
        )

    sft_ns = parse_sft_args(
        ["--per-device-train-batch-size", "2", "--gradient-accumulation-steps", "8"]
    )
    assert sft_ns.per_device_train_batch_size == 2
    assert sft_ns.gradient_accumulation_steps == 8

    grpo_ns = parse_grpo_args(
        ["--per-device-train-batch-size", "1", "--gradient-accumulation-steps", "16"]
    )
    assert grpo_ns.per_device_train_batch_size == 1
    assert grpo_ns.gradient_accumulation_steps == 16


def test_inference_mode_for_generation_toggles_activation_and_gradient_checkpointing() -> None:
    """Verify inference_mode_for_generation disables/restores v5.23+ AC, legacy GC, and cache."""

    class _V5ActivationCkptPeft:
        def __init__(self) -> None:
            self.training = True
            self.config = SimpleNamespace(use_cache=False)
            self.base_model = SimpleNamespace(
                model=SimpleNamespace(config=SimpleNamespace(use_cache=False))
            )
            self.is_activation_checkpointing = True
            self.events: list[str] = []

        def eval(self) -> None:
            self.training = False
            self.events.append("eval")

        def train(self, mode: bool = True) -> None:
            self.training = mode
            self.events.append(f"train:{mode}")

        def activation_checkpointing_disable(self) -> None:
            self.is_activation_checkpointing = False
            self.events.append("ac_disable")

        def activation_checkpointing_enable(
            self, activation_checkpointing_kwargs: dict[str, Any] | None = None
        ) -> None:
            self.is_activation_checkpointing = True
            self.events.append(f"ac_enable:{activation_checkpointing_kwargs}")

    v5_model = _V5ActivationCkptPeft()
    with pytest.raises(RuntimeError, match="boom"), inference_mode_for_generation(v5_model):
        assert v5_model.training is False
        assert v5_model.config.use_cache is True
        assert v5_model.base_model.model.config.use_cache is True
        assert v5_model.is_activation_checkpointing is False
        raise RuntimeError("boom")

    assert v5_model.training is True
    assert v5_model.config.use_cache is False
    assert v5_model.base_model.model.config.use_cache is False
    assert v5_model.is_activation_checkpointing is True
    assert "ac_disable" in v5_model.events
    assert "ac_enable:{'use_reentrant': False}" in v5_model.events

    # Legacy gradient_checkpointing model + Unsloth skip guard
    class _LegacyGcModel:
        def __init__(self, *, unsloth: bool = False) -> None:
            self.training = True
            self.config = SimpleNamespace(use_cache=False)
            self.is_gradient_checkpointing = True
            self._unsloth_patched = unsloth
            self.disabled = 0
            self.enabled = 0

        def eval(self) -> None:
            self.training = False

        def train(self, mode: bool = True) -> None:
            self.training = mode

        def gradient_checkpointing_disable(self) -> None:
            self.is_gradient_checkpointing = False
            self.disabled += 1

        def gradient_checkpointing_enable(
            self, gradient_checkpointing_kwargs: dict[str, Any] | None = None
        ) -> None:
            del gradient_checkpointing_kwargs
            self.is_gradient_checkpointing = True
            self.enabled += 1

    legacy = _LegacyGcModel(unsloth=False)
    with inference_mode_for_generation(legacy):
        assert legacy.is_gradient_checkpointing is False
    assert legacy.is_gradient_checkpointing is True
    assert legacy.disabled == 1 and legacy.enabled == 1

    unsloth_m = _LegacyGcModel(unsloth=True)
    with inference_mode_for_generation(unsloth_m):
        assert unsloth_m.is_gradient_checkpointing is True
    assert unsloth_m.disabled == 0 and unsloth_m.enabled == 0


def test_resolve_runtime_optimizer_bnb_fallback_and_explicit_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full-FT falls back to adafactor when bitsandbytes is missing, or errors if forced."""
    import importlib.util

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    # Dry-run stays deterministic
    assert (
        resolve_runtime_optimizer(None, training_mode="full", check_available=False)
        == "adamw_bnb_8bit"
    )
    # Auto-selected full-FT falls back cleanly to adafactor
    assert (
        resolve_runtime_optimizer(None, training_mode="full", check_available=True) == "adafactor"
    )
    # Explicit --optim adamw_bnb_8bit fails fast with actionable ImportError
    with pytest.raises(ImportError, match="bitsandbytes"):
        resolve_runtime_optimizer("adamw_bnb_8bit", training_mode="full", check_available=True)
    # LoRA default is unaffected
    assert (
        resolve_runtime_optimizer(None, training_mode="lora", check_available=True) == "adamw_torch"
    )


def test_resolve_latest_checkpoint_skips_corrupt_partial_dir(tmp_path: Path) -> None:
    """Verify 'latest' prefers complete checkpoints with trainer_state.json over partial dirs."""
    (tmp_path / "checkpoint-50").mkdir()
    (tmp_path / "checkpoint-50" / "trainer_state.json").write_text("{}", encoding="utf-8")
    (tmp_path / "checkpoint-150").mkdir()
    (tmp_path / "checkpoint-150" / "trainer_state.json").write_text("{}", encoding="utf-8")
    # Simulate a half-written checkpoint from a 24h Colab hard-kill (missing trainer_state.json)
    (tmp_path / "checkpoint-187").mkdir()

    assert resolve_latest_checkpoint_dir(tmp_path, "latest") == str(tmp_path / "checkpoint-150")


def test_grpo_scenario_pool_round_robin_preserves_group_consistency(tmp_path: Path) -> None:
    """Verify duplicate prompts share one world within a GRPO group and cycle across groups."""
    b1 = build_world(5, domain_pack="core_8")
    b2 = build_world(6, domain_pack="core_8")
    try:
        shared_prompt = "Review my upcoming client meetings for the next 7 days."
        sc1 = b1.scenario.model_copy(update={"prompt": shared_prompt})
        sc2 = b2.scenario.model_copy(update={"prompt": shared_prompt})
        b1.scenario = sc1
        b2.scenario = sc2
        o1 = solve_world(b1)
        o2 = solve_world(b2)
        turns1 = oracle_action_turns(o1)
        turns2 = oracle_action_turns(o2)
    finally:
        b1.close()
        b2.close()

    jsonl_path = tmp_path / "dup_prompts.jsonl"
    jsonl_path.write_text(
        "\n".join(
            json.dumps({"seed": sc.seed, "scenario": sc.model_dump(mode="json")})
            for sc in (sc1, sc2)
        )
        + "\n",
        encoding="utf-8",
    )
    pool = load_scenario_pool(jsonl_path)
    assert [s.seed for s in pool[shared_prompt]] == [sc1.seed, sc2.seed]

    class _MiniTok:
        pad_token_id = 0
        eos_token_id = 2
        chat_template = "{{ messages }}"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [10 + b for b in text.encode("utf-8")]

        def decode(self, tokens: Any, skip_special_tokens: bool = True) -> str:
            toks = [int(t) for t in tokens]
            if skip_special_tokens:
                toks = [t for t in toks if t not in {0, 2}]
            return bytes(t - 10 for t in toks).decode("utf-8", errors="ignore")

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = True,
            add_generation_prompt: bool = True,
            return_dict: bool = False,
        ) -> list[int]:
            del tokenize, add_generation_prompt, return_dict
            return self.encode(messages[-1]["content"])

    tok = _MiniTok()

    def _make_oracle_model(turns_per_slot: list[list[str]]) -> Any:
        step_idx = [0]

        class _SeqModel:
            device = "cpu"

            def generate(
                self,
                *,
                input_ids: Any,
                attention_mask: Any = None,
                max_new_tokens: int = 128,
                do_sample: bool = True,
                temperature: float = 1.0,
                pad_token_id: int = 0,
                output_scores: bool = False,
                return_dict_in_generate: bool = False,
                use_cache: bool = True,
            ) -> Any:
                del attention_mask, max_new_tokens, do_sample, temperature, pad_token_id
                del output_scores, return_dict_in_generate, use_cache
                t_idx = step_idx[0]
                step_idx[0] += 1
                rows = list(input_ids)
                seqs: list[list[int]] = []
                for r_idx, r in enumerate(rows):
                    reply = turns_per_slot[r_idx][min(t_idx, len(turns_per_slot[r_idx]) - 1)]
                    seqs.append([*r, *tok.encode(reply), 2])
                return SimpleNamespace(sequences=seqs, scores=None)

        return _SeqModel()

    rollout_fn = build_trl_rollout_func(
        tok,
        max_turns=6,
        max_completion_length=16384,
        rollout_batch_size=4,
        domain_pack="core_8",
        scenario_pool=pool,
    )
    prompt_msg = [{"role": "user", "content": shared_prompt}]

    # Group 1 (G=2): both rollouts must hit sc1 (seed 5), so turns1 scores 1.0 on both
    out1 = rollout_fn(
        [prompt_msg, prompt_msg],
        SimpleNamespace(
            model=_make_oracle_model([turns1, turns1]), args=SimpleNamespace(num_generations=2)
        ),
    )
    assert out1["rewards"] == [1.0, 1.0]

    # Group 2 (G=2): cursor advances to sc2 (seed 6), so turns2 scores 1.0 on both
    out2 = rollout_fn(
        [prompt_msg, prompt_msg],
        SimpleNamespace(
            model=_make_oracle_model([turns2, turns2]), args=SimpleNamespace(num_generations=2)
        ),
    )
    assert out2["rewards"] == [1.0, 1.0]


def test_sft_and_grpo_report_to_none_unsloth_import_order_and_rollout_batch_default() -> None:
    """Verify headless Colab report_to='none', rollout_batch_size=4, and Unsloth import order."""
    assert SFTWarmupConfig().report_to == "none"
    grpo_cfg = GRPOTrainingConfig()
    assert grpo_cfg.report_to == "none"
    assert grpo_cfg.rollout_batch_size == 4

    assert parse_sft_args(["--report-to", "wandb"]).report_to == "wandb"
    assert parse_grpo_args(["--report-to", "tensorboard"]).report_to == "tensorboard"

    repo_root = Path(__file__).resolve().parents[1]
    for script_name in ("train_sft.py", "train_grpo.py"):
        src = (repo_root / "scripts" / script_name).read_text(encoding="utf-8")
        unsloth_pos = src.index("from unsloth import FastLanguageModel")
        trl_pos = src.index("from trl import")
        assert unsloth_pos < trl_pos, f"{script_name} must import unsloth before trl"


def test_sft_mode_aware_lr_cosine_and_grpo_rlvr_stability_defaults() -> None:
    """Verify mode-aware SFT LR/cosine and GRPO beta/DAPO clip-higher/truncation-mask defaults."""
    assert resolve_sft_learning_rate(None, training_mode="lora") == 1e-4
    assert resolve_sft_learning_rate(None, training_mode="full") == 2e-5
    assert resolve_sft_learning_rate(5e-5, training_mode="lora") == 5e-5

    sft_cfg = SFTWarmupConfig()
    assert sft_cfg.learning_rate is None
    assert sft_cfg.num_train_epochs == 2
    assert sft_cfg.lr_scheduler_type == "cosine"
    assert sft_cfg.tool_call_format == "granite"

    grpo_cfg = GRPOTrainingConfig()
    assert grpo_cfg.tool_call_format == "granite"
    assert grpo_cfg.beta == 0.02
    assert grpo_cfg.epsilon == 0.2
    assert grpo_cfg.epsilon_high == 0.28
    assert grpo_cfg.mask_truncated_completions is True
    assert grpo_cfg.warmup_ratio == 0.03
    assert grpo_cfg.lr_scheduler_type == "cosine"
    assert grpo_cfg.max_grad_norm == 1.0

    sft_ns = parse_sft_args(["--lr-scheduler-type", "linear", "--learning-rate", "1.5e-4"])
    assert sft_ns.lr_scheduler_type == "linear"
    assert sft_ns.learning_rate == 1.5e-4
    assert sft_ns.tool_call_format == "granite"

    grpo_ns = parse_grpo_args(
        [
            "--beta",
            "0.04",
            "--epsilon-high",
            "0.3",
            "--warmup-ratio",
            "0.05",
            "--no-mask-truncated-completions",
        ]
    )
    assert grpo_ns.beta == 0.04
    assert grpo_ns.epsilon_high == 0.3
    assert grpo_ns.warmup_ratio == 0.05
    assert grpo_ns.no_mask_truncated_completions is True
    assert grpo_ns.tool_call_format == "granite"

    assert parse_eval_args([]).tool_call_format == "granite"


def test_oracle_granite_tool_format_and_intermediate_thoughts_round_trip(tmp_path: Path) -> None:
    """Verify Granite 4.2 native tool calls + intermediate <think> score 1.0 in dataset gen."""
    bundle = build_world(5, domain_pack="core_8")
    try:
        oracle = solve_world(bundle)
    finally:
        bundle.close()

    granite_turns = oracle_action_turns(oracle)
    assert len(granite_turns) >= 2
    assert all(t.startswith("<think>\n") and "</think>\n" in t for t in granite_turns)
    assert "<function=" in granite_turns[0]
    assert "<parameter=" in granite_turns[0]

    xml_plain = oracle_action_turns(oracle, tool_call_format="xml", include_tool_thoughts=False)
    assert xml_plain[0].startswith("<tool_call>\n")
    assert '"tool_name"' in xml_plain[0]

    summary = generate_dataset(
        output_dir=tmp_path,
        train_count=6,
        eval_count=3,
        tool_call_format="granite",
        include_tool_thoughts=True,
    )
    assert summary["tool_call_format"] == "granite"
    assert summary["include_tool_thoughts"] is True
    rows = [
        json.loads(ln)
        for ln in (tmp_path / "train_scenarios.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(rows) == 6
    asst_msgs = [m["content"] for r in rows for m in r["messages"] if m["role"] == "assistant"]
    assert asst_msgs
    assert all("<think>\n" in c and "</think>\n" in c for c in asst_msgs)
    tool_msgs = [c for c in asst_msgs if "<tool_call>" in c]
    assert tool_msgs
    assert all("<function=" in c for c in tool_msgs)
    assert all('{"tool_name"' not in c for c in tool_msgs)


def test_advisor_skinner_core_sentence_paraphrasing_diversity_and_invariance() -> None:
    """Verify AdvisorLinguisticSkinner genuinely paraphrases core prompts with 100% invariance."""
    train_skinner = AdvisorLinguisticSkinner(style_mode="train_diverse")
    ood_skinner = AdvisorLinguisticSkinner(style_mode="ood")
    rewritten_count = 0
    env = MCPDataPrepEnv(max_turns=6, domain_pack="ria_extended")
    try:
        for seed, pack in [
            *((s, "core_8") for s in range(40)),
            *((s, "ria_extended") for s in range(20, 25)),
        ]:
            bundle = build_world(seed, domain_pack=pack, compound_traps=True)
            try:
                base_sc = bundle.scenario
                base_oracle = solve_world(bundle)
            finally:
                bundle.close()

            train_p = train_skinner.skin_prompt(base_sc.prompt, seed=seed)
            ood_p = ood_skinner.skin_prompt(base_sc.prompt, seed=seed)
            assert train_p != ood_p
            if base_sc.prompt not in train_p:
                rewritten_count += 1

            for skinned_p in (train_p, ood_p):
                skinned_sc = base_sc.model_copy(update={"prompt": skinned_p})
                env.reset(skinned_sc)
                assert env.oracle.expected_status == base_oracle.expected_status
                assert env.oracle.expected_finding_codes == base_oracle.expected_finding_codes
                done = False
                reward = 0.0
                for turn in oracle_action_turns(env.oracle):
                    _, reward, done, _ = env.step(turn)
                assert done and reward == 1.0
    finally:
        env.close()

    # Vast majority of non-task/non-marketing slots must have their core sentence rewritten
    assert rewritten_count >= 30
