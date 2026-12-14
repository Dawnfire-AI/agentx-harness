# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in live-response weka replay (``AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES``)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from aiperf.common import environment as env_mod
from aiperf.common.enums import ConversationContextMode
from aiperf.dataset.loader.weka_synth_buf import ConversationReconstructor
from aiperf.dataset.loader.weka_trace import WekaTraceLoader
from tests.unit.dataset.loader._shared_helpers import _mk_user_config, _stub_loader
from tests.unit.dataset.loader.test_weka_tool_shaped_messages import (
    _run_pool_inproc,
    _scope_trace,
)

BS = 16


def _decode_blocks(hash_ids: list[int]) -> list[int]:
    out: list[int] = []
    for h in hash_ids:
        out.extend(range(h * 1000, h * 1000 + BS))
    return out


def _tail(n: int, seed: str) -> list[int]:
    base = (sum(ord(c) for c in seed) % 97) * 100_000 + 50_000
    return list(range(base, base + n))


def _text(tokens: list[int]) -> str:
    return "|".join(str(t) for t in tokens)


def _recon(live: bool) -> ConversationReconstructor:
    return ConversationReconstructor(
        block_size=BS,
        decode_block_tokens=_decode_blocks,
        sample_partial_tail_tokens=_tail,
        decode_tokens_to_text=_text,
        live_responses=live,
    )


# (hash_ids, in_tokens, out_tokens) per turn:
#   1: append-only (in1 >= in0 + out0) -> live delta
#   2: shorter than parent prompt + output (reasoning stripped) -> recorded
#   3: LCP cut into earlier context -> reset to the recorded prefix
_TURNS = [
    ([1, 2], 2 * BS + 5, 20),
    ([1, 2, 3, 4, 5, 6], 6 * BS + 3, 200),
    ([1, 2, 3, 4, 5, 6, 7, 8], 8 * BS + 1, 10),
    ([1, 9, 10], 3 * BS + 2, 10),
]


def _walk(live: bool):
    r = _recon(live)
    deltas = []
    for k, (hash_ids, in_tokens, _out) in enumerate(_TURNS):
        if k == 0:
            r.init_turn_0(
                hash_ids=hash_ids,
                in_tokens=in_tokens,
                tool_tokens=0,
                system_tokens=0,
                seed="t:0",
            )
        else:
            prev_hash, prev_in, prev_out = _TURNS[k - 1]
            r.advance_turn(
                prev_hash_ids=prev_hash,
                prev_in_tokens=prev_in,
                prev_out_tokens=prev_out,
                curr_hash_ids=hash_ids,
                curr_in_tokens=in_tokens,
                seed=f"t:{k}",
            )
        deltas.append(r.turn_delta())
    return deltas


def test_reconstructor_recorded_mode_resets_on_every_tail_strip():
    deltas = _walk(live=False)
    assert [d.reset_context for d in deltas] == [False, True, True, True]
    assert all(d.prior_response_messages is None for d in deltas)
    assert all(d.live_fields() == {} for d in deltas)


def test_reconstructor_live_append_turn_sends_only_new_user_content():
    rec = _walk(live=False)
    live = _walk(live=True)
    assert live[0] == rec[0]
    d1 = live[1]
    assert d1.reset_context is False
    assert [m["role"] for m in d1.delta_messages] == ["user"]
    assert d1.delta_messages == [rec[1].delta_messages[-1]]
    assert d1.prior_response_messages == [rec[1].delta_messages[-2]]
    assert d1.prior_response_messages[0]["role"] == "assistant"
    assert d1.use_recorded_prior_response is False


def test_reconstructor_live_shorter_prompt_threads_recorded_response():
    rec = _walk(live=False)
    d2 = _walk(live=True)[2]
    assert d2.reset_context is False
    assert all(m["role"] != "assistant" for m in d2.delta_messages)
    assert d2.prior_response_messages == [rec[2].delta_messages[-2]]
    assert d2.use_recorded_prior_response is True


def test_reconstructor_live_context_cut_falls_back_to_recorded_prefix():
    rec = _walk(live=False)
    d3 = _walk(live=True)[3]
    assert d3.reset_context is True
    assert d3.delta_messages == rec[3].delta_messages
    assert d3.prior_response_messages is None


# Loader level


@pytest.fixture
def live_env(monkeypatch):
    monkeypatch.setattr(
        env_mod.Environment.DATASET,
        "WEKA_LIVE_ASSISTANT_RESPONSES",
        True,
        raising=False,
    )


def _loader(tmp_path: Path) -> WekaTraceLoader:
    trace = _scope_trace("trace_live")
    p = tmp_path / f"{trace['id']}.json"
    p.write_text(json.dumps(trace))
    loader = WekaTraceLoader(filename=str(p), run=_mk_user_config())
    _stub_loader(loader)
    return loader


def _convert(loader: WekaTraceLoader):
    return loader.convert_to_conversations(loader.load_dataset())


def test_loader_default_is_recorded_replay(tmp_path):
    loader = _loader(tmp_path)
    assert (
        WekaTraceLoader.get_default_context_mode()
        == ConversationContextMode.DELTAS_WITH_RESPONSES
    )
    for conv in _convert(loader):
        assert conv.context_mode == ConversationContextMode.DELTAS_WITH_RESPONSES
        for turn in conv.turns:
            assert turn.prior_response_messages is None
            assert turn.use_recorded_prior_response is False
            assert turn.extra_body is None
            dumped = turn.model_dump(exclude_defaults=True)
            assert "prior_response_messages" not in dumped
            assert "use_recorded_prior_response" not in dumped


def test_loader_live_mode_emits_no_assistant_segments_on_append_turns(
    live_env, tmp_path
):
    convs = _convert(_loader(tmp_path))
    assert (
        WekaTraceLoader.get_default_context_mode()
        == ConversationContextMode.DELTAS_WITHOUT_RESPONSES
    )
    live_turns = 0
    for conv in convs:
        assert conv.context_mode == ConversationContextMode.DELTAS_WITHOUT_RESPONSES
        for k, turn in enumerate(conv.turns):
            assert turn.extra_body == {"ignore_eos": True}
            assert turn.max_tokens is not None
            if k == 0:
                assert turn.prior_response_messages is None
                continue
            if turn.reset_context:
                assert turn.prior_response_messages is None
                continue
            live_turns += 1
            assert all(m["role"] != "assistant" for m in turn.raw_messages)
            assert turn.raw_messages, "a live delta must end with new user input"
            for m in turn.prior_response_messages:
                assert m["role"] == "assistant"
    assert live_turns > 0


def test_loader_live_natural_stop_sends_ignore_eos_false(
    live_env, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        env_mod.Environment.DATASET,
        "WEKA_LIVE_NATURAL_STOP",
        True,
        raising=False,
    )
    convs = _convert(_loader(tmp_path))
    assert convs
    for conv in convs:
        for turn in conv.turns:
            assert turn.extra_body == {"ignore_eos": False}
            assert turn.max_tokens is not None


def test_loader_live_mode_rejects_tool_shaped_messages(live_env, monkeypatch, tmp_path):
    monkeypatch.setattr(
        env_mod.Environment.DATASET,
        "WEKA_TOOL_SHAPED_MESSAGES",
        True,
        raising=False,
    )
    with pytest.raises(ValueError, match="incompatible"):
        _loader(tmp_path)


def test_parallel_live_mode_matches_serial(live_env, tmp_path):
    loader = _loader(tmp_path)
    data = loader.load_dataset()
    plans = loader._build_reconstruction_plans(data)
    common = dict(
        parent_plans=plans.parent_plans,
        child_plans=plans.child_plans,
        data=data,
        ignore_delays=False,
        think_time_only=False,
        cap_seconds=None,
        t_start=0.0,
        model_map_per_trace={
            tid: loader._build_model_map(w[0]) for tid, w in data.items()
        },
        metric_values_by_trace=loader._build_shared_metric_values(
            plans.parent_plans, plans.child_plans, plans.flat_plans
        ),
        flat_plans=plans.flat_plans,
    )
    serial = loader._reconstruct_serial(dropped_per_trace={}, **common)
    with (
        patch(
            "aiperf.dataset.loader.weka_parallel_convert.run_parallel_weka_reconstruction",
            side_effect=lambda tasks, **kw: _run_pool_inproc(tasks, **kw),
        ),
        patch(
            "aiperf.dataset.loader.weka_parallel_convert.Tokenizer.from_pretrained",
            return_value=loader.prompt_generator.tokenizer,
        ),
    ):
        parallel = loader._reconstruct_parallel(configured_workers=1, **common)
    s = {c.session_id: c for c in serial}
    p = {c.session_id: c for c in parallel}
    assert set(s) == set(p)
    for sid in s:
        assert s[sid].model_dump_json() == p[sid].model_dump_json()
