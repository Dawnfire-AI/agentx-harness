# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Live replay keeps the whole assistant message, reasoning included."""

from typing import Any

import orjson
import pytest

from aiperf.common import environment as env_mod
from aiperf.common.models import Text, Turn
from aiperf.common.models.record_models import RequestRecord, TextResponse
from aiperf.endpoints.openai_chat import ChatEndpoint
from aiperf.plugin.enums import EndpointType
from tests.unit.endpoints.conftest import (
    create_endpoint_with_mock_transport,
    create_model_endpoint,
    create_request_info,
)


@pytest.fixture
def endpoint() -> ChatEndpoint:
    model_endpoint = create_model_endpoint(EndpointType.CHAT)
    return create_endpoint_with_mock_transport(ChatEndpoint, model_endpoint)


@pytest.fixture
def live_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        env_mod.Environment.DATASET,
        "WEKA_LIVE_ASSISTANT_RESPONSES",
        True,
        raising=False,
    )


def _stream(*deltas: dict[str, Any]) -> RequestRecord:
    return RequestRecord(
        responses=[
            TextResponse(
                perf_ns=i,
                text=orjson.dumps(
                    {"object": "chat.completion.chunk", "choices": [{"delta": d}]}
                ).decode(),
            )
            for i, d in enumerate(deltas, start=1)
        ]
    )


_TOOL_CALL = {
    "index": 0,
    "id": "call_1",
    "type": "function",
    "function": {"name": "ls", "arguments": "{}"},
}


def test_process_responses_live_streamed_reasoning_kept_as_field(endpoint, live_env):
    record = _stream(
        {"reasoning_content": "Think "},
        {"reasoning_content": "hard."},
        {"content": "The "},
        {"content": "answer."},
    )
    _, turn = endpoint.process_responses(record, capture_assistant_turn=True)
    assert turn.raw_messages == [
        {
            "role": "assistant",
            "reasoning_content": "Think hard.",
            "content": "The answer.",
        }
    ]


def test_process_responses_live_reasoning_field_name_preserved(endpoint, live_env):
    record = _stream({"reasoning": "Hmm."}, {"content": "Yes."})
    _, turn = endpoint.process_responses(record, capture_assistant_turn=True)
    assert turn.raw_messages == [
        {"role": "assistant", "reasoning": "Hmm.", "content": "Yes."}
    ]


def test_process_responses_live_reasoning_only_sends_empty_content(endpoint, live_env):
    record = _stream({"reasoning_content": "Out of tokens while thinking"})
    _, turn = endpoint.process_responses(record, capture_assistant_turn=True)
    assert turn.raw_messages == [
        {
            "role": "assistant",
            "reasoning_content": "Out of tokens while thinking",
            "content": "",
        }
    ]


def test_process_responses_live_reasoning_and_tool_calls(endpoint, live_env):
    record = _stream(
        {"reasoning_content": "Need a listing."},
        {"tool_calls": [_TOOL_CALL]},
    )
    _, turn = endpoint.process_responses(record, capture_assistant_turn=True)
    assert turn.raw_messages == [
        {
            "role": "assistant",
            "reasoning_content": "Need a listing.",
            "content": "",
            "tool_calls": [{k: v for k, v in _TOOL_CALL.items() if k != "index"}],
        }
    ]


def test_process_responses_live_non_streaming_reasoning(endpoint, live_env):
    record = RequestRecord(
        responses=[
            TextResponse(
                perf_ns=1,
                text=orjson.dumps(
                    {
                        "object": "chat.completion",
                        "choices": [
                            {"message": {"reasoning_content": "R", "content": "C"}}
                        ],
                    }
                ).decode(),
            )
        ]
    )
    _, turn = endpoint.process_responses(record, capture_assistant_turn=True)
    assert turn.raw_messages == [
        {"role": "assistant", "reasoning_content": "R", "content": "C"}
    ]


def test_process_responses_live_without_reasoning_unchanged(endpoint, live_env):
    record = _stream({"content": "Plain."})
    _, turn = endpoint.process_responses(record, capture_assistant_turn=True)
    assert turn.raw_messages is None
    assert turn.texts[0].contents == ["Plain."]


def test_process_responses_recorded_mode_reasoning_unchanged(endpoint):
    record = _stream({"reasoning_content": "Think."}, {"content": "Done."})
    _, turn = endpoint.process_responses(record, capture_assistant_turn=True)
    assert turn.raw_messages is None
    assert turn.texts[0].contents == ["Think.Done."]


def test_format_payload_live_reasoning_reaches_the_wire(endpoint, live_env):
    _, assistant = endpoint.process_responses(
        _stream({"reasoning_content": "R"}, {"content": "C"}),
        capture_assistant_turn=True,
    )
    turns = [
        Turn(texts=[Text(contents=["Q1"])]),
        assistant,
        Turn(texts=[Text(contents=["Q2"])]),
    ]
    payload = endpoint.format_payload(
        create_request_info(endpoint.model_endpoint, turns=turns)
    )
    assert payload["messages"][1] == {
        "role": "assistant",
        "reasoning_content": "R",
        "content": "C",
    }
