# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""UserSession threading of recorded vs live responses (``prior_response_messages``)."""

from __future__ import annotations

import pytest

from aiperf.common.enums import ConversationContextMode
from aiperf.common.models import Conversation, Turn
from aiperf.plugin.enums import EndpointType
from aiperf.workers.session_manager import UserSession
from tests.unit.endpoints.conftest import (
    create_endpoint_with_mock_transport,
    create_model_endpoint,
)
from tests.unit.endpoints.test_base_endpoint import MockEndpoint


def _msg(role: str, content: str) -> dict[str, str]:
    return {"role": role, "content": content}


def _live_conversation() -> Conversation:
    """Turn 1 appends after a live response, turn 2 threads the recorded one
    (reasoning stripped), turn 3 re-sends its recorded prefix (context cut)."""
    return Conversation(
        session_id="c",
        context_mode=ConversationContextMode.DELTAS_WITHOUT_RESPONSES,
        turns=[
            Turn(raw_messages=[_msg("system", "S"), _msg("user", "U0")]),
            Turn(
                raw_messages=[_msg("user", "U1")],
                prior_response_messages=[_msg("assistant", "A0")],
            ),
            Turn(
                raw_messages=[_msg("user", "U2")],
                prior_response_messages=[_msg("assistant", "A1")],
                use_recorded_prior_response=True,
            ),
            Turn(
                raw_messages=[_msg("system", "S"), _msg("user", "CUT")],
                reset_context=True,
            ),
            Turn(
                raw_messages=[_msg("user", "U4")],
                prior_response_messages=[_msg("assistant", "A3")],
            ),
        ],
    )


def _session(conv: Conversation) -> UserSession:
    return UserSession(
        x_correlation_id="x",
        num_turns=len(conv.turns),
        conversation=conv,
        context_mode=conv.context_mode,
    )


@pytest.fixture
def endpoint():
    return create_endpoint_with_mock_transport(
        MockEndpoint,
        create_model_endpoint(EndpointType.CHAT, base_url="http://localhost:8000/v1"),
    )


def _wire(endpoint, session: UserSession) -> list[str]:
    return [m["content"] for m in endpoint.build_messages(session.turn_list)]


def _live(i: int) -> Turn:
    return Turn(role="assistant", raw_messages=[_msg("assistant", f"LIVE{i}")])


def test_linear_replay_threads_live_responses(endpoint):
    s = _session(_live_conversation())
    s.advance_turn(0)
    assert _wire(endpoint, s) == ["S", "U0"]
    s.store_response(_live(0))
    s.advance_turn(1)
    assert _wire(endpoint, s) == ["S", "U0", "LIVE0", "U1"]


def test_shorter_prompt_turn_replaces_live_with_recorded_response(endpoint):
    s = _session(_live_conversation())
    for i in range(2):
        s.advance_turn(i)
        s.store_response(_live(i))
    s.advance_turn(2)
    assert _wire(endpoint, s) == ["S", "U0", "LIVE0", "U1", "A1", "U2"]


def test_reset_turn_resends_recorded_prefix_then_goes_live(endpoint):
    s = _session(_live_conversation())
    for i in range(4):
        s.advance_turn(i)
        s.store_response(_live(i))
    assert _wire(endpoint, s)[:2] == ["S", "CUT"]
    s.advance_turn(4)
    assert _wire(endpoint, s) == ["S", "CUT", "LIVE3", "U4"]


def test_missing_live_response_falls_back_to_recorded(endpoint):
    s = _session(_live_conversation())
    s.advance_turn(0)
    s.advance_turn(1)
    assert _wire(endpoint, s) == ["S", "U0", "A0", "U1"]


def test_mid_trajectory_start_seeds_recorded_responses_then_goes_live(endpoint):
    s = _session(_live_conversation())
    s.advance_turn(2)
    assert _wire(endpoint, s) == ["S", "U0", "A0", "U1", "A1", "U2"]
    s.store_response(_live(2))
    s.advance_turn(3)
    s.store_response(_live(3))
    s.advance_turn(4)
    assert _wire(endpoint, s) == ["S", "CUT", "LIVE3", "U4"]


def test_datasets_without_recorded_responses_are_unchanged(endpoint):
    conv = Conversation(
        session_id="plain",
        context_mode=ConversationContextMode.DELTAS_WITHOUT_RESPONSES,
        turns=[Turn(raw_messages=[_msg("user", f"Q{i}")]) for i in range(3)],
    )
    s = _session(conv)
    s.advance_turn(2)
    assert _wire(endpoint, s) == ["Q2"]
    s.store_response(_live(2))
    assert _wire(endpoint, s) == ["Q2", "LIVE2"]


def test_turn_metadata_flags_recorded_prior_response():
    conv = _live_conversation()
    assert [t.metadata().has_recorded_prior_response for t in conv.turns] == [
        False,
        True,
        True,
        False,
        True,
    ]
