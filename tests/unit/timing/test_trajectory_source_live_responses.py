# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mid-trajectory snapshots of live-response datasets seed recorded responses."""

import logging
from unittest.mock import MagicMock

import pytest
from pytest import param

from aiperf.common.enums import ConversationContextMode
from aiperf.common.models import ConversationMetadata, DatasetMetadata, TurnMetadata
from aiperf.plugin.enums import DatasetSamplingStrategy
from aiperf.timing.trajectory_source import TrajectorySource


def _dataset(has_recorded: bool) -> DatasetMetadata:
    return DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace",
                turns=[
                    TurnMetadata(
                        timestamp_ms=i * 10_000.0,
                        has_recorded_prior_response=has_recorded and i > 0,
                    )
                    for i in range(4)
                ],
            )
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
        default_context_mode=ConversationContextMode.DELTAS_WITHOUT_RESPONSES,
    )


@pytest.mark.parametrize(
    "has_recorded,warns",
    [
        param(False, True, id="no-recorded-responses-warns"),
        param(True, False, id="recorded-responses-seed-silently"),
    ],
)  # fmt: skip
def test_live_delta_snapshot_warning_depends_on_recorded_responses(
    caplog, has_recorded, warns
):
    sampler = MagicMock()
    sampler.next_conversation_id.return_value = "trace"
    with caplog.at_level(logging.WARNING):
        TrajectorySource(
            dataset_metadata=_dataset(has_recorded),
            dataset_sampler=sampler,
            concurrency=1,
            random_seed=42,
            start_min_ratio=0.5,
            start_max_ratio=0.5,
        )
    assert ("DELTAS_WITHOUT_RESPONSES" in caplog.text) is warns
