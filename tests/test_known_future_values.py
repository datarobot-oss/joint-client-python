# Copyright 2026 DataRobot, Inc. and its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for known future values in the ``query_rows`` of a forecast.

Outside ``return_mode='log_prob'``, a value in a forecast's ``query_rows`` is a
value the caller already knows at that query time, such as a planned price. A
JointFM 2 deployment observes it before it forecasts the other cells and
answers ``null`` there. The SDK checks what such a value can mean before a
round trip, refuses to send it to a deployment that would not read it, and
parses the ``null`` it gets back as NaN.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd
import pytest

from jointfm_client import (
    ColumnSpec,
    DataFrameSchema,
    ForecastOutputs,
    ForecastRequest,
    ForecastRequestMetadata,
    JointFMClient,
    UnsupportedServiceContractError,
    build_forecast_payload_from_dataframe,
)
from jointfm_client.contract import ColumnRole, ReturnMode

_MODEL_VERSION = "jointfm-serving:0.2.0+ckpt.sdk-test"
_HISTORY_ROWS = (
    {"price": 9.5, "promotion": 0.0, "sales": 41.0},
    {"price": 10.0, "promotion": 1.0, "sales": 58.0},
)
# The price is known at both query times, the promotion at the second alone.
_KNOWN_ROWS = (
    {"price": 12.0, "promotion": None, "sales": None},
    {"price": 12.5, "promotion": 1.0, "sales": None},
)


def _schema(price_role: ColumnRole = "feature") -> DataFrameSchema:
    return DataFrameSchema(
        columns=(
            ColumnSpec(name="price", modality="numeric", role=price_role),
            ColumnSpec(name="promotion", modality="numeric", role="known_dynamic"),
            ColumnSpec(name="sales", modality="numeric", role="target"),
        ),
        time_index_mode="ordinal",
    )


def _request(
    *,
    query_rows: Any = _KNOWN_ROWS,
    return_mode: ReturnMode = "mean",
    price_role: ColumnRole = "feature",
) -> ForecastRequest:
    return ForecastRequest(
        metadata=ForecastRequestMetadata(
            model_version=_MODEL_VERSION, return_mode=return_mode
        ),
        schema=_schema(price_role),
        history_rows=_HISTORY_ROWS,
        query_times=(2, 3),
        query_rows=query_rows,
        seed=7,
    )


class _RecordingTransport:
    """Fake JSON transport serving one captured health payload."""

    def __init__(self, health_payload: Mapping[str, Any]) -> None:
        self.health_payload = health_payload
        self.payloads: list[dict[str, Any]] = []

    def get_json(self, url: str) -> Mapping[str, Any]:
        assert url == "http://127.0.0.1:8080/healthz"
        return self.health_payload

    def post_json(self, url: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        self.payloads.append(dict(payload))
        raise AssertionError("the request reached the deployment")


def _client(transport: _RecordingTransport) -> JointFMClient:
    return JointFMClient(
        health_url="http://127.0.0.1:8080/healthz",
        predict_url="http://127.0.0.1:8080/predict",
        transport=transport,
    )


def test_the_payload_carries_the_known_values_and_their_nulls() -> None:
    """A known value and a null cell reach the payload as the caller wrote them."""
    payload = _request().to_payload()

    assert payload["query_rows"] == [dict(row) for row in _KNOWN_ROWS]
    assert payload["return_mode"] == "mean"


@pytest.mark.parametrize(
    ("query_rows", "price_role", "message"),
    [
        pytest.param(
            ({**_KNOWN_ROWS[0], "sales": 50.0}, _KNOWN_ROWS[1]),
            "feature",
            "sales holds a value of a target column",
            id="target_value",
        ),
        pytest.param(
            _KNOWN_ROWS,
            "past_dynamic",
            "price holds a value of a past_dynamic column",
            id="past_dynamic_value",
        ),
        pytest.param(
            ({**_KNOWN_ROWS[0], "price": float("inf")}, _KNOWN_ROWS[1]),
            "feature",
            "must be finite",
            id="infinite_value",
        ),
        pytest.param(_KNOWN_ROWS[:1], "feature", "one row per query time", id="short"),
    ],
)
def test_a_known_value_no_forecast_can_read_is_refused(
    query_rows: Any, price_role: ColumnRole, message: str
) -> None:
    """A value the deployment would refuse fails before any round trip."""
    with pytest.raises(ValueError, match=message):
        _request(query_rows=query_rows, price_role=price_role)


def test_a_row_that_knows_every_value_leaves_nothing_to_forecast() -> None:
    """With no target, a row knowing every value has no cell left to draw."""
    schema = DataFrameSchema(
        columns=(
            ColumnSpec(name="price", modality="numeric"),
            ColumnSpec(name="promotion", modality="numeric"),
        ),
        time_index_mode="ordinal",
    )

    with pytest.raises(ValueError, match="leaves nothing to forecast"):
        ForecastRequest(
            metadata=ForecastRequestMetadata(model_version=_MODEL_VERSION),
            schema=schema,
            history_rows=({"price": 9.5, "promotion": 0.0},),
            query_times=(1,),
            query_rows=({"price": 12.0, "promotion": 1.0},),
        )


def test_log_prob_still_scores_every_value_of_its_query_rows() -> None:
    """Under log_prob a null is a value missing from the scored row, not a cell to forecast."""
    with pytest.raises(ValueError, match="must carry an observed value"):
        _request(return_mode="log_prob")


def test_a_dataframe_turns_unknown_cells_into_nulls() -> None:
    """Outside log_prob, NaN in any column of the query rows is a cell to forecast."""
    history = pd.DataFrame(_HISTORY_ROWS)
    known = pd.DataFrame(_KNOWN_ROWS, dtype=float)

    payload = build_forecast_payload_from_dataframe(
        history,
        model_version=_MODEL_VERSION,
        time_index_mode="ordinal",
        query_times=(2, 3),
        columns=_schema().columns,
        query_rows=known,
    )

    assert payload["query_rows"] == [dict(row) for row in _KNOWN_ROWS]
    with pytest.raises(ValueError, match="null but column is not nullable"):
        build_forecast_payload_from_dataframe(
            history,
            model_version=_MODEL_VERSION,
            time_index_mode="ordinal",
            query_times=(2, 3),
            columns=_schema().columns,
            return_mode="log_prob",
            query_rows=known,
        )


@pytest.mark.parametrize(
    "health_fixture", ["jointfm_1/health_metadata", "jointfm_2/ordered_health_metadata"]
)
def test_only_a_jointfm_2_deployment_is_sent_known_values(
    json_fixture_loader: Callable[[str], dict[str, Any]], health_fixture: str
) -> None:
    """A JointFM 1 deployment reads no known future, so the SDK never sends one."""
    transport = _RecordingTransport(json_fixture_loader(health_fixture))
    client = _client(transport)

    if health_fixture.startswith("jointfm_1"):
        with pytest.raises(UnsupportedServiceContractError, match="known future"):
            client.forecast_mean(
                list(_HISTORY_ROWS),
                query_times=(2, 3),
                columns=_schema().columns,
                query_rows=_KNOWN_ROWS,
            )
        assert transport.payloads == []
        return
    with pytest.raises(AssertionError, match="reached the deployment"):
        client.forecast_mean(
            list(_HISTORY_ROWS),
            query_times=(2, 3),
            columns=_schema().columns,
            query_rows=_KNOWN_ROWS,
        )
    assert transport.payloads[0]["query_rows"] == [dict(row) for row in _KNOWN_ROWS]


def test_null_at_a_known_cell_parses_to_nan_and_nowhere_else() -> None:
    """The answer may hold null where a value was known, and only there in a non-nullable column."""
    known_cells = np.array([[True, False, False], [True, True, False]])
    outputs = {
        "query_times": [2, 3],
        "requested_columns": ["price", "promotion", "sales"],
        "mean": [[None, 0.4, 61.0], [None, None, 63.5]],
        "samples": None,
        "quantiles": None,
    }

    parsed = ForecastOutputs.from_payload(
        outputs, return_mode="mean", known_cells=known_cells
    )

    assert parsed.mean is not None
    np.testing.assert_array_equal(np.isnan(parsed.mean), known_cells)
    with pytest.raises(ValueError, match="at known future values"):
        ForecastOutputs.from_payload(
            {**outputs, "mean": [[None, None, 61.0], [None, None, 63.5]]},
            return_mode="mean",
            known_cells=known_cells,
        )
