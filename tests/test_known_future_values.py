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


def _client(transport: Any) -> JointFMClient:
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


class _AnsweringTransport:
    """Fake JSON transport serving one health payload and answering every forecast."""

    def __init__(
        self,
        health_payload: Mapping[str, Any],
        outputs: Callable[[Mapping[str, Any]], dict[str, Any]],
    ) -> None:
        self.health_payload = health_payload
        self.outputs = outputs
        self.payloads: list[dict[str, Any]] = []

    def get_json(self, url: str) -> Mapping[str, Any]:
        return self.health_payload

    def post_json(self, url: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        if payload.get("request_type") == "health":
            return self.health_payload
        self.payloads.append(dict(payload))
        health = self.health_payload
        outputs = {
            "query_times": list(payload["query_times"]),
            "requested_columns": [column["name"] for column in payload["columns"]],
            "mean": None,
            "samples": None,
            "quantiles": None,
            "log_prob": None,
            "rows": None,
            **self.outputs(payload),
        }
        return {
            "schema_version": health["schema_version"],
            "image_version": health["image_version"],
            "model_version": health["model_version"],
            "checkpoint_version": health["checkpoint_version"],
            "head": health["head"],
            "query_mode": "forecast",
            "return_mode": payload["return_mode"],
            "outputs": outputs,
            "plausibility": None,
            "diagnostics": {
                "history_rows": len(payload["history_rows"]),
                "horizon_count": len(payload["query_times"]),
                "seed": payload["seed"],
            },
            "errors": [],
        }


_KNOWN_CELLS = np.array([[True, False, False], [True, True, False]])


def _answered(value: float) -> list[list[float | None]]:
    """One answer grid holding ``value`` in every cell but the known ones, which hold null."""
    return [[None if known else value for known in row] for row in _KNOWN_CELLS]


def test_split_sample_batches_merge_with_nan_at_the_known_cells(
    json_fixture_loader: Callable[[str], dict[str, Any]],
) -> None:
    """Above the deployment's sample cap every batch carries the known values, and the merged draws hold NaN there alone."""
    health = json_fixture_loader("jointfm_2/ordered_health_metadata")
    cap = health["max_sample_count"]
    sample_count = 2 * cap + 1

    def samples(payload: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "samples": [
                _answered(float(payload["seed"])) for _ in range(payload["n_samples"])
            ]
        }

    transport = _AnsweringTransport(health, samples)

    result = _client(transport).forecast_samples(
        list(_HISTORY_ROWS),
        query_times=(2, 3),
        columns=_schema().columns,
        query_rows=_KNOWN_ROWS,
        n_samples=sample_count,
        seed=7,
    )

    batch_sizes = [payload["n_samples"] for payload in transport.payloads]
    assert sum(batch_sizes) == sample_count and max(batch_sizes) <= cap
    assert len(batch_sizes) == 3
    assert all(
        payload["query_rows"] == [dict(row) for row in _KNOWN_ROWS]
        for payload in transport.payloads
    )
    draws = result.outputs.samples
    assert draws is not None and draws.shape == (sample_count, 2, 3)
    np.testing.assert_array_equal(
        np.isnan(draws), np.broadcast_to(_KNOWN_CELLS, draws.shape)
    )
    # Each batch answers its own seed, so the merged draws keep the batch order.
    np.testing.assert_array_equal(
        draws[:, 0, 2], np.repeat([7.0, 8.0, 9.0], batch_sizes)
    )


def test_quantiles_send_the_known_values_and_read_null_at_their_cells(
    json_fixture_loader: Callable[[str], dict[str, Any]],
) -> None:
    """Every quantile surface holds NaN at the known cells and its values elsewhere."""
    levels = (0.1, 0.9)

    def quantiles(payload: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "quantiles": [
                {"quantile": level, "values": _answered(level)}
                for level in payload["quantiles"]
            ]
        }

    transport = _AnsweringTransport(
        json_fixture_loader("jointfm_2/ordered_health_metadata"), quantiles
    )

    result = _client(transport).forecast_quantiles(
        list(_HISTORY_ROWS),
        query_times=(2, 3),
        columns=_schema().columns,
        query_rows=_KNOWN_ROWS,
        quantiles=levels,
        seed=7,
    )

    (payload,) = transport.payloads
    assert payload["query_rows"] == [dict(row) for row in _KNOWN_ROWS]
    assert result.outputs.quantiles is not None
    for level, entry in zip(levels, result.outputs.quantiles, strict=True):
        assert entry.quantile == level
        np.testing.assert_array_equal(np.isnan(entry.values), _KNOWN_CELLS)
        assert set(entry.values[~_KNOWN_CELLS].tolist()) == {level}


def test_probabilities_send_the_known_values_and_read_null_at_a_known_class_cell(
    json_fixture_loader: Callable[[str], dict[str, Any]],
) -> None:
    """A class cell whose value the caller knows lists no classes, as a cell of a numeric column does."""
    columns = (
        ColumnSpec(name="promotion", modality="binary", role="known_dynamic"),
        ColumnSpec(name="sales", modality="numeric", role="target"),
        ColumnSpec(name="channel", modality="binary", role="target"),
    )
    history = [
        {"promotion": 0.0, "sales": 41.0, "channel": 1.0},
        {"promotion": 1.0, "sales": 58.0, "channel": 0.0},
    ]
    known_rows = (
        {"promotion": 1.0, "sales": None, "channel": None},
        {"promotion": None, "sales": None, "channel": None},
    )

    def probabilities(payload: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "probabilities": [
                [None, None, [0.25, 0.75]],
                [[0.5, 0.5], None, [0.4, 0.6]],
            ]
        }

    transport = _AnsweringTransport(
        json_fixture_loader("jointfm_2/class_health_metadata"), probabilities
    )

    result = _client(transport).forecast_probabilities(
        history, query_times=(2, 3), columns=columns, query_rows=known_rows, seed=7
    )

    (payload,) = transport.payloads
    assert payload["query_rows"] == [dict(row) for row in known_rows]
    values = result.probabilities.values
    assert bool(np.isnan(values[0, 0]).all())
    np.testing.assert_allclose(values[1, 0], [0.5, 0.5])
    np.testing.assert_allclose(values[:, 2], [[0.25, 0.75], [0.4, 0.6]])
    assert bool(np.isnan(values[:, 1]).all())
