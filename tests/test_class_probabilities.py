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

"""Tests for the ``probabilities`` return mode: class probabilities of forecasts and tables.

The fixtures are a JointFM 2 deployment's own output for requests this client
built: ``class_health_metadata`` is the health of a deployment whose head
decodes columns with classes, each request fixture what the client sent to
it, and each response fixture what it answered. The served model lists four
classes per categorical cell, one more than the columns declare.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import copy
from typing import Any

import numpy as np
import pytest

from jointfm_client import (
    CLASS_PROBABILITIES_RETURN_MODE,
    SUPPORTED_RETURN_MODES,
    ClassProbabilities,
    ClassProbabilityForecastResult,
    ColumnSpec,
    DataFrameSchema,
    ForecastResponse,
    JointFMClient,
    JointFMServiceError,
    TableClassProbabilityResult,
    TableResponse,
    UnsupportedServiceContractError,
    build_forecast_payload,
    build_table_payload,
    require_class_probability_support,
    validate_service_metadata,
)
from jointfm_client.contract import HealthMetadata

_MODEL_VERSION = "jointfm-serving:0.2.0+ckpt.classes-1"
_SEED = 3
_SUM_TOLERANCE = 1e-9

_DISTRICTS: dict[str | int, int] = {"north": 0, "south": 1, "east": 2}
_TABLE_COLUMNS = (
    ColumnSpec(name="size", modality="numeric"),
    ColumnSpec(name="garden", modality="binary"),
    ColumnSpec(
        name="district",
        modality="categorical",
        vocabulary_size=3,
        mapping=_DISTRICTS,
        role="target",
    ),
)
_CONTEXT_ROWS = (
    {"size": 50.0, "garden": 0.0, "district": 0.0},
    {"size": 72.0, "garden": 1.0, "district": None},
    {"size": 95.0, "garden": 1.0, "district": 1.0},
    {"size": 61.0, "garden": 0.0, "district": 0.0},
    {"size": 120.0, "garden": 1.0, "district": 2.0},
)
_QUERY_ROWS = (
    {"size": 80.0, "garden": 1.0, "district": None},
    {"size": None, "garden": None, "district": None},
)
# Query row 1 asks for every column: its numeric cell lists no classes.
_REQUESTED_CELLS = {
    "history_rows": {"district": [1]},
    "query_rows": {"district": [0, 1], "garden": [1], "size": [1]},
}
# Answer rows: context row 1, then query rows 0 and 1; answer columns size,
# garden, and district. True where a cell lists classes.
_TABLE_LISTED = np.array(
    [[False, False, True], [False, False, True], [False, True, True]]
)

_FORECAST_SCHEMA = DataFrameSchema(
    columns=(
        ColumnSpec(name="temperature", modality="numeric"),
        ColumnSpec(name="alarm", modality="binary", nullable=True, role="target"),
        ColumnSpec(
            name="state", modality="categorical", vocabulary_size=3, role="target"
        ),
    ),
    time_index_mode="continuous_float",
    time_column="t",
)
_HISTORY_ROWS = (
    {"t": 0.0, "temperature": 11.5, "alarm": 0.0, "state": 0.0},
    {"t": 1.0, "temperature": 12.1, "alarm": 0.0, "state": 1.0},
    {"t": 2.0, "temperature": 13.4, "alarm": None, "state": 1.0},
    {"t": 3.5, "temperature": 12.8, "alarm": 1.0, "state": 2.0},
    {"t": 4.0, "temperature": 14.2, "alarm": 1.0, "state": 2.0},
    {"t": 5.0, "temperature": 13.9, "alarm": 0.0, "state": 0.0},
)
_QUERY_TIMES = (6.0, 7.0)
_REQUESTED_COLUMNS = ("temperature", "alarm", "state")

_Loader = Callable[[str], dict[str, Any]]


def _table_payload(**overrides: Any) -> dict[str, Any]:
    """Build the table request of the fixtures."""
    fields: dict[str, Any] = {
        "model_version": _MODEL_VERSION,
        "columns": _TABLE_COLUMNS,
        "history_rows": [dict(row) for row in _CONTEXT_ROWS],
        "query_rows": [dict(row) for row in _QUERY_ROWS],
        "requested_cells": _REQUESTED_CELLS,
        "return_mode": "probabilities",
        "seed": _SEED,
        **overrides,
    }
    return build_table_payload(**fields)


def _forecast_payload(**overrides: Any) -> dict[str, Any]:
    """Build the forecast request of the fixtures."""
    fields: dict[str, Any] = {
        "model_version": _MODEL_VERSION,
        "schema": _FORECAST_SCHEMA,
        "history_rows": [dict(row) for row in _HISTORY_ROWS],
        "query_times": list(_QUERY_TIMES),
        "requested_columns": list(_REQUESTED_COLUMNS),
        "return_mode": "probabilities",
        "seed": _SEED,
        **overrides,
    }
    return build_forecast_payload(**fields)


class _Transport:
    """Fake JSON transport for a deployment that serves one canned answer."""

    def __init__(
        self,
        *,
        health_payload: Mapping[str, Any],
        predict_payload: Mapping[str, Any] | None = None,
    ) -> None:
        """Remember the advertisement and the canned answer to serve."""
        self.health_payload = health_payload
        self.predict_payload = predict_payload
        self.payloads: list[dict[str, Any]] = []

    def get_json(self, url: str) -> Mapping[str, Any]:
        """Serve the health advertisement on the local health route."""
        assert url == "http://127.0.0.1:8080/healthz"
        return self.health_payload

    def post_json(self, url: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Record the request and answer it."""
        assert url == "http://127.0.0.1:8080/predict"
        assert self.predict_payload is not None
        self.payloads.append(dict(payload))
        return self.predict_payload


def _client(transport: _Transport) -> JointFMClient:
    """Build a local-service client over the fake transport."""
    return JointFMClient(
        health_url="http://127.0.0.1:8080/healthz",
        predict_url="http://127.0.0.1:8080/predict",
        transport=transport,
    )


def _table_result(json_fixture_loader: _Loader) -> TableClassProbabilityResult:
    """Parse the captured table answer."""
    result = TableResponse.from_payload(
        json_fixture_loader("jointfm_2/table_probabilities_response"),
        request_payload=json_fixture_loader("jointfm_2/table_probabilities_request"),
    )
    assert isinstance(result, TableClassProbabilityResult)
    return result


def _forecast_result(json_fixture_loader: _Loader) -> ClassProbabilityForecastResult:
    """Parse the captured forecast answer."""
    result = ForecastResponse.from_payload(
        json_fixture_loader("jointfm_2/forecast_probabilities_response"),
        request_payload=json_fixture_loader("jointfm_2/forecast_probabilities_request"),
    )
    assert isinstance(result, ClassProbabilityForecastResult)
    return result


def _assert_holds_the_lists(
    probabilities: ClassProbabilities, grid: list[list[list[float] | None]]
) -> None:
    """Check every list of the wire ``grid`` against the parsed array, NaN elsewhere."""
    values = probabilities.values
    assert not values.flags.writeable
    for row_index, row in enumerate(grid):
        for column_index, cell in enumerate(row):
            parsed = values[row_index, column_index]
            listed = [] if cell is None else cell
            np.testing.assert_array_equal(parsed[: len(listed)], listed)
            assert np.isnan(parsed[len(listed) :]).all()
            if cell is not None:
                assert parsed[: len(listed)].sum() == pytest.approx(
                    1.0, abs=_SUM_TOLERANCE
                )


def test_the_mode_is_one_the_client_sends() -> None:
    """The client's return modes include the class probabilities."""
    assert CLASS_PROBABILITIES_RETURN_MODE == "probabilities"
    assert CLASS_PROBABILITIES_RETURN_MODE in SUPPORTED_RETURN_MODES


def test_a_deployment_that_advertises_the_mode_passes_the_health_check_and_the_gate(
    json_fixture_loader: _Loader,
) -> None:
    """A deployment whose head decodes classes advertises the mode."""
    health = json_fixture_loader("jointfm_2/class_health_metadata")
    assert CLASS_PROBABILITIES_RETURN_MODE in health["supported_return_modes"]

    validate_service_metadata(health, expected_model_version=_MODEL_VERSION)
    require_class_probability_support(HealthMetadata.from_payload(health))


@pytest.mark.parametrize(
    "fixture", ["jointfm_1/health_metadata", "jointfm_2/health_metadata"]
)
def test_a_deployment_without_the_mode_stays_valid_and_is_never_sent_a_request(
    fixture: str, json_fixture_loader: _Loader
) -> None:
    """A JointFM 1 deployment and a numeric JointFM 2 head pass health and fail the gate."""
    health = json_fixture_loader(fixture)
    validate_service_metadata(health, expected_model_version=health["model_version"])
    transport = _Transport(health_payload=health)
    client = _client(transport)

    with pytest.raises(
        UnsupportedServiceContractError, match="does not answer class probabilities"
    ):
        client.forecast_probabilities(
            [dict(row) for row in _HISTORY_ROWS],
            query_times=list(_QUERY_TIMES),
            schema=_FORECAST_SCHEMA,
            model_version=health["model_version"],
        )
    assert transport.payloads == []


def test_the_client_builds_the_requests_the_deployment_accepted(
    json_fixture_loader: _Loader,
) -> None:
    """The request fixtures are what the builders write."""
    assert _table_payload() == json_fixture_loader(
        "jointfm_2/table_probabilities_request"
    )
    assert _forecast_payload() == json_fixture_loader(
        "jointfm_2/forecast_probabilities_request"
    )


def test_a_request_for_no_class_column_is_refused_before_sending() -> None:
    """Only binary, categorical, and ordinal columns list classes."""
    with pytest.raises(ValueError, match="asks for none: \\['size'\\]"):
        _table_payload(
            requested_cells={"query_rows": {"size": [0, 1]}},
            query_rows=[
                {"size": None, "garden": 1.0, "district": 0.0},
                {"size": None, "garden": 0.0, "district": 1.0},
            ],
        )
    with pytest.raises(ValueError, match="asks for none: \\['temperature'\\]"):
        _forecast_payload(requested_columns=["temperature"])


def test_a_table_answer_lists_classes_in_the_requested_class_cells(
    json_fixture_loader: _Loader,
) -> None:
    """A numeric cell and a cell the request did not ask for hold NaN."""
    result = _table_result(json_fixture_loader)
    probabilities = result.probabilities

    assert result.requested_columns == ("size", "garden", "district")
    assert probabilities.class_counts == (0, 2, 4)
    assert probabilities.missing_state == (False, False, False)
    assert result.to_numpy().shape == (3, 3, 4)
    np.testing.assert_array_equal(probabilities.listed_cells, _TABLE_LISTED)
    _assert_holds_the_lists(
        probabilities,
        json_fixture_loader("jointfm_2/table_probabilities_response")["outputs"][
            "probabilities"
        ],
    )


def test_a_column_reads_its_own_probabilities_and_labels(
    json_fixture_loader: _Loader,
) -> None:
    """Labels follow the request's mapping; a class it does not name keeps its code."""
    table = _table_result(json_fixture_loader)
    forecast = _forecast_result(json_fixture_loader)

    assert table.class_labels == {
        "garden": (0, 1),
        "district": ("north", "south", "east", 3),
    }
    assert forecast.class_labels == {"alarm": (0, 1, None), "state": (0, 1, 2, 3)}
    district = table.probabilities["district"]
    assert district.shape == (3, 4)
    assert not district.flags.writeable
    np.testing.assert_array_equal(district, table.to_numpy()[:, 2, :])
    garden = table.probabilities["garden"]
    assert garden.shape == (3, 2)
    assert np.isnan(garden[:2]).all()
    assert forecast.probabilities["alarm"].shape == (2, 3)
    with pytest.raises(KeyError, match="'size' lists no classes"):
        table.probabilities["size"]


def test_a_forecast_answer_ends_a_nullable_columns_list_with_its_missing_state(
    json_fixture_loader: _Loader,
) -> None:
    """The nullable binary column lists two codes and then its missing state."""
    result = _forecast_result(json_fixture_loader)
    probabilities = result.probabilities

    assert result.query_times == _QUERY_TIMES
    assert result.requested_columns == _REQUESTED_COLUMNS
    assert probabilities.class_counts == (0, 3, 4)
    assert probabilities.missing_state == (False, True, False)
    assert result.to_numpy().shape == (2, 3, 4)
    assert result.outputs.probabilities is probabilities
    np.testing.assert_array_equal(
        probabilities.listed_cells, [[False, True, True], [False, True, True]]
    )
    _assert_holds_the_lists(
        probabilities,
        json_fixture_loader("jointfm_2/forecast_probabilities_response")["outputs"][
            "probabilities"
        ],
    )


def test_the_table_frames_list_each_probability_once(
    json_fixture_loader: _Loader,
) -> None:
    """Three categorical cells of four classes and one binary cell make 14 rows."""
    pytest.importorskip("pandas")
    result = _table_result(json_fixture_loader)
    values = result.to_numpy()

    tidy = result.to_pandas_tidy()
    wide = result.to_pandas_wide()

    assert list(tidy.columns) == [
        "row_list",
        "row",
        "requested_column",
        "class",
        "missing_state",
        "value",
    ]
    assert len(tidy) == 14
    assert not tidy["missing_state"].any()
    assert list(tidy.itertuples(index=False, name=None))[-5:-3] == [
        ("query_rows", 1, "garden", 1, False, values[2, 1, 1]),
        ("query_rows", 1, "district", 0, False, values[2, 2, 0]),
    ]
    assert list(wide.columns) == [
        "class",
        "row_list",
        "row",
        "size",
        "garden",
        "district",
    ]
    assert len(wide) == 4 * 3
    assert wide["size"].isna().all()
    np.testing.assert_array_equal(wide["district"], values[:, 2, :].T.reshape(-1))


def test_the_forecast_frames_mark_the_missing_state(
    json_fixture_loader: _Loader,
) -> None:
    """The tidy frame marks the last entry of each nullable cell's list."""
    pytest.importorskip("pandas")
    result = _forecast_result(json_fixture_loader)

    tidy = result.to_pandas_tidy()
    wide = result.to_pandas_wide()

    assert list(tidy.columns) == [
        "query_time",
        "requested_column",
        "class",
        "missing_state",
        "value",
    ]
    assert len(tidy) == 2 * (3 + 4)
    marked = tidy[tidy["missing_state"]]
    assert list(
        marked[["query_time", "requested_column", "class"]].itertuples(
            index=False, name=None
        )
    ) == [(6.0, "alarm", 2), (7.0, "alarm", 2)]
    assert list(wide.columns) == ["class", "query_time", *_REQUESTED_COLUMNS]
    assert len(wide) == 4 * 2


def test_the_client_sends_both_requests_and_types_the_answers(
    json_fixture_loader: _Loader,
) -> None:
    """The client checks the advertisement, sends the request, and parses the answer."""
    health = json_fixture_loader("jointfm_2/class_health_metadata")
    table_transport = _Transport(
        health_payload=health,
        predict_payload=json_fixture_loader("jointfm_2/table_probabilities_response"),
    )
    forecast_transport = _Transport(
        health_payload=health,
        predict_payload=json_fixture_loader(
            "jointfm_2/forecast_probabilities_response"
        ),
    )

    table = _client(table_transport).predict_table(
        [dict(row) for row in _CONTEXT_ROWS],
        query_rows=[dict(row) for row in _QUERY_ROWS],
        requested_cells=_REQUESTED_CELLS,
        columns=_TABLE_COLUMNS,
        return_mode="probabilities",
        seed=_SEED,
    )
    forecast = _client(forecast_transport).forecast_probabilities(
        [dict(row) for row in _HISTORY_ROWS],
        query_times=list(_QUERY_TIMES),
        schema=_FORECAST_SCHEMA,
        requested_columns=list(_REQUESTED_COLUMNS),
        seed=_SEED,
    )

    assert isinstance(table, TableClassProbabilityResult)
    assert isinstance(forecast, ClassProbabilityForecastResult)
    assert table_transport.payloads == [
        json_fixture_loader("jointfm_2/table_probabilities_request")
    ]
    assert forecast_transport.payloads == [
        json_fixture_loader("jointfm_2/forecast_probabilities_request")
    ]


def _list_classes_in_a_numeric_cell(outputs: dict[str, Any]) -> None:
    """Answer the requested size of query row 1, a numeric cell."""
    outputs["probabilities"][2][0] = [0.5, 0.5]


def _blank_a_class_cell(outputs: dict[str, Any]) -> None:
    """Leave the requested district of query row 0 unanswered."""
    outputs["probabilities"][1][2] = None


def _list_classes_in_an_unrequested_cell(outputs: dict[str, Any]) -> None:
    """Answer the garden of query row 0, which the request did not ask for."""
    outputs["probabilities"][1][1] = [0.5, 0.5]


def _break_a_sum(outputs: dict[str, Any]) -> None:
    """Make the district probabilities of query row 0 sum to more than one."""
    outputs["probabilities"][1][2][0] += 0.01


def _shorten_one_list(outputs: dict[str, Any]) -> None:
    """List three classes in one district cell beside four in the others."""
    outputs["probabilities"][1][2] = [0.2, 0.3, 0.5]


def _list_three_codes_in_a_binary_cell(outputs: dict[str, Any]) -> None:
    """A binary column that is not nullable lists exactly two codes."""
    outputs["probabilities"][2][1] = [0.2, 0.3, 0.5]


def _leave_a_probability_range(outputs: dict[str, Any]) -> None:
    """Hold a probability above one."""
    outputs["probabilities"][2][1] = [1.5, -0.5]


def _answer_a_second_mode(outputs: dict[str, Any]) -> None:
    """Fill the mean beside the probabilities."""
    outputs["mean"] = [[1.0, 1.0, 1.0]] * 3


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (
            _list_classes_in_a_numeric_cell,
            r"outputs\.probabilities\[2\]\[0\] lists classes in a cell that holds none",
        ),
        (
            _blank_a_class_cell,
            r"outputs\.probabilities\[1\]\[2\] is null in a requested cell",
        ),
        (
            _list_classes_in_an_unrequested_cell,
            r"outputs\.probabilities\[1\]\[1\] lists classes in a cell that holds none",
        ),
        (_break_a_sum, r"outputs\.probabilities\[1\]\[2\] must sum to one"),
        (_shorten_one_list, "another cell of its column lists"),
        (_list_three_codes_in_a_binary_cell, "lists 3 codes in binary column 1"),
        (
            _leave_a_probability_range,
            r"outputs\.probabilities\[2\]\[1\]\[0\] must lie in \[0, 1\]",
        ),
        (_answer_a_second_mode, r"outputs\.mean must be null"),
    ],
)
def test_a_table_answer_that_departs_from_the_request_is_refused(
    edit: Callable[[dict[str, Any]], None],
    message: str,
    json_fixture_loader: _Loader,
) -> None:
    """Every list sits in a requested class cell and is a distribution over its classes."""
    response = copy.deepcopy(
        json_fixture_loader("jointfm_2/table_probabilities_response")
    )
    edit(response["outputs"])

    with pytest.raises(ValueError, match=message):
        TableResponse.from_payload(
            response,
            request_payload=json_fixture_loader(
                "jointfm_2/table_probabilities_request"
            ),
        )


def test_a_forecast_answer_without_the_missing_state_is_refused(
    json_fixture_loader: _Loader,
) -> None:
    """A nullable binary column lists two codes and its missing state."""
    response = json_fixture_loader("jointfm_2/forecast_probabilities_response")
    for row in response["outputs"]["probabilities"]:
        row[1] = [0.25, 0.75]

    with pytest.raises(ValueError, match="must list at least 3 probabilities"):
        ForecastResponse.from_payload(
            response,
            request_payload=json_fixture_loader(
                "jointfm_2/forecast_probabilities_request"
            ),
        )


def test_a_malformed_answer_surfaces_as_a_service_error(
    json_fixture_loader: _Loader,
) -> None:
    """The client reports a contract break as a service error, not a ValueError."""
    response = json_fixture_loader("jointfm_2/forecast_probabilities_response")
    response["outputs"]["probabilities"][0][2] = None
    transport = _Transport(
        health_payload=json_fixture_loader("jointfm_2/class_health_metadata"),
        predict_payload=response,
    )

    with pytest.raises(JointFMServiceError, match="is null in a requested cell"):
        _client(transport).forecast_probabilities(
            [dict(row) for row in _HISTORY_ROWS],
            query_times=list(_QUERY_TIMES),
            schema=_FORECAST_SCHEMA,
            requested_columns=list(_REQUESTED_COLUMNS),
            seed=_SEED,
        )
