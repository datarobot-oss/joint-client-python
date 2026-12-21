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

"""Every JointFM 2 capability, against answers captured from a running JointFM 2 service.

The fixtures under ``tests/fixtures/jointfm_2/capabilities/`` are the requests
``jointfm_2_capability_requests.py`` builds and the answers a JointFM 2
service gave to them; nothing in an answer is written by hand.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pytest

from jointfm_2_capability_requests import capability_requests
from jointfm_client import (
    ColumnSpec,
    DataFrameSchema,
    ForecastResponse,
    HealthMetadata,
    JointFMClient,
    TableResponse,
    UnsupportedServiceContractError,
    apply_representations,
    build_completion_payload,
    build_forecast_payload,
    validate_service_metadata,
)

_Loader = Callable[[str], dict[str, Any]]
_DIRECTORY = "jointfm_2/capabilities"
_TABLE_LAYOUT_MODES = ("complete",)


def _pair(loader: _Loader, name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return one request fixture and the answer captured for it."""
    return (
        loader(f"{_DIRECTORY}/{name}_request"),
        loader(f"{_DIRECTORY}/{name}_response"),
    )


def _parse(loader: _Loader, name: str) -> ForecastResponse | TableResponse:
    """Parse one captured answer against its request, as the client does."""
    request, response = _pair(loader, name)
    if request["query_mode"] in _TABLE_LAYOUT_MODES or "requested_cells" in request:
        return TableResponse.from_payload(response, request_payload=request)
    return ForecastResponse.from_payload(response, request_payload=request)


class _Transport:
    """Fake JSON transport that serves one advertisement and records requests."""

    def __init__(self, health_payload: Mapping[str, Any]) -> None:
        """Remember the advertisement."""
        self.health_payload = health_payload
        self.payloads: list[dict[str, Any]] = []

    def get_json(self, url: str) -> Mapping[str, Any]:
        """Serve the advertisement."""
        return self.health_payload

    def post_json(self, url: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Record a request the client should never have sent."""
        self.payloads.append(dict(payload))
        raise AssertionError("the client sent a request it should have refused")


def _client(health_payload: Mapping[str, Any]) -> tuple[JointFMClient, _Transport]:
    """Build a local-service client over the fake transport."""
    transport = _Transport(health_payload)
    client = JointFMClient(
        health_url="http://127.0.0.1:8080/healthz",
        predict_url="http://127.0.0.1:8080/predict",
        transport=transport,
    )
    return client, transport


@pytest.mark.parametrize("name", sorted(capability_requests()))
def test_each_request_fixture_is_what_the_sdk_builds(
    name: str, json_fixture_loader: _Loader
) -> None:
    """A captured answer verifies the SDK only for a request the SDK sends."""
    assert capability_requests()[name]() == json_fixture_loader(
        f"{_DIRECTORY}/{name}_request"
    )


@pytest.mark.parametrize("name", sorted(capability_requests()))
def test_each_captured_answer_parses(name: str, json_fixture_loader: _Loader) -> None:
    """The SDK reads every answer the service gave, in the layout its request fixes."""
    result = _parse(json_fixture_loader, name)
    request, _ = _pair(json_fixture_loader, name)
    assert result.return_mode == request["return_mode"]


def test_the_captured_health_is_a_jointfm_2_contract(
    json_fixture_loader: _Loader,
) -> None:
    """The service advertises every capability the fixtures exercise."""
    payload = json_fixture_loader(f"{_DIRECTORY}/health_metadata")
    validate_service_metadata(payload)
    health = HealthMetadata.from_payload(payload)

    assert health.generation == "jointfm-2"
    assert "complete" in health.supported_query_modes
    assert "probabilities" in health.supported_return_modes
    assert "representation" in health.supported_metadata_traits


def test_a_completion_answers_its_requested_history_cells(
    json_fixture_loader: _Loader,
) -> None:
    """The answer names the history rows it completes and leaves a categorical mean null."""
    result = _parse(json_fixture_loader, "complete_mean")

    assert isinstance(result, TableResponse)
    assert result.rows.history_rows == (9, 10)
    assert result.rows.query_rows == ()
    assert result.requested_columns == ("load", "regime")
    mean = result.to_numpy()
    assert np.isfinite(mean[:, 0]).all()
    assert np.isnan(mean[:, 1]).all()


def test_a_completion_lists_the_class_probabilities_of_its_class_cells(
    json_fixture_loader: _Loader,
) -> None:
    """A requested categorical cell lists its classes; the numeric one lists none."""
    result = _parse(json_fixture_loader, "complete_probabilities")
    values = result.to_numpy()

    assert np.isnan(values[:, 0]).all()
    np.testing.assert_allclose(np.nansum(values[:, 1], axis=-1), 1.0, rtol=1e-6)


def test_a_mixed_forecast_leaves_undefined_summaries_null(
    json_fixture_loader: _Loader,
) -> None:
    """Categorical and nullable columns define no mean, ordinal ones no mean either."""
    mean = _parse(json_fixture_loader, "mixed_mean").to_numpy()
    quantiles = _parse(json_fixture_loader, "mixed_quantiles").to_numpy()

    assert np.isfinite(mean[:, :2]).all()
    assert np.isnan(mean[:, 2:]).all()
    assert np.isnan(quantiles[:, :, 2]).all()
    assert np.isfinite(quantiles[:, :, 3]).all()
    assert np.isnan(quantiles[:, :, 4]).all()


def test_a_summary_null_in_a_column_that_defines_it_is_refused(
    json_fixture_loader: _Loader,
) -> None:
    """``null`` stays refused in a numeric column's mean."""
    request, response = _pair(json_fixture_loader, "mixed_mean")
    response["outputs"]["mean"][0][1] = None

    with pytest.raises(ValueError, match=r"outputs.mean\[0\]\[1\]"):
        ForecastResponse.from_payload(response, request_payload=request)


def test_a_known_future_value_is_answered_null(json_fixture_loader: _Loader) -> None:
    """The deployment observes the known temperature and forecasts the load alone."""
    mean = _parse(json_fixture_loader, "known_future_mean").to_numpy()

    assert np.isnan(mean[:, 0]).all()
    assert np.isfinite(mean[:, 1]).all()


def test_a_data_frame_gap_is_sent_as_a_missing_history_cell(
    json_fixture_loader: _Loader,
) -> None:
    """NaN in a column not declared nullable becomes ``history_missing_cells``."""
    request, _ = _pair(json_fixture_loader, "missing_cells_mean")

    assert request["history_missing_cells"] == {"temperature": [3, 4, 5, 17]}
    assert all(column.get("nullable") is None for column in request["columns"])
    assert np.isfinite(
        _parse(json_fixture_loader, "missing_cells_mean").to_numpy()
    ).all()


def test_a_representation_hint_travels_as_the_column_trait(
    json_fixture_loader: _Loader,
) -> None:
    """The hint is the column's ``traits.representation``."""
    request, _ = _pair(json_fixture_loader, "representation_mean")

    assert [column.get("traits") for column in request["columns"]] == [
        {"representation": "log_return"},
        {"representation": "level"},
    ]


def test_a_condition_pins_its_column_at_the_covered_position(
    json_fixture_loader: _Loader,
) -> None:
    """The pinned value is answered as the mean, and the other column moves with it."""
    request, response = _pair(json_fixture_loader, "condition_mean")
    conditioned = ForecastResponse.from_payload(response, request_payload=request)
    unconditioned = _parse(json_fixture_loader, "forecast_mean")

    assert conditioned.to_numpy()[0, 1] == pytest.approx(48.0)
    np.testing.assert_allclose(
        conditioned.to_numpy()[1:], unconditioned.to_numpy()[1:], rtol=1e-6
    )
    assert conditioned.plausibility is not None


_SCHEMA = DataFrameSchema(
    columns=[
        ColumnSpec(name="price", modality="numeric", role="target"),
        ColumnSpec(name="state", modality="categorical", vocabulary_size=2),
    ],
    time_index_mode="ordinal",
)
_ROWS: list[dict[str, Any]] = [
    {"price": 10.0 + row, "state": row % 2} for row in range(6)
]


@pytest.mark.parametrize(
    ("representations", "message"),
    [
        ({"price": "percent"}, "Unsupported representations.price"),
        ({"state": "level"}, "describes 'numeric' columns"),
        ({"volume": "level"}, "undeclared columns"),
    ],
)
def test_an_invalid_representation_is_refused(
    representations: dict[str, Any], message: str
) -> None:
    """A form the model does not know, a non-numeric column, or an undeclared one."""
    with pytest.raises(ValueError, match=message):
        apply_representations(_SCHEMA.columns, representations)


def test_a_marked_missing_cell_must_hold_none() -> None:
    """A cell marked missing holds no value, and an unmarked gap is refused."""
    with pytest.raises(ValueError, match="must hold None"):
        build_forecast_payload(
            model_version="m",
            schema=_SCHEMA,
            history_rows=_ROWS,
            query_times=[6],
            history_missing_cells={"price": [2]},
        )
    gapped = [dict(row) for row in _ROWS]
    gapped[2]["price"] = None
    with pytest.raises(ValueError, match="not declared nullable"):
        build_forecast_payload(
            model_version="m", schema=_SCHEMA, history_rows=gapped, query_times=[6]
        )
    payload = build_forecast_payload(
        model_version="m",
        schema=_SCHEMA,
        history_rows=gapped,
        query_times=[6],
        history_missing_cells={"price": [2]},
    )
    assert payload["history_missing_cells"] == {"price": [2]}


def test_a_completion_refuses_a_requested_cell_marked_missing() -> None:
    """A missing cell is neither read nor predicted, so it cannot be requested."""
    gapped = [dict(row) for row in _ROWS]
    gapped[2]["price"] = None
    with pytest.raises(ValueError, match="both requested and marked missing"):
        build_completion_payload(
            model_version="m",
            schema=_SCHEMA,
            history_rows=gapped,
            requested_cells={"price": [2]},
            history_missing_cells={"price": [2]},
        )


def test_a_jointfm_1_deployment_is_refused_every_jointfm_2_capability(
    json_fixture_loader: _Loader,
) -> None:
    """Completion, missing cells, and hints never reach a JointFM 1 deployment."""
    pandas = pytest.importorskip("pandas")
    client, transport = _client(json_fixture_loader("jointfm_1/health_metadata"))
    frame = pandas.DataFrame({"price": [10.0, None, 12.0, 13.0], "volume": [1.0] * 4})

    with pytest.raises(UnsupportedServiceContractError, match="does not complete"):
        client.complete_history(frame, requested_cells={"price": [1]})
    with pytest.raises(UnsupportedServiceContractError, match="missing history cells"):
        client.forecast(frame, query_times=[4])
    with pytest.raises(UnsupportedServiceContractError, match="metadata traits"):
        client.forecast(
            frame.fillna(11.0), query_times=[4], representations={"price": "log_return"}
        )
    assert transport.payloads == []
