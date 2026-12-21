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

"""What the SDK sends and refuses for the capabilities only JointFM 2 has.

Every request here is built by the SDK and checked as built; no test reads a
model's answer.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import pytest

from jointfm_client import (
    ColumnSpec,
    DataFrameSchema,
    JointFMClient,
    UnsupportedServiceContractError,
    apply_representations,
    build_completion_payload,
    build_forecast_payload,
    build_forecast_payload_from_dataframe,
)

_Loader = Callable[[str], dict[str, Any]]
_MODEL_VERSION = "jointfm-inference:0.3.0+ckpt.sdk-test"
_HISTORY_ROWS = 8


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


def _history() -> Any:
    """Two series on a continuous time axis."""
    pandas = pytest.importorskip("pandas")
    return pandas.DataFrame(
        {
            "t": [float(row) for row in range(_HISTORY_ROWS)],
            "temperature": [10.0 + 0.5 * row for row in range(_HISTORY_ROWS)],
            "load": [40.0 + row for row in range(_HISTORY_ROWS)],
        }
    )


def test_a_data_frame_gap_is_sent_as_a_missing_history_cell() -> None:
    """NaN in a column not declared nullable becomes ``history_missing_cells``."""
    frame = _history()
    frame.loc[[3, 4, 6], "temperature"] = None

    request = build_forecast_payload_from_dataframe(
        frame,
        model_version=_MODEL_VERSION,
        time_index_mode="continuous_float",
        time_column="t",
        query_times=[float(_HISTORY_ROWS)],
        target_columns=["load"],
    )

    assert request["history_missing_cells"] == {"temperature": [3, 4, 6]}
    assert all(column.get("nullable") is None for column in request["columns"])


def test_a_representation_hint_travels_as_the_column_trait() -> None:
    """The hint is the column's ``traits.representation``."""
    request = build_forecast_payload_from_dataframe(
        _history(),
        model_version=_MODEL_VERSION,
        time_index_mode="continuous_float",
        time_column="t",
        query_times=[float(_HISTORY_ROWS)],
        target_columns=["load"],
        representations={"temperature": "log_return", "load": "level"},
    )

    assert [column.get("traits") for column in request["columns"]] == [
        {"representation": "log_return"},
        {"representation": "level"},
    ]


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
