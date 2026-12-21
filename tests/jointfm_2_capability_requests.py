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

"""The JointFM 2 capability requests, as this SDK's builders write them.

``tests/fixtures/jointfm_2/capabilities/`` holds one ``<name>_request.json``
per entry of :func:`capability_requests` and the answer a running JointFM 2
service gave to it, captured by ``task fixtures:capture:jointfm-2``. The
tests rebuild every request here and compare it with its fixture, so a
fixture is always a request the SDK sends. Run this module to rewrite the
request fixtures after changing a request: ``task run -- python
tests/jointfm_2_capability_requests.py``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import pandas as pd

from jointfm_client import (
    EqualityCondition,
    IntervalCondition,
    build_completion_payload_from_dataframe,
    build_forecast_payload_from_dataframe,
    build_table_payload_from_dataframe,
)
from jointfm_client.contract import ReturnMode

FIXTURE_DIRECTORY: Final = (
    Path(__file__).parent / "fixtures" / "jointfm_2" / "capabilities"
)
# The capture replaces this placeholder with the served model version.
MODEL_VERSION: Final = "jointfm-inference:0.3.0+ckpt.sdk-test"
HISTORY_ROWS: Final = 24
QUERY_TIMES: Final = [24.0, 25.0, 26.0]
QUANTILES: Final = [0.1, 0.5, 0.9]
SAMPLE_COUNT: Final = 4
SEED: Final = 7
REGIMES: Final = {"calm": 0, "busy": 1, "peak": 2}
SIZES: Final = {"small": 0, "medium": 1, "large": 2}


def _numeric_history() -> pd.DataFrame:
    """Two related series on a continuous time axis."""
    return pd.DataFrame(
        {
            "t": [float(row) for row in range(HISTORY_ROWS)],
            "temperature": [
                12.0 + 3.0 * math.sin(row / 4.0) for row in range(HISTORY_ROWS)
            ],
            "load": [
                40.0 + 2.0 * math.sin(row / 4.0) + 0.25 * row
                for row in range(HISTORY_ROWS)
            ],
        }
    )


def _mixed_history() -> pd.DataFrame:
    """A numeric series beside a categorical, an ordinal, and a nullable binary column."""
    frame = _numeric_history()
    frame["regime"] = [list(REGIMES)[row % 3] for row in range(HISTORY_ROWS)]
    frame["size"] = [list(SIZES)[(row // 4) % 3] for row in range(HISTORY_ROWS)]
    frame["alarm"] = pd.array(
        [None if row % 5 == 0 else bool(row % 2) for row in range(HISTORY_ROWS)],
        dtype="boolean",
    )
    return frame


def _mixed_hints() -> dict[str, Any]:
    """The column hints every mixed request shares."""
    return {
        "categorical_mappings": {"regime": REGIMES},
        "ordinal_mappings": {"size": SIZES},
        "nullable_columns": ["alarm"],
        "target_columns": ["load", "regime", "alarm"],
    }


def _forecast(return_mode: ReturnMode, **options: Any) -> dict[str, Any]:
    """One forecast of the numeric history."""
    return build_forecast_payload_from_dataframe(
        _numeric_history(),
        model_version=MODEL_VERSION,
        time_index_mode="continuous_float",
        time_column="t",
        query_times=QUERY_TIMES,
        target_columns=["load"],
        return_mode=return_mode,
        seed=SEED,
        **options,
    )


def _scored_rows() -> pd.DataFrame:
    """The observed rows a ``log_prob`` forecast scores."""
    return pd.DataFrame(
        {
            "t": QUERY_TIMES,
            "temperature": [11.0, 10.5, 10.0],
            "load": [46.0, 46.5, 47.0],
        }
    )


def _completion(return_mode: ReturnMode, **options: Any) -> dict[str, Any]:
    """One completion of two cells inside the mixed history."""
    frame = _mixed_history()
    scoring = return_mode == "log_prob"
    if not scoring:
        frame.loc[[9, 10], "load"] = None
        frame.loc[[9, 10], "regime"] = None
    return build_completion_payload_from_dataframe(
        frame,
        model_version=MODEL_VERSION,
        requested_cells={"load": [9, 10], "regime": [9, 10]},
        time_index_mode="continuous_float",
        time_column="t",
        return_mode=return_mode,
        seed=SEED,
        **_mixed_hints(),
        **options,
    )


def _table(return_mode: ReturnMode, **options: Any) -> dict[str, Any]:
    """One table: apartments whose price and district the request asks for."""
    context = pd.DataFrame(
        {
            "area": [50.0, 72.0, 95.0, 61.0, 120.0, 84.0],
            "rooms": [2.0, 3.0, 4.0, 2.0, 5.0, 3.0],
            "district": ["north", "south", "east", "north", "east", "south"],
            "price": [210.0, 280.0, 380.0, 250.0, 470.0, 330.0],
        }
    )
    query = pd.DataFrame(
        {
            "area": [80.0, 105.0],
            "rooms": [3.0, 4.0],
            "district": [None, "east"],
            "price": [None, None] if return_mode != "log_prob" else [300.0, 410.0],
        }
    )
    requested = {"query_rows": {"price": [0, 1], "district": [0]}}
    if return_mode == "log_prob":
        query.loc[0, "district"] = "south"
    return build_table_payload_from_dataframe(
        context,
        query,
        model_version=MODEL_VERSION,
        requested_cells=requested,
        categorical_mappings={"district": {"north": 0, "south": 1, "east": 2}},
        target_columns=["price"],
        return_mode=return_mode,
        seed=SEED,
        **options,
    )


def _mixed_forecast(return_mode: ReturnMode, **options: Any) -> dict[str, Any]:
    """One forecast of the mixed history, whose summaries some columns do not define."""
    return build_forecast_payload_from_dataframe(
        _mixed_history(),
        model_version=MODEL_VERSION,
        time_index_mode="continuous_float",
        time_column="t",
        query_times=QUERY_TIMES,
        return_mode=return_mode,
        seed=SEED,
        **_mixed_hints(),
        **options,
    )


def _gapped_forecast() -> dict[str, Any]:
    """A forecast whose temperature was not recorded in four history rows."""
    frame = _numeric_history()
    frame.loc[[3, 4, 5, 17], "temperature"] = None
    return build_forecast_payload_from_dataframe(
        frame,
        model_version=MODEL_VERSION,
        time_index_mode="continuous_float",
        time_column="t",
        query_times=QUERY_TIMES,
        target_columns=["load"],
        seed=SEED,
    )


def _known_future_forecast() -> dict[str, Any]:
    """A forecast of load given the temperature already known at the query times."""
    return build_forecast_payload_from_dataframe(
        _numeric_history(),
        model_version=MODEL_VERSION,
        time_index_mode="continuous_float",
        time_column="t",
        query_times=QUERY_TIMES,
        target_columns=["load"],
        known_dynamic_columns=["temperature"],
        query_rows=pd.DataFrame(
            {"t": QUERY_TIMES, "temperature": [9.0, 8.5, 8.0], "load": [None] * 3}
        ),
        seed=SEED,
    )


def _represented_forecast() -> dict[str, Any]:
    """A forecast of a level beside the log returns of another series."""
    frame = _numeric_history()
    frame["temperature"] = [0.01 * math.sin(row / 3.0) for row in range(HISTORY_ROWS)]
    return build_forecast_payload_from_dataframe(
        frame,
        model_version=MODEL_VERSION,
        time_index_mode="continuous_float",
        time_column="t",
        query_times=QUERY_TIMES,
        target_columns=["load"],
        representations={"temperature": "log_return", "load": "level"},
        seed=SEED,
    )


def capability_requests() -> dict[str, Callable[[], dict[str, Any]]]:
    """Return a builder for every request fixture, by fixture name."""
    return {
        "forecast_mean": lambda: _forecast("mean"),
        "forecast_samples": lambda: _forecast("samples", n_samples=SAMPLE_COUNT),
        "forecast_quantiles": lambda: _forecast("quantiles", quantiles=QUANTILES),
        "forecast_log_prob": lambda: _forecast("log_prob", query_rows=_scored_rows()),
        "complete_mean": lambda: _completion("mean"),
        "complete_samples": lambda: _completion("samples", n_samples=SAMPLE_COUNT),
        "complete_quantiles": lambda: _completion("quantiles", quantiles=QUANTILES),
        "complete_log_prob": lambda: _completion("log_prob"),
        "complete_probabilities": lambda: _completion("probabilities"),
        "table_mean": lambda: _table("mean"),
        "table_samples": lambda: _table("samples", n_samples=SAMPLE_COUNT),
        "table_quantiles": lambda: _table("quantiles", quantiles=QUANTILES),
        "table_log_prob": lambda: _table("log_prob"),
        "table_probabilities": lambda: _table("probabilities"),
        "mixed_mean": lambda: _mixed_forecast("mean"),
        "mixed_quantiles": lambda: _mixed_forecast("quantiles", quantiles=QUANTILES),
        "mixed_probabilities": lambda: _mixed_forecast("probabilities"),
        "missing_cells_mean": _gapped_forecast,
        "known_future_mean": _known_future_forecast,
        "representation_mean": _represented_forecast,
        "condition_mean": lambda: _forecast(
            "mean",
            condition=EqualityCondition(
                column="load", value=48.0, query_time_indices=[0]
            ),
        ),
        "condition_interval_quantiles": lambda: _forecast(
            "quantiles",
            quantiles=QUANTILES,
            n_samples=64,
            condition=IntervalCondition(column="temperature", lower=6.0, upper=8.0),
        ),
    }


def write_request_fixtures() -> list[Path]:
    """Write every request fixture, returning the paths written."""
    FIXTURE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    written = []
    for name, build in capability_requests().items():
        path = FIXTURE_DIRECTORY / f"{name}_request.json"
        path.write_text(json.dumps(build(), indent=2) + "\n", encoding="utf-8")
        written.append(path)
    return written


if __name__ == "__main__":
    print(
        f"wrote {len(write_request_fixtures())} request fixtures to {FIXTURE_DIRECTORY}"
    )
