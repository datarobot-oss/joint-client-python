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

"""Tests for what a conditional answer adds for nullable and datetime columns.

In a conditioned row, a nullable continuous cell may still be missing. The
service then answers the probability of that state in
``outputs.missing_probabilities`` and the summary of the present value in
``outputs.present_mean`` or ``outputs.present_quantiles``. A datetime value
column is answered as timestamps, and a deployment that samples discrete
combinations reports how many draws its answer rests on. Each answer below
has the layout the service's OpenAPI document describes.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pytest

from jointfm_client import (
    ForecastResponse,
    MeanForecastResult,
    QuantileForecastResult,
    SampleForecastResult,
    TableResponse,
)
from jointfm_client.contract.outputs import IntervalEstimator

_MODEL_VERSION = "jointfm-serving:0.2.0+ckpt.sdk-test"
_QUERY_TIMES = ["2026-01-09T00:00:00+00:00", "2026-01-10T00:00:00+00:00"]
_PIN = {
    "column": "price",
    "kind": "equality",
    "value": 10.4,
    "query_time_indices": [0],
}
# The pin covers the first query time, where the nullable demand may be missing.
_MISSING = [[None, 0.375], [None, None]]
_PRESENT_MEAN = [[None, 35.5], [None, None]]
_MEAN = [[10.4, None], [10.9, None]]
_LEVELS = [0.1, 0.9]


def _request(return_mode: str, **fields: Any) -> dict[str, Any]:
    """A condition request over a numeric column and a nullable numeric one."""
    return {
        "schema_version": "v6",
        "model_version": _MODEL_VERSION,
        "query_mode": "condition",
        "return_mode": return_mode,
        "time_index_mode": "absolute_datetime",
        "time_column": "timestamp",
        "columns": [
            {"name": "price", "modality": "numeric"},
            {"name": "demand", "modality": "numeric", "nullable": True},
        ],
        "query_times": list(_QUERY_TIMES),
        "conditions": [dict(_PIN)],
        "n_samples": 2,
        "seed": 3,
        **fields,
    }


def _answer(
    return_mode: str, outputs: dict[str, Any], **diagnostics: Any
) -> dict[str, Any]:
    """One conditional answer of the service over two query times and two columns."""
    return {
        "schema_version": "v6",
        "image_version": "0.2.0",
        "model_version": _MODEL_VERSION,
        "checkpoint_version": "sdk-test",
        "head": "mixed",
        "query_mode": "condition",
        "return_mode": return_mode,
        "outputs": {
            "query_times": list(_QUERY_TIMES),
            "requested_columns": ["price", "demand"],
            "rows": None,
            "mean": None,
            "samples": None,
            "quantiles": None,
            "log_prob": None,
            "probabilities": None,
        }
        | outputs,
        "plausibility": {
            "equality_log_density": -0.95,
            "region_log_probability": None,
        },
        "diagnostics": {
            "history_rows": 8,
            "horizon_count": 2,
            "seed": 3,
            "condition_draws": 2,
            "interval_estimator": None,
            **diagnostics,
        },
        "errors": [],
    }


def _mean_answer(**outputs: Any) -> dict[str, Any]:
    """A mean answer with a missing probability and a present-value mean."""
    return _answer(
        "mean",
        {
            "mean": _MEAN,
            "missing_probabilities": _MISSING,
            "present_mean": _PRESENT_MEAN,
        }
        | outputs,
    )


def test_a_mean_answer_reads_the_missing_probability_and_the_present_mean() -> None:
    """The ordinary mean is undefined where the cell may be missing; the present mean is not."""
    result = ForecastResponse.from_payload(
        _mean_answer(), request_payload=_request("mean")
    )

    assert isinstance(result, MeanForecastResult)
    np.testing.assert_array_equal(result.mean, [[10.4, np.nan], [10.9, np.nan]])
    assert result.missing_probabilities is not None
    np.testing.assert_array_equal(
        result.missing_probabilities, [[np.nan, 0.375], [np.nan, np.nan]]
    )
    assert result.present_mean is not None
    np.testing.assert_array_equal(
        result.present_mean, [[np.nan, 35.5], [np.nan, np.nan]]
    )
    assert result.present_quantiles is None
    assert not result.missing_probabilities.flags.writeable
    assert result.outputs.present_mean is result.present_mean
    assert result.outputs.missing_probabilities is result.missing_probabilities


def test_a_quantile_answer_reads_the_present_quantiles() -> None:
    """Present-value quantiles keep the levels and the layout of the requested ones."""
    surfaces = [
        {"quantile": level, "values": [[10.4, None], [value, None]]}
        for level, value in zip(_LEVELS, (9.0, 12.5), strict=True)
    ]
    present = [
        {"quantile": level, "values": [[None, value], [None, None]]}
        for level, value in zip(_LEVELS, (27.5, 39.5), strict=True)
    ]
    result = ForecastResponse.from_payload(
        _answer(
            "quantiles",
            {
                "quantiles": surfaces,
                "missing_probabilities": _MISSING,
                "present_quantiles": present,
            },
        ),
        request_payload=_request("quantiles", quantiles=_LEVELS),
    )

    assert isinstance(result, QuantileForecastResult)
    assert result.present_mean is None
    assert result.present_quantiles is not None
    assert [entry.quantile for entry in result.present_quantiles] == _LEVELS
    np.testing.assert_array_equal(
        result.present_quantiles[1].values, [[np.nan, 39.5], [np.nan, np.nan]]
    )


def test_a_sample_answer_keeps_missing_draws_beside_their_probability() -> None:
    """Samples carry the missing state themselves, so no present summary comes with them."""
    samples = [[[10.4, None], [11.0, 30.0]], [[10.4, 36.0], [10.5, None]]]
    result = ForecastResponse.from_payload(
        _answer("samples", {"samples": samples, "missing_probabilities": _MISSING}),
        request_payload=_request("samples"),
    )

    assert isinstance(result, SampleForecastResult)
    assert np.isnan(result.samples[0, 0, 1])
    assert result.missing_probabilities is not None
    assert result.missing_probabilities[0, 1] == 0.375
    assert result.present_mean is None and result.present_quantiles is None


def test_an_answer_without_nullable_cells_carries_none_of_the_fields() -> None:
    """The fields are optional: a service leaves them out when no covered cell is nullable."""
    result = ForecastResponse.from_payload(
        _answer("mean", {"mean": _MEAN}), request_payload=_request("mean")
    )

    assert result.missing_probabilities is None
    assert result.present_mean is None
    assert result.present_quantiles is None
    assert result.diagnostics.importance_estimator is None


@pytest.mark.parametrize(
    ("outputs", "message"),
    [
        (
            {"missing_probabilities": [[None, 1.5], [None, None]]},
            "probabilities in \\[0,1\\]",
        ),
        (
            {"missing_probabilities": [[0.25, 0.375], [None, None]]},
            "only for requested nullable cells",
        ),
        (
            {"present_mean": [[None, 35.5], [None, 36.0]]},
            "requires a missing probability in each answered cell",
        ),
        (
            {"present_quantiles": [{"quantile": 0.1, "values": _PRESENT_MEAN}]},
            "outputs.present_quantiles needs quantiles and missing_probabilities",
        ),
    ],
    ids=[
        "probability-above-one",
        "probability-in-a-column-not-nullable",
        "present-mean-without-a-probability",
        "present-quantiles-in-a-mean-answer",
    ],
)
def test_a_contradictory_missingness_block_is_refused(
    outputs: dict[str, Any], message: str
) -> None:
    """A present summary describes exactly the cells that carry a missing probability."""
    with pytest.raises(ValueError, match=message):
        ForecastResponse.from_payload(
            _mean_answer(**outputs), request_payload=_request("mean")
        )


def test_a_present_mean_needs_its_missing_probabilities() -> None:
    """Without the probabilities, nothing says which cells the present mean describes."""
    payload = _mean_answer()
    del payload["outputs"]["missing_probabilities"]

    with pytest.raises(ValueError, match="needs mean and missing_probabilities"):
        ForecastResponse.from_payload(payload, request_payload=_request("mean"))


def test_the_importance_estimator_reads_back_its_draws() -> None:
    """A sampled answer says how many draws it effectively rests on."""
    result = ForecastResponse.from_payload(
        _answer(
            "mean",
            {"mean": _MEAN},
            importance_estimator={"points": 16, "effective_sample_size": 15.75},
        ),
        request_payload=_request("mean"),
    )

    assert result.diagnostics.importance_estimator == IntervalEstimator(
        points=16, effective_sample_size=15.75
    )
    assert result.diagnostics.interval_estimator is None


_STAMP = "2026-06-05T12:34:56.123456+00:00"
_DUE = datetime(2026, 6, 5, 12, 34, 56, 123456, tzinfo=timezone.utc)


def _dated_request(return_mode: str) -> dict[str, Any]:
    """A condition request whose second column holds timestamps."""
    return _request(
        return_mode,
        columns=[
            {"name": "price", "modality": "numeric"},
            {
                "name": "demand",
                "modality": "time_value",
                "time_value_kind": "absolute_datetime",
            },
        ],
        conditions=[{**_PIN, "column": "demand", "value": _STAMP}],
    )


def test_a_datetime_column_is_answered_as_datetimes() -> None:
    """Numbers stay floats and timestamps become datetimes in one object array."""
    result = ForecastResponse.from_payload(
        _answer("mean", {"mean": [[26.5, _STAMP], [27.0, _STAMP]]}),
        request_payload=_dated_request("mean"),
    )

    assert isinstance(result, MeanForecastResult)
    assert result.mean.dtype == object
    assert not result.mean.flags.writeable
    assert result.mean[0, 0] == 26.5 and isinstance(result.mean[0, 0], float)
    assert result.mean[0, 1] == _DUE
    assert result.to_pandas_tidy()["value"].tolist() == [26.5, _DUE, 27.0, _DUE]


@pytest.mark.parametrize(
    ("mean", "message"),
    [
        ([[26.5, 1.5], [27.0, _STAMP]], "needs an ISO 8601 timestamp"),
        ([[_STAMP, _STAMP], [27.0, _STAMP]], "needs a finite number"),
        ([[26.5, None], [27.0, _STAMP]], "needs an ISO 8601 timestamp"),
    ],
    ids=["number-in-a-datetime-column", "timestamp-in-a-numeric-column", "null"],
)
def test_a_datetime_answer_keeps_each_column_to_its_kind(
    mean: Any, message: str
) -> None:
    """A timestamp belongs to the datetime column alone, and a number never does."""
    with pytest.raises(ValueError, match=message):
        ForecastResponse.from_payload(
            _answer("mean", {"mean": mean}), request_payload=_dated_request("mean")
        )


def _table_request(**fields: Any) -> dict[str, Any]:
    """A table condition: the flag is pinned in the first query row."""
    return {
        "schema_version": "v6",
        "model_version": _MODEL_VERSION,
        "query_mode": "condition",
        "return_mode": "mean",
        "time_index_mode": "unordered",
        "columns": [
            {"name": "price", "modality": "numeric", "nullable": True},
            {"name": "flag", "modality": "binary"},
        ],
        "history_rows": [{"price": 9.5, "flag": 0}, {"price": 10.0, "flag": 1}],
        "query_rows": [{"price": None, "flag": None}] * 2,
        "requested_cells": {"query_rows": {"price": [0, 1], "flag": [0, 1]}},
        "conditions": [
            {
                "column": "flag",
                "kind": "equality",
                "value": True,
                "query_time_indices": [0],
            }
        ],
        "n_samples": 2,
        "seed": 3,
        **fields,
    }


def _table_answer(**outputs: Any) -> dict[str, Any]:
    """The table answer to :func:`_table_request`."""
    answer = _answer(
        "mean",
        {
            "query_times": None,
            "requested_columns": ["price", "flag"],
            "rows": {"history_rows": [], "query_rows": [0, 1]},
            "mean": [[None, 1.0], [None, 0.5]],
            "missing_probabilities": [[0.375, None], [None, None]],
            "present_mean": [[9.75, None], [None, None]],
        }
        | outputs,
    )
    answer["diagnostics"]["history_rows"] = 2
    return answer


def test_a_table_condition_reads_back_plausibility_and_missingness() -> None:
    """A conditioned table carries what a conditioned forecast does."""
    result = TableResponse.from_payload(
        _table_answer(), request_payload=_table_request()
    )

    assert result.query_mode == "condition"
    assert result.plausibility is not None
    assert result.plausibility.equality_log_density == -0.95
    assert result.missing_probabilities is not None
    assert result.missing_probabilities[0, 0] == 0.375
    assert result.present_mean is not None
    assert result.present_mean[0, 0] == 9.75
    assert np.isnan(result.present_mean[1, 0])


def test_a_table_condition_without_plausibility_is_refused() -> None:
    """Every conditional answer says how plausible its premise is."""
    answer = _table_answer()
    answer["plausibility"] = None

    with pytest.raises(ValueError, match="plausibility"):
        TableResponse.from_payload(answer, request_payload=_table_request())


def test_a_table_missing_probability_outside_the_requested_cells_is_refused() -> None:
    """A probability describes a cell the request asked for."""
    request = _table_request(
        requested_cells={"query_rows": {"price": [0], "flag": [0, 1]}}
    )
    answer = _table_answer(
        mean=[[None, 1.0], [None, 0.5]],
        missing_probabilities=[[0.375, None], [0.25, None]],
    )

    with pytest.raises(ValueError, match="only for requested nullable cells"):
        TableResponse.from_payload(answer, request_payload=request)
