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

"""Historical completion: cells of an ordered request's own history rows.

A completion asks an ordered request (``ordinal``, ``continuous_float``, or
``absolute_datetime``) for cells inside its history instead of rows after it,
such as the readings a sensor dropped. ``requested_cells`` maps a declared
column name to the 0-based indices of the history rows whose cell in that
column is requested, such as ``{"temperature": [3, 4, 9]}``. Each requested
cell holds ``None``, except under ``return_mode="log_prob"``, which scores the
value it holds. The request adds no rows, so it has no ``query_times``,
``requested_columns``, or ``query_rows``.

The model reads every other observed cell, before and after each requested
cell, so a completion interpolates instead of extrapolating. The answer has a
table's layout and parses into the table result classes: ``rows`` names the
history rows that carry a requested cell, and every cell the request did not
ask for is NaN.

A deployment answers completions when its health metadata lists
``COMPLETE_QUERY_MODE`` in ``supported_query_modes``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias

import numpy as np

from jointfm_client.adapters import (
    ColumnBounds,
    ColumnMapping,
    _require_pandas,
    dataframe_to_history_rows,
    infer_column_specs_from_dataframe,
)
from jointfm_client.configuration import DEFAULT_FORECAST_SCHEMA_VERSION
from jointfm_client.contract import (
    CLASS_PROBABILITIES_RETURN_MODE,
    COMPLETE_QUERY_MODE,
    DEFAULT_CALENDAR_ID,
    SCHEMA_VERSION,
    ColumnRepresentation,
    ColumnRole,
    ColumnSpec,
    DataFrameSchema,
    ForecastRequestMetadata,
    HistoryMissingCells,
    ReturnMode,
    TimeIndexMode,
    TimeValueKind,
    apply_representations,
    history_missing_cells_from_rows,
    resolve_history_missing_cells,
)
from jointfm_client.contract.request import (
    _require_class_column,
    _require_quantiles,
    _require_scored_value,
    _serialize_rows,
    _validate_history_declared_columns,
)
from jointfm_client.contract.values import (
    _optional_int,
    _optional_positive_int,
    _require_mapping,
    _require_sequence,
)
from jointfm_client.tables import COMPLETION_ROW_LISTS, _requested_cell_masks

CompletionCells: TypeAlias = Mapping[str, Sequence[int]]


def _completion_mask(
    requested_cells: CompletionCells,
    *,
    column_names: Sequence[str],
    row_count: int,
) -> np.ndarray:
    """Parse ``requested_cells`` into a boolean ``(history row, column)`` mask.

    Raises:
        ValueError: as ``requested_cells`` of a table does, for an undeclared
            column, a bad index list, or no requested cell at all.
    """
    (part,) = COMPLETION_ROW_LISTS
    return _requested_cell_masks(
        {part: requested_cells},
        column_names=column_names,
        row_counts={part: row_count},
    )[part]


@dataclass(frozen=True, slots=True)
class CompletionRequest:
    """Validated completion request that can build a `/predict` payload.

    ``schema`` declares the columns and the time axis as a forecast's does;
    ``history_rows`` holds every row, each with every declared column and the
    time column; ``requested_cells`` names the cells to complete, as the
    module docstring describes; ``history_missing_cells`` marks the cells
    whose value was never recorded and that the request does not ask for.
    """

    metadata: ForecastRequestMetadata
    schema: DataFrameSchema
    history_rows: Sequence[Mapping[str, Any]]
    requested_cells: CompletionCells
    history_missing_cells: HistoryMissingCells | None = None
    n_samples: int | None = None
    quantiles: Sequence[float | int] | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        """Validate the rows, the requested and missing cells, and the sampling controls.

        The deployment refuses all of this too; the point of repeating it is
        that a caller learns which cell is wrong without a round trip.
        """
        if not isinstance(self.metadata, ForecastRequestMetadata):
            raise ValueError("metadata must be a ForecastRequestMetadata")
        if self.metadata.query_mode != COMPLETE_QUERY_MODE:
            raise ValueError(
                f"a completion's query_mode is {COMPLETE_QUERY_MODE!r}; got "
                f"{self.metadata.query_mode!r}"
            )
        if not isinstance(self.schema, DataFrameSchema):
            raise ValueError("schema must be a DataFrameSchema")
        rows = _require_sequence(self.history_rows, field="history_rows")
        for index, row in enumerate(rows):
            _require_mapping(row, field=f"history_rows[{index}]")
        _validate_history_declared_columns(rows, self.schema)
        names = [column.name for column in self.schema.columns]
        mask = _completion_mask(
            self.requested_cells, column_names=names, row_count=len(rows)
        )
        resolve_history_missing_cells(
            self.history_missing_cells,
            columns=self.schema.columns,
            history_rows=rows,
            requested=mask,
        )
        scoring = self.metadata.return_mode == "log_prob"
        for row_index, column_index in np.argwhere(mask):
            value = rows[row_index].get(names[column_index])
            field = f"history_rows[{row_index}].{names[column_index]}"
            if scoring:
                _require_scored_value(value, field=field)
            elif value is not None:
                raise ValueError(
                    f"{field} is a requested cell, so it holds None unless "
                    "return_mode='log_prob' scores its value"
                )
        _optional_positive_int(self.n_samples, field="n_samples")
        _optional_int(self.seed, field="seed")
        if self.metadata.return_mode == "quantiles":
            _require_quantiles(self.quantiles)
        elif self.quantiles is not None:
            raise ValueError(
                "quantiles may be provided only when return_mode='quantiles'"
            )
        if self.metadata.return_mode == CLASS_PROBABILITIES_RETURN_MODE:
            _require_class_column(
                self.schema.columns,
                [names[index] for index in np.flatnonzero(mask.any(axis=0))],
            )

    def to_payload(self) -> dict[str, Any]:
        """Return a JSON-compatible completion request without mutating inputs.

        ``requested_cells`` is written under ``history_rows`` in declared
        column order with ascending indices.
        """
        names = [column.name for column in self.schema.columns]
        mask = _completion_mask(
            self.requested_cells, column_names=names, row_count=len(self.history_rows)
        )
        payload = self.metadata.to_payload()
        payload.update(self.schema.to_payload())
        payload["history_rows"] = _serialize_rows(
            self.history_rows, field="history_rows"
        )
        (part,) = COMPLETION_ROW_LISTS
        payload["requested_cells"] = {
            part: {
                name: np.flatnonzero(mask[:, column_index]).tolist()
                for column_index, name in enumerate(names)
                if mask[:, column_index].any()
            }
        }
        missing_cells = resolve_history_missing_cells(
            self.history_missing_cells,
            columns=self.schema.columns,
            history_rows=self.history_rows,
            requested=mask,
        )
        if missing_cells is not None:
            payload["history_missing_cells"] = missing_cells
        if self.n_samples is not None:
            payload["n_samples"] = self.n_samples
        if self.quantiles is not None:
            payload["quantiles"] = _require_quantiles(self.quantiles)
        if self.seed is not None:
            payload["seed"] = self.seed
        return payload


def build_completion_payload(
    *,
    model_version: str,
    schema: DataFrameSchema,
    history_rows: Sequence[Mapping[str, Any]],
    requested_cells: CompletionCells,
    return_mode: ReturnMode = "mean",
    history_missing_cells: HistoryMissingCells | None = None,
    n_samples: int | None = None,
    quantiles: Sequence[float | int] | None = None,
    seed: int | None = None,
    schema_version: str = SCHEMA_VERSION,
) -> dict[str, Any]:
    """Build a validated JSON-compatible completion request payload."""
    return CompletionRequest(
        metadata=ForecastRequestMetadata(
            model_version=model_version,
            schema_version=schema_version,
            query_mode=COMPLETE_QUERY_MODE,
            return_mode=return_mode,
        ),
        schema=schema,
        history_rows=history_rows,
        requested_cells=requested_cells,
        history_missing_cells=history_missing_cells,
        n_samples=n_samples,
        quantiles=quantiles,
        seed=seed,
    ).to_payload()


def build_completion_payload_from_dataframe(
    frame: Any,
    *,
    model_version: str,
    requested_cells: CompletionCells,
    time_index_mode: TimeIndexMode,
    time_column: str | None = None,
    columns: Sequence[ColumnSpec] | None = None,
    return_mode: ReturnMode = "mean",
    n_samples: int | None = None,
    quantiles: Sequence[float | int] | None = None,
    seed: int | None = None,
    schema_version: str = DEFAULT_FORECAST_SCHEMA_VERSION,
    use_local_normalized_time: bool = False,
    calendar_id: str = DEFAULT_CALENDAR_ID,
    timezone: str | None = None,
    target_columns: Sequence[str] | None = None,
    feature_columns: Sequence[str] | None = None,
    known_dynamic_columns: Sequence[str] | None = None,
    past_dynamic_columns: Sequence[str] | None = None,
    static_columns: Sequence[str] | None = None,
    column_roles: Mapping[str, ColumnRole] | None = None,
    categorical_columns: Sequence[str] | None = None,
    categorical_mappings: ColumnMapping | None = None,
    ordinal_columns: Sequence[str] | None = None,
    ordinal_mappings: ColumnMapping | None = None,
    count_columns: Sequence[str] | None = None,
    time_value_columns: Sequence[str] | Mapping[str, TimeValueKind] | None = None,
    nullable_columns: Sequence[str] | None = None,
    bounds: ColumnBounds | None = None,
    representations: Mapping[str, ColumnRepresentation] | None = None,
) -> dict[str, Any]:
    """Build a validated completion payload from a pandas ``DataFrame``.

    ``requested_cells`` indexes ``frame`` by row position, not by index
    label. A requested cell is left missing in ``frame``, except under
    ``return_mode="log_prob"``, which scores the value it holds. Any other
    missing cell is the observed missing state of a nullable column and a
    missing history cell (``history_missing_cells``) of any other column.
    Without ``columns`` the column descriptors are inferred as a forecast's
    are; ``representations`` sets the representation hint of numeric columns.
    """
    pandas_module = _require_pandas()
    if not isinstance(frame, pandas_module.DataFrame):
        raise ValueError("frame must be a pandas DataFrame")
    column_specs = (
        infer_column_specs_from_dataframe(
            frame,
            time_column=time_column,
            target_columns=target_columns,
            feature_columns=feature_columns,
            known_dynamic_columns=known_dynamic_columns,
            past_dynamic_columns=past_dynamic_columns,
            static_columns=static_columns,
            column_roles=column_roles,
            categorical_columns=categorical_columns,
            categorical_mappings=categorical_mappings,
            ordinal_columns=ordinal_columns,
            ordinal_mappings=ordinal_mappings,
            count_columns=count_columns,
            time_value_columns=time_value_columns,
            nullable_columns=nullable_columns,
            bounds=bounds,
        )
        if columns is None
        else tuple(columns)
    )
    schema = DataFrameSchema(
        columns=apply_representations(column_specs, representations),
        time_index_mode=time_index_mode,
        time_column=time_column,
        use_local_normalized_time=use_local_normalized_time,
        calendar_id=calendar_id,
        timezone=timezone,
    )
    history_rows = dataframe_to_history_rows(frame, schema, unknown_allowed=True)
    mask = _completion_mask(
        requested_cells,
        column_names=[column.name for column in schema.columns],
        row_count=len(history_rows),
    )
    return build_completion_payload(
        model_version=model_version,
        schema=schema,
        history_rows=history_rows,
        requested_cells=requested_cells,
        return_mode=return_mode,
        history_missing_cells=history_missing_cells_from_rows(
            history_rows, columns=schema.columns, requested=mask
        ),
        n_samples=n_samples,
        quantiles=quantiles,
        seed=seed,
        schema_version=schema_version,
    )


__all__ = [
    "CompletionCells",
    "CompletionRequest",
    "build_completion_payload",
    "build_completion_payload_from_dataframe",
]
