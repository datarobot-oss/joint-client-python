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

"""Missing history cells: values that exist but were never recorded.

``history_missing_cells`` maps a declared column name to the 0-based indices
of the ``history_rows`` whose value in that column is missing, such as
``{"monthly_sales": [0, 1, 2, 4]}``. A marked cell holds ``null``, and the
model neither reads nor predicts it. This differs from ``null`` in a column
declared ``nullable``, which is an observed state the model reads, such as
"no promotion ran". A JointFM 2 deployment reads the field; a JointFM 1
deployment refuses it and every ``null`` in a history.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TypeAlias

import numpy as np

from jointfm_client.contract.values import _require_mapping, _require_sequence

HistoryMissingCells: TypeAlias = Mapping[str, Sequence[int]]


def resolve_history_missing_cells(
    missing_cells: HistoryMissingCells | None,
    *,
    columns: Sequence[Any],
    history_rows: Sequence[Mapping[str, Any]],
    requested: np.ndarray | None = None,
) -> dict[str, list[int]] | None:
    """Validate ``missing_cells`` against the history and return it in wire form.

    ``columns`` are the request's ``ColumnSpec`` objects. ``requested`` is a
    boolean ``(history row, column)`` mask of the history cells a table or a
    completion asks for, which hold ``null`` too. The wire form lists the
    columns in declared order with ascending indices and leaves out the field
    when nothing is marked.

    Raises:
        ValueError: on an undeclared column, an empty, repeated, or
            out-of-range index list, a marked cell that holds a value or is
            requested, and a ``null`` in a column not declared nullable that is
            neither marked nor requested, which the deployment would refuse.
    """
    names = [column.name for column in columns]
    row_count = len(history_rows)
    marked = np.zeros((row_count, len(names)), dtype=bool)
    if missing_cells is not None:
        for column, raw_indices in _require_mapping(
            missing_cells, field="history_missing_cells"
        ).items():
            field = f"history_missing_cells.{column}"
            if column not in names:
                raise ValueError(f"{field} names an undeclared column")
            indices = _require_sequence(raw_indices, field=field)
            for index in indices:
                if isinstance(index, bool) or not isinstance(index, int):
                    raise ValueError(f"{field} must hold integer row indices")
                if not 0 <= index < row_count:
                    raise ValueError(
                        f"{field} index {index} lies outside the {row_count} "
                        "history rows"
                    )
            if len(set(indices)) != len(indices):
                raise ValueError(f"{field} must not repeat a row index")
            marked[list(indices), names.index(column)] = True
    if requested is not None:
        overlap = np.argwhere(marked & requested)
        if overlap.size:
            row, column_index = (int(value) for value in overlap[0])
            raise ValueError(
                f"history_rows[{row}].{names[column_index]} is both requested and "
                "marked missing; a missing cell is neither read nor predicted"
            )
    accounted = marked if requested is None else marked | requested
    for row_index, row in enumerate(history_rows):
        for column_index, column in enumerate(columns):
            is_null = row.get(column.name) is None
            field = f"history_rows[{row_index}].{column.name}"
            if marked[row_index, column_index] and not is_null:
                raise ValueError(
                    f"{field} is marked missing in history_missing_cells, so it "
                    "must hold None"
                )
            if (
                is_null
                and not column.nullable
                and not accounted[row_index, column_index]
            ):
                raise ValueError(
                    f"{field} is None in a column not declared nullable; mark it "
                    "in history_missing_cells when its value was not recorded, or "
                    "declare the column nullable when None is a state of its own"
                )
    if not marked.any():
        return None
    return {
        name: np.flatnonzero(marked[:, column_index]).tolist()
        for column_index, name in enumerate(names)
        if marked[:, column_index].any()
    }


def history_missing_cells_from_rows(
    history_rows: Sequence[Mapping[str, Any]],
    *,
    columns: Sequence[Any],
    requested: np.ndarray | None = None,
) -> dict[str, list[int]] | None:
    """Mark every ``None`` of a column not declared nullable as a missing cell.

    This is how a ``DataFrame`` gap reaches the wire: NaN in a nullable
    column is that column's observed missing state, NaN anywhere else a value
    that was not recorded. ``requested`` cells hold ``None`` because the
    request asks for them, so they are not marked.
    """
    marks: dict[str, list[int]] = {}
    for column_index, column in enumerate(columns):
        if column.nullable:
            continue
        rows = [
            row_index
            for row_index, row in enumerate(history_rows)
            if row.get(column.name) is None
            and (requested is None or not requested[row_index, column_index])
        ]
        if rows:
            marks[column.name] = rows
    return marks or None


__all__ = [
    "HistoryMissingCells",
    "history_missing_cells_from_rows",
    "resolve_history_missing_cells",
]
