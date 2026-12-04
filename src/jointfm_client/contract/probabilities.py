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

"""Class probabilities: the answer of ``return_mode="probabilities"``.

A deployment that advertises the mode answers each cell of a ``binary``,
``categorical``, or ``ordinal`` column with a list: one probability per code
in ascending order and then, when the request declares the column
``nullable``, one for its missing state. A list sums to one. Every other
answered cell is ``null``: a numeric or ``time_value`` column lists no classes
and a ``count`` column unboundedly many.

A ``binary`` cell lists two codes. A ``categorical`` or ``ordinal`` cell lists
as many as the served model has classes or levels, which can exceed the
column's ``vocabulary_size`` or ``level_count``; the entries past those hold
the probability the model puts on codes the column does not declare.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Final, Self

import numpy as np

from jointfm_client.contract.values import (
    _require_mapping,
    _require_sequence,
    _require_string,
)
from jointfm_client.contract.vocabulary import CLASS_COLUMN_MODALITIES

# How far the probabilities of one cell may sum from one.
PROBABILITY_SUM_TOLERANCE: Final = 1e-6
# A class column lists at least this many codes.
MIN_CODE_COUNT: Final = 2
BINARY_CODE_COUNT: Final = 2


@dataclass(frozen=True, slots=True, eq=False)
class ClassProbabilities:
    """Parsed class probabilities of one answer.

    ``values`` is a read-only float64 array with axis order
    ``(row, column, class)``: per answer row and requested column, the
    probability of each listed class. Columns list different numbers of
    classes, so the class axis is as long as the longest list and ``values``
    holds NaN past the end of a shorter one and in every cell that lists no
    classes.

    ``class_counts`` holds, per requested column, how many entries its cells
    list, zero for a column that lists none. ``missing_state`` says per
    requested column whether the last of those entries is the probability of
    the column's missing state instead of a code, which holds for a column the
    request declares ``nullable``.

    ``columns`` names the requested columns, and indexing by one of them, as
    in ``probabilities["segment"]``, returns that column's read-only
    ``(row, class)`` array without the padding. ``class_labels`` maps each
    column that lists classes to one label per entry of its list: the label
    the request's ``mapping`` gives the code, the code itself where the
    mapping names none, as for a class the column does not declare, and
    ``None`` for the missing state.
    """

    values: np.ndarray
    columns: tuple[str, ...]
    class_counts: tuple[int, ...]
    missing_state: tuple[bool, ...]
    class_labels: Mapping[str, tuple[Any, ...]]

    @property
    def listed_cells(self) -> np.ndarray:
        """Return a boolean ``(row, column)`` array, true where a cell lists classes."""
        return ~np.isnan(self.values[:, :, 0])

    def __getitem__(self, column: str) -> np.ndarray:
        """Return the read-only ``(row, class)`` probabilities of one requested column.

        A row whose cell lists no classes, as a table row that did not request
        the cell, holds NaN.

        Raises:
            KeyError: for a column that is not requested or lists no classes.
        """
        if column not in self.class_labels:
            raise KeyError(
                f"{column!r} lists no classes; columns that do: "
                f"{list(self.class_labels)}"
            )
        index = self.columns.index(column)
        return self.values[:, index, : self.class_counts[index]]

    @classmethod
    def from_payload(
        cls,
        value: Any,
        *,
        columns: Sequence[str],
        field: str = "outputs.probabilities",
        expected_row_count: int | None = None,
        nullable: Sequence[bool] = (),
        mappings: Mapping[str, Mapping[Any, int]] | None = None,
    ) -> Self:
        """Parse one ``outputs.probabilities`` block, indexed ``[row][column]``.

        ``columns`` names the requested columns in answer order. ``nullable``
        holds one flag per requested column, true where the request declares
        the column nullable, so its lists end with the missing state; empty
        reads every column as not nullable. ``mappings`` holds, per column
        name, the request's mapping from label to code, which
        ``class_labels`` inverts.

        Raises:
            ValueError: for a ragged block, a size other than the expected
                one, cells of one column that list different numbers of
                classes, a list shorter than a class column's, a probability
                outside ``[0, 1]``, or a list that does not sum to one.
        """
        rows = [
            _require_sequence(row, field=f"{field}[{row_index}]", allow_empty=True)
            for row_index, row in enumerate(_require_sequence(value, field=field))
        ]
        if expected_row_count is not None and len(rows) != expected_row_count:
            raise ValueError(
                f"{field} length mismatch: expected {expected_row_count} rows, "
                f"got {len(rows)}"
            )
        column_count = len(columns)
        for row_index, row in enumerate(rows):
            if len(row) != column_count:
                raise ValueError(
                    f"{field}[{row_index}] length mismatch: expected "
                    f"{column_count} columns, got {len(row)}"
                )
        nullable_flags = tuple(nullable) if nullable else (False,) * column_count
        if len(nullable_flags) != column_count:
            raise ValueError(
                f"nullable must hold one flag per requested column: expected "
                f"{column_count}, got {len(nullable_flags)}"
            )

        cells: dict[tuple[int, int], list[float]] = {}
        class_counts = [0] * column_count
        for row_index, row in enumerate(rows):
            for column_index, cell in enumerate(row):
                if cell is None:
                    continue
                cell_field = f"{field}[{row_index}][{column_index}]"
                listed = _require_cell_probabilities(cell, field=cell_field)
                minimum = MIN_CODE_COUNT + int(nullable_flags[column_index])
                if len(listed) < minimum:
                    raise ValueError(
                        f"{cell_field} must list at least {minimum} "
                        f"probabilities; got {len(listed)}"
                    )
                known = class_counts[column_index]
                if known not in (0, len(listed)):
                    raise ValueError(
                        f"{cell_field} lists {len(listed)} probabilities, but "
                        f"another cell of its column lists {known}"
                    )
                class_counts[column_index] = len(listed)
                cells[row_index, column_index] = listed

        values = np.full(
            (len(rows), column_count, max(class_counts, default=0) or 1), np.nan
        )
        for (row_index, column_index), listed in cells.items():
            values[row_index, column_index, : len(listed)] = listed
        values.flags.writeable = False
        missing_state = tuple(
            flag and count > 0
            for flag, count in zip(nullable_flags, class_counts, strict=True)
        )
        return cls(
            values=values,
            columns=tuple(columns),
            class_counts=tuple(class_counts),
            missing_state=missing_state,
            class_labels={
                name: _class_labels(
                    count, has_missing_state, (mappings or {}).get(name)
                )
                for name, count, has_missing_state in zip(
                    columns, class_counts, missing_state, strict=True
                )
                if count > 0
            },
        )


def _class_labels(
    count: int, has_missing_state: bool, mapping: Mapping[Any, int] | None
) -> tuple[Any, ...]:
    """Return one label per entry of a column's list of ``count`` probabilities."""
    labels_by_code = {code: label for label, code in (mapping or {}).items()}
    code_count = count - int(has_missing_state)
    labels = [labels_by_code.get(code, code) for code in range(code_count)]
    return (*labels, None) if has_missing_state else tuple(labels)


def _require_cell_probabilities(cell: Any, *, field: str) -> list[float]:
    """Return one cell's probabilities, each in ``[0, 1]`` and summing to one."""
    listed: list[float] = []
    for index, probability in enumerate(_require_sequence(cell, field=field)):
        if isinstance(probability, bool) or not isinstance(probability, (int, float)):
            raise ValueError(f"{field}[{index}] must be numeric")
        parsed = float(probability)
        if not 0.0 <= parsed <= 1.0:
            raise ValueError(f"{field}[{index}] must lie in [0, 1]; got {parsed}")
        listed.append(parsed)
    total = math.fsum(listed)
    if not math.isclose(total, 1.0, abs_tol=PROBABILITY_SUM_TOLERANCE):
        raise ValueError(f"{field} must sum to one; got {total}")
    return listed


@dataclass(frozen=True, slots=True)
class _ClassColumns:
    """What a request declares about the class lists of its requested columns.

    One entry per requested column, in answer order: whether its cells list
    classes, whether it is binary, and whether it is nullable.
    """

    listed: tuple[bool, ...]
    binary: tuple[bool, ...]
    nullable: tuple[bool, ...]
    mappings: Mapping[str, Mapping[Any, int]]

    @classmethod
    def from_request(
        cls, request_payload: Mapping[str, Any], requested_columns: Sequence[str]
    ) -> Self:
        """Read the declarations of ``requested_columns`` from a request payload."""
        declared: dict[str, Mapping[str, Any]] = {}
        for index, column in enumerate(
            _require_sequence(
                request_payload.get("columns"), field="request_payload.columns"
            )
        ):
            field = f"request_payload.columns[{index}]"
            mapping = _require_mapping(column, field=field)
            declared[_require_string(mapping.get("name"), field=f"{field}.name")] = (
                mapping
            )
        undeclared = [name for name in requested_columns if name not in declared]
        if undeclared:
            raise ValueError(
                f"requested columns {undeclared!r} are not declared in the request"
            )
        columns = [declared[name] for name in requested_columns]
        return cls(
            listed=tuple(
                column.get("modality") in CLASS_COLUMN_MODALITIES for column in columns
            ),
            binary=tuple(column.get("modality") == "binary" for column in columns),
            nullable=tuple(column.get("nullable") is True for column in columns),
            mappings={
                name: _require_mapping(
                    column["mapping"], field=f"request_payload.columns.{name}.mapping"
                )
                for name, column in zip(requested_columns, columns, strict=True)
                if column.get("mapping") is not None
            },
        )


def _check_class_cells(
    probabilities: ClassProbabilities,
    *,
    field: str,
    expected: np.ndarray,
    binary: Sequence[bool],
) -> None:
    """Require a list in exactly the ``expected`` cells and two codes per binary cell.

    ``expected`` is a boolean ``(row, column)`` array, true at each answered
    cell of a class column.
    """
    listed = probabilities.listed_cells
    for wrong, problem in (
        (listed & ~expected, "lists classes in a cell that holds none"),
        (~listed & expected, "is null in a requested cell of a class column"),
    ):
        if wrong.any():
            index = "".join(f"[{int(i)}]" for i in np.argwhere(wrong)[0])
            raise ValueError(f"{field}{index} {problem}")
    for column_index, is_binary in enumerate(binary):
        count = probabilities.class_counts[column_index]
        codes = count - int(probabilities.missing_state[column_index])
        if is_binary and count > 0 and codes != BINARY_CODE_COUNT:
            raise ValueError(
                f"{field} lists {codes} codes in binary column {column_index}; "
                f"expected {BINARY_CODE_COUNT}"
            )


def _class_tidy_columns(
    pandas_module: Any,
    probabilities: ClassProbabilities,
    requested_columns: Sequence[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the tidy columns of every listed probability, in ``(row, column, class)`` order.

    The first item holds each probability's answer-row position, which the
    caller labels; the second the ``requested_column``, ``class``,
    ``missing_state``, and ``value`` columns. ``class`` is the position in the
    cell's list, a code except where ``missing_state`` is true.
    """
    row_positions, column_positions, class_positions = np.nonzero(
        ~np.isnan(probabilities.values)
    )
    last_entry = np.asarray(probabilities.class_counts)[column_positions] - 1
    has_missing_state = np.asarray(probabilities.missing_state, dtype=bool)
    return row_positions, {
        "requested_column": pandas_module.Series(list(requested_columns))
        .take(column_positions)
        .reset_index(drop=True),
        "class": class_positions,
        "missing_state": has_missing_state[column_positions]
        & (class_positions == last_entry),
        "value": probabilities.values[row_positions, column_positions, class_positions],
    }
