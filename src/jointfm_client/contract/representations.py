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

"""The representation hint: what a numeric column holds, a level or a change.

A JointFM 2 deployment that lists ``REPRESENTATION_TRAIT`` among its
``supported_metadata_traits`` reads, per numeric column, whether the column
holds a level (a price), its logarithm, or one step's change (a simple
return, a log return, or a difference). A column sent without the hint is
read as a level, so a column of returns sent unmarked is read as a level that
happens to hover around zero. The hint travels as the column's
``traits[REPRESENTATION_TRAIT]``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from jointfm_client.contract.request import ColumnSpec
from jointfm_client.contract.values import _require_mapping, _require_member
from jointfm_client.contract.vocabulary import (
    COLUMN_REPRESENTATIONS,
    REPRESENTATION_MODALITY,
    REPRESENTATION_TRAIT,
    ColumnRepresentation,
)


def apply_representations(
    columns: Sequence[ColumnSpec],
    representations: Mapping[str, ColumnRepresentation] | None,
) -> tuple[ColumnSpec, ...]:
    """Return ``columns`` with each named column's representation hint set.

    Raises:
        ValueError: on an undeclared column, a form outside
            ``COLUMN_REPRESENTATIONS``, a column that is not numeric, or a
            column whose ``traits`` already name another representation.
    """
    if representations is None:
        return tuple(columns)
    forms = _require_mapping(representations, field="representations")
    names = [column.name for column in columns]
    undeclared = sorted(set(map(str, forms)) - set(names))
    if undeclared:
        raise ValueError(f"representations names undeclared columns {undeclared}")
    hinted: list[ColumnSpec] = []
    for column in columns:
        if column.name not in forms:
            hinted.append(column)
            continue
        form = _require_member(
            forms[column.name],
            field=f"representations.{column.name}",
            supported_values=COLUMN_REPRESENTATIONS,
        )
        if column.modality != REPRESENTATION_MODALITY:
            raise ValueError(
                f"representations.{column.name}: the hint describes "
                f"{REPRESENTATION_MODALITY!r} columns, and this column is "
                f"{column.modality!r}"
            )
        traits = dict(column.traits or {})
        if traits.get(REPRESENTATION_TRAIT, form) != form:
            raise ValueError(
                f"representations.{column.name} is {form!r}, but the column's "
                f"traits already name {traits[REPRESENTATION_TRAIT]!r}"
            )
        traits[REPRESENTATION_TRAIT] = form
        hinted.append(replace(column, traits=traits))
    return tuple(hinted)


__all__ = ["apply_representations"]
