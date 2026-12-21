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

"""Public synchronous client shape for JointFM."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from itertools import accumulate
from pathlib import Path
import re
from typing import Any, Final, Self, cast
from urllib.parse import urlparse

import numpy as np

from jointfm_client.adapters import (
    ColumnMapping,
    build_forecast_payload_from_dataframe,
    dataframe_to_history_rows,
)
from jointfm_client.configuration import (
    DATAROBOT_REQUEST_ID_HEADERS,
    DEFAULT_CONFIG_PATH,
    DEFAULT_RESPONSE_BODY_EXCERPT_CHARACTERS,
    JointFMConfig,
    load_configuration,
)
from jointfm_client.contract import (
    Condition,
    DEFAULT_CALENDAR_ID,
    HEALTH_REQUEST_TYPE,
    SCHEMA_VERSION,
    ColumnRepresentation,
    ColumnRole,
    ColumnSpec,
    DataFrameSchema,
    HealthMetadata,
    HistoryMissingCells,
    ReturnMode,
    TimeIndexMode,
    TimeValueKind,
    apply_representations,
    build_forecast_payload,
    require_class_probability_support,
    require_completion_support,
    require_known_future_value_support,
    require_missing_cell_support,
    require_condition_support,
    require_metadata_trait_support,
    validate_service_metadata,
)
from jointfm_client.exceptions import (
    JointFMCapacityError,
    JointFMConfigurationError,
    JointFMHTTPStatusError,
    JointFMServiceError,
    UnsupportedModelVersionError,
)
from jointfm_client.feature_importance import (
    DEFAULT_IMPORTANCE_REPEATS,
    average_importance_entries,
    feature_importance_entry,
    permutation_seed,
    permute_history_column,
)
from jointfm_client.contract import (
    CLASS_PROBABILITIES_RETURN_MODE,
    ClassProbabilityForecastResult,
    ForecastDiagnostics,
    ForecastResponse,
    LogProbResult,
    MeanForecastResult,
    QuantileForecastResult,
    SampleForecastResult,
)
from jointfm_client.pool import HealthInstances, InstanceHealth, JointFMInstancePool
from jointfm_client.completion import (
    CompletionCells,
    build_completion_payload,
    build_completion_payload_from_dataframe,
)
from jointfm_client.tables import (
    RequestedCells,
    TableResponse,
    build_table_payload,
    build_table_payload_from_dataframe,
    require_table_support,
)
from jointfm_client.settings import (
    JointFMSettings,
    build_hosted_deployment_url,
    build_local_health_url,
    load_settings,
    validate_jointfm_model_version,
)
from jointfm_client.transport import (
    JSONTransport,
    JointFMHTTPTransport,
    JointFMRetryConfig,
    JointFMTimeoutConfig,
    encode_json_body,
)

_SAMPLE_CAP_ERROR_PATTERN = re.compile(
    r"n_samples exceeds the configured container cap:\s*"
    r"requested\s+(?P<requested>[0-9]+),\s*max\s+(?P<cap>[0-9]+)"
)
# The request lists a size refusal names, each with its label in the message.
_REQUEST_SHAPE_LISTS: Final[tuple[tuple[str, str], ...]] = (
    ("columns", "columns"),
    ("history_rows", "history rows"),
    ("query_times", "query times"),
    ("query_rows", "query rows"),
)


@dataclass(frozen=True, slots=True)
class _ProbedHealth:
    """Consensus health metadata and per-deployment probe outcomes."""

    metadata: HealthMetadata
    instances: tuple[InstanceHealth, ...]


class JointFMClient:
    """Synchronous entrypoint for low-level predictions and forecast helpers."""

    def __init__(
        self,
        *,
        settings: JointFMSettings | None = None,
        health_url: str | None = None,
        predict_url: str | None = None,
        transport: JSONTransport | None = None,
        timeout: JointFMTimeoutConfig = JointFMTimeoutConfig(),
        retry_config: JointFMRetryConfig = JointFMRetryConfig(),
        response_body_excerpt_characters: int = DEFAULT_RESPONSE_BODY_EXCERPT_CHARACTERS,
        datarobot_request_id_headers: Sequence[str] = DATAROBOT_REQUEST_ID_HEADERS,
    ) -> None:
        self.settings = settings
        self.health_url = _configured_url(
            "health_url",
            configured_url=None if settings is None else settings.health_url,
            explicit_url=health_url,
        )
        self.predict_url = _configured_url(
            "predict_url",
            configured_url=None if settings is None else settings.predict_url,
            explicit_url=predict_url,
        )
        self._transport = transport
        self._injected_transport = transport
        self._timeout = timeout
        self._retry_config = retry_config
        self._response_body_excerpt_characters = response_body_excerpt_characters
        self._datarobot_request_id_headers = datarobot_request_id_headers
        self._probed_health: _ProbedHealth | None = None
        self._sample_batch_cap: int | None = None
        self._pool: JointFMInstancePool | None = None

    @classmethod
    def from_env(
        cls,
        *,
        env: Mapping[str, str] | None = None,
        dotenv_path: str | Path | None = ".env",
        config_path: str | Path | None = DEFAULT_CONFIG_PATH,
        config: JointFMConfig | Mapping[str, Any] | None = None,
        timeout: JointFMTimeoutConfig | None = None,
        retry_config: JointFMRetryConfig | None = None,
        response_body_excerpt_characters: int | None = None,
        datarobot_request_id_headers: Sequence[str] | None = None,
    ) -> Self:
        """Create a client from environment variables and an optional `.env` file."""
        jointfm_config = load_configuration(config_path=config_path, overrides=config)
        return cls(
            settings=load_settings(
                env=env,
                dotenv_path=dotenv_path,
                config_path=None,
                config=jointfm_config,
            ),
            timeout=_resolve_timeout_config(timeout, jointfm_config),
            retry_config=_resolve_retry_config(retry_config, jointfm_config),
            response_body_excerpt_characters=_resolve_response_body_excerpt_characters(
                response_body_excerpt_characters,
                jointfm_config,
            ),
            datarobot_request_id_headers=_resolve_datarobot_request_id_headers(
                datarobot_request_id_headers,
                jointfm_config,
            ),
        )

    @property
    def timeout(self) -> JointFMTimeoutConfig:
        """Return the connect and read timeouts applied to every request."""
        return self._timeout

    @property
    def retry_config(self) -> JointFMRetryConfig:
        """Return the retry policy of the single-endpoint transport."""
        return self._retry_config

    def health(self, *, cache: bool = False, refresh: bool = False) -> HealthMetadata:
        """Return service metadata from the configured JointFM endpoint.

        A single local service (``JOINTFM_LOCAL_BASE_URL``) is probed on the
        container's ``GET /healthz`` route directly. Hosted DataRobot deployments
        POST ``{"request_type": "health"}`` to ``predict_url`` because DataRobot's
        deployment gateway only proxies the unstructured prediction route; the
        container short-circuits that body before any schema or model version
        validation and returns the same typed health payload.

        When a pool is configured (``JOINTFM_DEPLOYMENT_IDS`` or
        ``JOINTFM_LOCAL_BASE_URLS``), every peer is probed through that
        predict-route health request, and reachable peers must share
        ``model_version`` and ``checkpoint_version``; the sample-batch cap is
        the minimum ``max_sample_count`` across those peers, and the advertised
        ``max_concurrent_requests`` is likewise the minimum. Use
        ``health_instances()`` for the per-instance results of this probe.
        """
        return self._probe_health(cache=cache, refresh=refresh).metadata

    def health_instances(
        self, *, cache: bool = False, refresh: bool = False
    ) -> HealthInstances:
        """Return per-instance health from the same probe as ``health()``.

        A single-endpoint client yields one entry. A pool yields one entry per
        configured instance, including peers skipped as unreachable or
        incompatible. ``max_sample_count`` is the sum of each reachable instance's
        ``max_sample_count``, one request per instance; each instance's own
        ``max_concurrent_requests`` says how many such requests it serves at
        once. ``topology`` / ``topology_label`` group those caps (for example
        ``2x5000`` or ``1x7000, 1x3000``); unavailable peers are listed but
        excluded from the sum and topology. ``health()`` still returns the minimum reachable cap
        used as the sample-batch size.
        """
        return HealthInstances.from_instances(
            self._probe_health(cache=cache, refresh=refresh).instances
        )

    def endpoint_client(self, instance_id: str | None) -> JointFMClient:
        """Return a new single-endpoint client for one configured instance.

        ``instance_id`` is an ``InstanceHealth.instance_id``: one pool
        instance's deployment ID (``JOINTFM_DEPLOYMENT_IDS``) or local base
        URL (``JOINTFM_LOCAL_BASE_URLS``), or, for a single-endpoint client,
        this client's own ``settings.instance_id``. The new client keeps this
        client's timeout and retry policy but owns its own HTTP session and
        health cache, so several of them can send requests to the same
        instance at once. A transport injected into this client is shared
        instead, as the pool shares it across peers. Raises
        ``JointFMConfigurationError`` without settings or for an instance this
        client does not configure.
        """
        settings = self._require_settings("endpoint_client")
        if self._uses_pool():
            settings = _pool_instance_settings(settings, instance_id)
        elif instance_id != settings.instance_id:
            raise JointFMConfigurationError(
                f"instance_id {instance_id!r} is not configured; this client "
                f"targets {settings.instance_id!r}"
            )
        return JointFMClient(
            settings=settings,
            transport=self._injected_transport,
            timeout=self._timeout,
            retry_config=self._retry_config,
            response_body_excerpt_characters=self._response_body_excerpt_characters,
            datarobot_request_id_headers=self._datarobot_request_id_headers,
        )

    def _probe_health(self, *, cache: bool, refresh: bool) -> _ProbedHealth:
        """Probe endpoints and return consensus plus per-deployment results."""
        if cache and not refresh and self._probed_health is not None:
            return self._probed_health

        probed = (
            self._probe_pool_health()
            if self._uses_pool()
            else self._probe_single_health()
        )

        self._sample_batch_cap = probed.metadata.max_sample_count
        if cache:
            self._probed_health = probed
        return probed

    @property
    def _health_metadata(self) -> HealthMetadata | None:
        """Return cached consensus health metadata, if a probe has been stored."""
        probed = self._probed_health
        return None if probed is None else probed.metadata

    def _probe_pool_health(self) -> _ProbedHealth:
        """Probe a configured pool via the shared pool client."""
        result = self._require_pool().probe_health()
        return _ProbedHealth(result.metadata, result.instances)

    def _probe_single_health(self) -> _ProbedHealth:
        """Probe the single configured endpoint (local or hosted)."""
        if self._uses_predict_route_for_health():
            payload = self._fetch_hosted_health_payload()
        else:
            payload = self._transport_for_request().get_json(self._require_health_url())

        validate_service_metadata(
            payload,
            expected_model_version=(
                None if self.settings is None else self.settings.model_version
            ),
        )
        metadata = HealthMetadata.from_payload(payload)
        instance_id = None if self.settings is None else self.settings.instance_id
        return _ProbedHealth(
            metadata,
            (InstanceHealth(instance_id=instance_id, metadata=metadata),),
        )

    def _uses_predict_route_for_health(self) -> bool:
        """Return whether hosted health probes must POST to the predict route."""
        if self.settings is None:
            return False
        return not self.settings.is_local

    def _health_route_configured(self) -> bool:
        """Return whether a health probe can be issued with the current settings."""
        if self._uses_predict_route_for_health():
            return self.predict_url is not None
        return self.health_url is not None

    def _fetch_hosted_health_payload(self) -> Mapping[str, Any]:
        """POST a minimal health discriminator to the hosted predict URL."""
        predict_url = self._require_predict_url("health")
        return self._transport_for_request().post_json(
            predict_url,
            {"request_type": HEALTH_REQUEST_TYPE},
        )

    def predict(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Submit one JSON prediction payload to the configured endpoint."""
        self._require_predict_url("predict")
        model_version = payload.get("model_version")
        if not isinstance(model_version, str):
            raise JointFMConfigurationError(
                "JointFMClient.predict() requires payload['model_version']"
            )
        self._resolve_model_version(model_version=model_version)
        response_payload = self._post_predict_json(payload)
        ForecastResponse.raise_for_errors(response_payload)
        return response_payload

    def forecast(
        self,
        history: Any,
        *,
        query_times: Sequence[Any],
        schema: DataFrameSchema | None = None,
        time_index_mode: TimeIndexMode = "ordinal",
        columns: Sequence[ColumnSpec] | None = None,
        time_column: str | None = None,
        requested_columns: Sequence[str | int] | None = None,
        return_mode: ReturnMode = "mean",
        model_version: str | None = None,
        n_samples: int | None = None,
        quantiles: Sequence[float | int] | None = None,
        seed: int | None = None,
        schema_version: str | None = None,
        time_scale_seconds: float | int | None = None,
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
        bounds: Mapping[str, tuple[float | int | None, float | int | None]]
        | None = None,
        condition: Condition | Sequence[Condition] | None = None,
        query_rows: Any | None = None,
        representations: Mapping[str, ColumnRepresentation] | None = None,
        history_missing_cells: HistoryMissingCells | None = None,
    ) -> ForecastResponse:
        """Build and submit a forecast request from tabular history inputs.

        A gap in the history is a missing history cell, a value that exists
        but was not recorded, unless its column is listed in
        ``nullable_columns``, where it is the column's observed missing state.
        A ``DataFrame`` marks gaps with NaN; row mappings hold ``None`` and
        name the gaps in ``history_missing_cells`` (column name to history row
        indices). Only a JointFM 2 deployment reads missing cells, so the SDK
        refuses them for any other before sending the request.

        ``representations`` maps a numeric column to what it holds: a
        ``level``, a ``log_level``, a ``simple_return``, a ``log_return``, or
        a ``difference``. A column without it is read as a level. The SDK
        sends the hint only to a deployment that advertises the
        ``representation`` trait.

        Passing ``condition`` — one ``EqualityCondition`` or
        ``IntervalCondition``, or a list of them — asks the deployment for the
        forecast given those conditions. Each condition covers the positions its
        ``query_time_indices`` names, every position when that is ``None``, and
        two conditions on one column must cover disjoint positions. The answer
        still covers every entry of ``query_times``: a position no condition
        covers carries the unconditioned forecast, which is exact because the
        deployment draws each position independently. The deployment's
        advertised capability is checked first, so a deployment that cannot
        condition is refused here rather than after a round trip.

        ``query_rows`` holds one row per entry of ``query_times``, in the same
        shape as ``history``. Under ``return_mode='log_prob'`` it carries the
        observed values the request scores. Under any other return mode it
        carries the values already known at those times, such as a planned
        price, and ``None`` (or NaN in a ``DataFrame``) in every cell to
        forecast: a JointFM 2 deployment observes each known value before it
        forecasts the other cells, and the answer returns each known value
        unchanged in its cell. A ``target`` or ``past_dynamic`` column holds no known value,
        and each row leaves at least one cell to forecast. Only a JointFM 2
        deployment reads known future values, so the SDK refuses them for any
        other before sending the request.

        ``n_samples`` is the number of draws behind an answer that samples;
        omitted, the deployment uses its advertised ``max_sample_count``. A
        JointFM 1 deployment answers ``mean`` and ``quantiles`` exactly, the
        same for every ``n_samples`` and ``seed``, except at positions an
        interval condition covers, whose answers rest on draws. There
        ``n_samples`` sets the size of ``samples`` and the draws behind
        interval-conditioned answers. A deployment whose head estimates means
        or quantiles by sampling reads it for those too.

        ``return_mode='probabilities'`` answers the probability of each class
        of the requested ``binary``, ``categorical``, and ``ordinal`` columns;
        see :meth:`forecast_probabilities`.
        """
        self._require_predict_url("forecast")
        if condition is not None:
            require_condition_support(self.health(cache=True), condition)
        if return_mode == CLASS_PROBABILITIES_RETURN_MODE:
            require_class_probability_support(self.health(cache=True))
        if query_rows is not None and return_mode != "log_prob":
            require_known_future_value_support(self.health(cache=True))
        resolved_model_version = self._resolve_model_version(
            model_version=model_version,
        )
        resolved_schema_version = self._resolve_schema_version(schema_version)
        if schema is not None or _is_history_row_sequence(history):
            if schema is not None and representations is not None:
                schema = replace(
                    schema,
                    columns=apply_representations(schema.columns, representations),
                )
            payload = self._forecast_payload_from_rows(
                history,
                schema=schema,
                time_index_mode=time_index_mode,
                columns=columns,
                time_column=time_column,
                query_times=query_times,
                requested_columns=requested_columns,
                return_mode=return_mode,
                model_version=resolved_model_version,
                n_samples=n_samples,
                quantiles=quantiles,
                seed=seed,
                schema_version=resolved_schema_version,
                time_scale_seconds=time_scale_seconds,
                use_local_normalized_time=use_local_normalized_time,
                calendar_id=calendar_id,
                timezone=timezone,
                condition=condition,
                query_rows=query_rows,
                representations=representations,
                history_missing_cells=history_missing_cells,
            )
        else:
            if history_missing_cells is not None:
                raise ValueError(
                    "a DataFrame history marks its missing cells with NaN; "
                    "history_missing_cells applies to row mappings"
                )
            payload = build_forecast_payload_from_dataframe(
                history,
                model_version=resolved_model_version,
                time_index_mode=time_index_mode,
                query_times=query_times,
                columns=columns,
                time_column=time_column,
                requested_columns=requested_columns,
                return_mode=return_mode,
                n_samples=n_samples,
                quantiles=quantiles,
                seed=seed,
                schema_version=resolved_schema_version,
                time_scale_seconds=time_scale_seconds,
                use_local_normalized_time=use_local_normalized_time,
                calendar_id=calendar_id,
                timezone=timezone,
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
                condition=condition,
                query_rows=query_rows,
                representations=representations,
            )
        self._require_payload_support(payload)
        batch_sizes = self._resolve_sample_batch_sizes(payload)
        if batch_sizes is not None:
            return self._forecast_sample_batches(payload, batch_sizes)

        try:
            response_payload = self._post_predict_json(payload)
        except JointFMHTTPStatusError as error:
            sample_cap = _sample_batch_cap_from_error(error, payload)
            if sample_cap is None:
                raise
            self._sample_batch_cap = sample_cap
            return self._forecast_sample_batches(
                payload,
                self._sample_batch_sizes(cast(int, payload["n_samples"]), sample_cap),
            )

        return _forecast_response_from_payload(response_payload, payload)

    def forecast_mean(
        self,
        history: Any,
        *,
        query_times: Sequence[Any],
        schema: DataFrameSchema | None = None,
        time_index_mode: TimeIndexMode = "ordinal",
        columns: Sequence[ColumnSpec] | None = None,
        time_column: str | None = None,
        requested_columns: Sequence[str | int] | None = None,
        model_version: str | None = None,
        seed: int | None = None,
        condition: Condition | Sequence[Condition] | None = None,
        query_rows: Any | None = None,
    ) -> MeanForecastResult:
        """Forecast mean values through the shared forecast validation path.

        With ``condition`` the mean at each covered position is the conditional
        mean there; see :meth:`forecast`.
        """
        return cast(
            MeanForecastResult,
            self.forecast(
                history,
                query_times=query_times,
                schema=schema,
                time_index_mode=time_index_mode,
                columns=columns,
                time_column=time_column,
                requested_columns=requested_columns,
                return_mode="mean",
                model_version=model_version,
                seed=seed,
                condition=condition,
                query_rows=query_rows,
            ),
        )

    def forecast_samples(
        self,
        history: Any,
        *,
        query_times: Sequence[Any],
        schema: DataFrameSchema | None = None,
        time_index_mode: TimeIndexMode = "ordinal",
        columns: Sequence[ColumnSpec] | None = None,
        time_column: str | None = None,
        requested_columns: Sequence[str | int] | None = None,
        model_version: str | None = None,
        n_samples: int | None = None,
        seed: int | None = None,
        condition: Condition | Sequence[Condition] | None = None,
        query_rows: Any | None = None,
    ) -> SampleForecastResult:
        """Forecast sample paths through the shared forecast validation path.

        With ``condition`` the draws at each covered position come from the
        conditional there; see :meth:`forecast`.
        """
        return cast(
            SampleForecastResult,
            self.forecast(
                history,
                query_times=query_times,
                schema=schema,
                time_index_mode=time_index_mode,
                columns=columns,
                time_column=time_column,
                requested_columns=requested_columns,
                return_mode="samples",
                model_version=model_version,
                n_samples=n_samples,
                seed=seed,
                condition=condition,
                query_rows=query_rows,
            ),
        )

    def forecast_quantiles(
        self,
        history: Any,
        *,
        query_times: Sequence[Any],
        schema: DataFrameSchema | None = None,
        time_index_mode: TimeIndexMode = "ordinal",
        columns: Sequence[ColumnSpec] | None = None,
        time_column: str | None = None,
        requested_columns: Sequence[str | int] | None = None,
        model_version: str | None = None,
        n_samples: int | None = None,
        quantiles: Sequence[float | int] | None = None,
        seed: int | None = None,
        condition: Condition | Sequence[Condition] | None = None,
        query_rows: Any | None = None,
    ) -> QuantileForecastResult:
        """Forecast quantiles through the shared forecast validation path.

        With ``condition`` the quantiles at each covered position describe the
        conditional there; see :meth:`forecast`. A JointFM 1 deployment's
        quantiles are exact and ignore ``n_samples`` and ``seed``, except at
        positions an interval condition covers; see :meth:`forecast`.
        """
        return cast(
            QuantileForecastResult,
            self.forecast(
                history,
                query_times=query_times,
                schema=schema,
                time_index_mode=time_index_mode,
                columns=columns,
                time_column=time_column,
                requested_columns=requested_columns,
                return_mode="quantiles",
                model_version=model_version,
                n_samples=n_samples,
                quantiles=quantiles,
                seed=seed,
                condition=condition,
                query_rows=query_rows,
            ),
        )

    def forecast_log_prob(
        self,
        history: Any,
        *,
        query_times: Sequence[Any],
        query_rows: Any,
        schema: DataFrameSchema | None = None,
        time_index_mode: TimeIndexMode = "ordinal",
        columns: Sequence[ColumnSpec] | None = None,
        time_column: str | None = None,
        requested_columns: Sequence[str | int] | None = None,
        model_version: str | None = None,
        seed: int | None = None,
        condition: Condition | Sequence[Condition] | None = None,
    ) -> LogProbResult:
        """Score observed future values through the shared forecast validation path.

        This is the one return mode that answers a question about values the
        caller already has: ``query_rows`` holds the observed row at each entry
        of ``query_times``, and the result is the model's log density of those
        values under its joint at that position. It therefore scores the whole
        joint, and ``requested_columns`` — when given at all — must name every
        declared column in declared order, which is what omitting it already
        resolves to.

        With ``condition`` each covered row is scored under the conditional at
        its position, and the service refuses a row that contradicts a
        condition covering it instead of scoring it; see :meth:`forecast`.
        """
        return cast(
            LogProbResult,
            self.forecast(
                history,
                query_times=query_times,
                schema=schema,
                time_index_mode=time_index_mode,
                columns=columns,
                time_column=time_column,
                requested_columns=requested_columns,
                return_mode="log_prob",
                model_version=model_version,
                seed=seed,
                condition=condition,
                query_rows=query_rows,
            ),
        )

    def forecast_probabilities(
        self,
        history: Any,
        *,
        query_times: Sequence[Any],
        schema: DataFrameSchema | None = None,
        time_index_mode: TimeIndexMode = "ordinal",
        columns: Sequence[ColumnSpec] | None = None,
        time_column: str | None = None,
        requested_columns: Sequence[str | int] | None = None,
        model_version: str | None = None,
        n_samples: int | None = None,
        seed: int | None = None,
        query_rows: Any | None = None,
        condition: Condition | Sequence[Condition] | None = None,
    ) -> ClassProbabilityForecastResult:
        """Forecast class probabilities through the shared forecast validation path.

        Each requested ``binary``, ``categorical``, or ``ordinal`` column is
        answered, per query time, with one probability per code in ascending
        order and then one for its missing state when the column is nullable,
        summing to one; any other requested column lists no classes. A request
        that asks for no column with classes is refused, and so is a
        deployment that does not advertise the mode, such as every JointFM 1
        deployment, both before a round trip.

        ``n_samples`` and ``seed`` matter only where the deployment estimates
        a probability from draws instead of computing it.
        """
        return cast(
            ClassProbabilityForecastResult,
            self.forecast(
                history,
                query_times=query_times,
                schema=schema,
                time_index_mode=time_index_mode,
                columns=columns,
                time_column=time_column,
                requested_columns=requested_columns,
                return_mode="probabilities",
                model_version=model_version,
                n_samples=n_samples,
                seed=seed,
                query_rows=query_rows,
                condition=condition,
            ),
        )

    def predict_table(
        self,
        history: Any,
        *,
        query_rows: Any,
        requested_cells: RequestedCells,
        condition: Condition | Sequence[Condition] | None = None,
        columns: Sequence[ColumnSpec] | None = None,
        return_mode: ReturnMode = "mean",
        model_version: str | None = None,
        n_samples: int | None = None,
        quantiles: Sequence[float | int] | None = None,
        seed: int | None = None,
        schema_version: str | None = None,
        target_columns: Sequence[str] | None = None,
        feature_columns: Sequence[str] | None = None,
        column_roles: Mapping[str, ColumnRole] | None = None,
        categorical_columns: Sequence[str] | None = None,
        categorical_mappings: ColumnMapping | None = None,
        ordinal_columns: Sequence[str] | None = None,
        ordinal_mappings: ColumnMapping | None = None,
        count_columns: Sequence[str] | None = None,
        nullable_columns: Sequence[str] | None = None,
        bounds: Mapping[str, tuple[float | int | None, float | int | None]]
        | None = None,
        representations: Mapping[str, ColumnRepresentation] | None = None,
        history_missing_cells: HistoryMissingCells | None = None,
    ) -> TableResponse:
        """Predict cells of a table from its context rows and query rows.

        A gap in a context row that the request does not ask for is a missing
        cell unless its column is nullable, as in :meth:`forecast`: a
        ``DataFrame`` marks it with NaN, row mappings with ``None`` and an
        entry in ``history_missing_cells``. ``representations`` sets the
        representation hint of numeric columns, as in :meth:`forecast`.

        ``history`` holds the table's context rows and ``query_rows`` its query
        rows, both as pandas ``DataFrame`` objects or as sequences of row
        mappings, which need ``columns``. ``requested_cells`` names the cells
        to predict per row list, by row position:
        ``{"history_rows": {"price": [1]}, "query_rows": {"price": [0, 1]}}``
        asks for the price of context row 1 and of query rows 0 and 1. Any
        cell can be requested, a gap in a context row or any cell of a query
        row, whatever its column's role, and every query row requests at least
        one. A requested cell is left missing, except under
        ``return_mode="log_prob"``, which scores the values it holds.
        ``return_mode="probabilities"`` answers the class probabilities of
        each requested cell of a ``binary``, ``categorical``, or ``ordinal``
        column, from a deployment that advertises the mode.

        A condition covers requested cells of query rows. Its zero-based indices
        count query rows only. Leave at least one requested cell free per row.

        The deployment reads each query row against the context rows and its
        own cells alone, so its answer does not depend on which other query
        rows share the request. The result covers the rows and columns that
        hold a requested cell, with NaN in every other cell. The deployment's
        advertised time index modes are checked first, so a deployment that
        answers no tables, such as every JointFM 1 deployment, is refused here
        rather than after a round trip. Table samples are not split across
        requests: ``n_samples`` stays within the advertised
        ``max_sample_count``.
        """
        self._require_predict_url("predict_table")
        require_table_support(self.health(cache=True))
        if condition is not None:
            require_condition_support(self.health(cache=True), condition)
        if return_mode == CLASS_PROBABILITIES_RETURN_MODE:
            require_class_probability_support(self.health(cache=True))
        resolved_model_version = self._resolve_model_version(
            model_version=model_version,
        )
        resolved_schema_version = self._resolve_schema_version(schema_version)
        if _is_history_row_sequence(history):
            if columns is None:
                raise ValueError("columns is required for row-sequence tables")
            payload = build_table_payload(
                model_version=resolved_model_version,
                columns=apply_representations(columns, representations),
                history_rows=cast(Sequence[Mapping[str, Any]], history),
                query_rows=cast(Sequence[Mapping[str, Any]], query_rows),
                requested_cells=requested_cells,
                condition=condition,
                return_mode=return_mode,
                n_samples=n_samples,
                quantiles=quantiles,
                seed=seed,
                schema_version=resolved_schema_version,
                history_missing_cells=history_missing_cells,
            )
        else:
            if history_missing_cells is not None:
                raise ValueError(
                    "a DataFrame history marks its missing cells with NaN; "
                    "history_missing_cells applies to row mappings"
                )
            payload = build_table_payload_from_dataframe(
                history,
                query_rows,
                model_version=resolved_model_version,
                requested_cells=requested_cells,
                condition=condition,
                columns=columns,
                return_mode=return_mode,
                n_samples=n_samples,
                quantiles=quantiles,
                seed=seed,
                schema_version=resolved_schema_version,
                target_columns=target_columns,
                feature_columns=feature_columns,
                column_roles=column_roles,
                categorical_columns=categorical_columns,
                categorical_mappings=categorical_mappings,
                ordinal_columns=ordinal_columns,
                ordinal_mappings=ordinal_mappings,
                count_columns=count_columns,
                nullable_columns=nullable_columns,
                bounds=bounds,
                representations=representations,
            )
        self._require_payload_support(payload)
        return _table_response_from_payload(self._post_predict_json(payload), payload)

    def complete_history(
        self,
        history: Any,
        *,
        requested_cells: CompletionCells,
        time_index_mode: TimeIndexMode = "ordinal",
        time_column: str | None = None,
        columns: Sequence[ColumnSpec] | None = None,
        return_mode: ReturnMode = "mean",
        model_version: str | None = None,
        n_samples: int | None = None,
        quantiles: Sequence[float | int] | None = None,
        seed: int | None = None,
        schema_version: str | None = None,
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
        bounds: Mapping[str, tuple[float | int | None, float | int | None]]
        | None = None,
        representations: Mapping[str, ColumnRepresentation] | None = None,
        history_missing_cells: HistoryMissingCells | None = None,
    ) -> TableResponse:
        """Complete cells inside an ordered history: a historical completion.

        ``history`` is an ordered history, a pandas ``DataFrame`` or a
        sequence of row mappings, which needs ``columns``.
        ``requested_cells`` maps a column name to the row positions of the
        cells to complete, such as ``{"temperature": [3, 4]}``; each such cell
        is left missing, except under ``return_mode="log_prob"``, which scores
        the value it holds. The model reads every other observed cell, before
        and after each requested one. Any other gap is a missing cell or a
        nullable column's missing state, as in :meth:`forecast`.

        The answer has a table's layout (:class:`TableResponse`): ``rows``
        names the history rows that carry a requested cell, and every cell
        not asked for is NaN. The deployment's advertised query modes are
        checked first, so a deployment that does not complete histories, such
        as every JointFM 1 deployment, is refused here rather than after a
        round trip. Samples are not split across requests: ``n_samples``
        stays within the advertised ``max_sample_count``.
        """
        self._require_predict_url("complete_history")
        require_completion_support(self.health(cache=True))
        if return_mode == CLASS_PROBABILITIES_RETURN_MODE:
            require_class_probability_support(self.health(cache=True))
        resolved_model_version = self._resolve_model_version(
            model_version=model_version,
        )
        resolved_schema_version = self._resolve_schema_version(schema_version)
        if _is_history_row_sequence(history):
            if columns is None:
                raise ValueError("columns is required for row-sequence completions")
            payload = build_completion_payload(
                model_version=resolved_model_version,
                schema=DataFrameSchema(
                    columns=apply_representations(columns, representations),
                    time_index_mode=time_index_mode,
                    time_column=time_column,
                    use_local_normalized_time=use_local_normalized_time,
                    calendar_id=calendar_id,
                    timezone=timezone,
                ),
                history_rows=cast(Sequence[Mapping[str, Any]], history),
                requested_cells=requested_cells,
                return_mode=return_mode,
                history_missing_cells=history_missing_cells,
                n_samples=n_samples,
                quantiles=quantiles,
                seed=seed,
                schema_version=resolved_schema_version,
            )
        else:
            if history_missing_cells is not None:
                raise ValueError(
                    "a DataFrame history marks its missing cells with NaN; "
                    "history_missing_cells applies to row mappings"
                )
            payload = build_completion_payload_from_dataframe(
                history,
                model_version=resolved_model_version,
                requested_cells=requested_cells,
                time_index_mode=time_index_mode,
                time_column=time_column,
                columns=columns,
                return_mode=return_mode,
                n_samples=n_samples,
                quantiles=quantiles,
                seed=seed,
                schema_version=resolved_schema_version,
                use_local_normalized_time=use_local_normalized_time,
                calendar_id=calendar_id,
                timezone=timezone,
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
                representations=representations,
            )
        self._require_payload_support(payload)
        return _table_response_from_payload(self._post_predict_json(payload), payload)

    def feature_importance(
        self,
        history: Any,
        *,
        query_times: Sequence[Any],
        horizons: Sequence[int],
        feature_columns: Sequence[str],
        target_columns: Sequence[str],
        schema: DataFrameSchema | None = None,
        time_index_mode: TimeIndexMode = "ordinal",
        columns: Sequence[ColumnSpec] | None = None,
        time_column: str | None = None,
        model_version: str | None = None,
        n_samples: int = 1024,
        seed: int = 7,
        n_repeats: int = DEFAULT_IMPORTANCE_REPEATS,
    ) -> list[dict[str, Any]]:
        """Permutation feature importance for each feature, target, and horizon.

        For every column in ``feature_columns``, the column is shuffled across
        history rows (preserving its marginal) and scored against one shared
        baseline forecast sampled from the unpermuted history. Each column is
        shuffled ``n_repeats`` times, each time anew, and its scores are the
        averages over those shuffles: a forecast reads mostly a feature's last
        few values, and a single shuffle can leave similar values there by
        chance, which scores a real driver near zero. The call sends
        ``1 + n_repeats * len(feature_columns)`` sample forecasts. ``horizons`` are
        integer labels for the output, paired by position with ``query_times``
        (``horizons[i]`` names the forecast step requested by
        ``query_times[i]``).

        Returns one dict per feature: ``{"feature": name, "mean": {target:
        {horizon: value}}, "distance": {target: {horizon: value}}}``. ``mean``
        is the absolute shift in forecast mean; ``distance`` is the centered
        squared 2-Wasserstein distance between baseline and permuted forecast
        samples, which also catches distributional changes a mean shift alone
        would miss. Both are computed from the same permuted-forecast sample
        set, at the same seed and sample count as the baseline.
        """
        if n_repeats < 1:
            raise ValueError(f"n_repeats must be at least 1; got {n_repeats}")
        if len(feature_columns) == 0:
            raise ValueError("feature_columns must not be empty")
        if len(target_columns) == 0:
            raise ValueError("target_columns must not be empty")
        if len(horizons) != len(query_times):
            raise ValueError(
                "horizons must have the same length as query_times: "
                f"{len(horizons)} != {len(query_times)}"
            )

        baseline = self._sample_forecast_for_importance(
            history,
            query_times=query_times,
            schema=schema,
            time_index_mode=time_index_mode,
            columns=columns,
            time_column=time_column,
            target_columns=target_columns,
            feature_columns=feature_columns,
            model_version=model_version,
            n_samples=n_samples,
            seed=seed,
        )

        entries: list[dict[str, Any]] = []
        for feature_index, feature in enumerate(feature_columns):
            repeat_entries: list[dict[str, Any]] = []
            for repeat in range(n_repeats):
                permuted_history = permute_history_column(
                    history,
                    feature,
                    seed=permutation_seed(
                        seed, feature_index=feature_index, repeat=repeat
                    ),
                )
                permuted = self._sample_forecast_for_importance(
                    permuted_history,
                    query_times=query_times,
                    schema=schema,
                    time_index_mode=time_index_mode,
                    columns=columns,
                    time_column=time_column,
                    target_columns=target_columns,
                    feature_columns=feature_columns,
                    model_version=model_version,
                    n_samples=n_samples,
                    seed=seed,
                )
                repeat_entries.append(
                    feature_importance_entry(
                        feature=feature,
                        horizons=horizons,
                        target_columns=target_columns,
                        baseline_samples=baseline.samples,
                        permuted_samples=permuted.samples,
                        baseline_columns=baseline.requested_columns,
                    )
                )
            entries.append(average_importance_entries(repeat_entries))
        return entries

    def _sample_forecast_for_importance(
        self,
        history: Any,
        *,
        query_times: Sequence[Any],
        schema: DataFrameSchema | None,
        time_index_mode: TimeIndexMode,
        columns: Sequence[ColumnSpec] | None,
        time_column: str | None,
        target_columns: Sequence[str],
        feature_columns: Sequence[str],
        model_version: str | None,
        n_samples: int,
        seed: int,
    ) -> SampleForecastResult:
        """Sample-forecast one history for ``feature_importance``, role-aware."""
        resolved_history = history
        if schema is not None and not _is_history_row_sequence(history):
            # forecast() takes the row-payload path whenever schema is set, so a
            # DataFrame paired with an explicit schema must become rows first.
            resolved_history = dataframe_to_history_rows(history, schema)

        result = self.forecast(
            resolved_history,
            query_times=query_times,
            schema=schema,
            time_index_mode=time_index_mode,
            columns=columns,
            time_column=time_column,
            requested_columns=target_columns,
            return_mode="samples",
            model_version=model_version,
            n_samples=n_samples,
            seed=seed,
            target_columns=target_columns,
            feature_columns=feature_columns,
        )
        if not isinstance(result, SampleForecastResult):
            raise JointFMServiceError(
                "JointFM forecast response violated the service contract: "
                "feature_importance requires sample forecast responses"
            )
        return result

    def refresh_health(self, *, cache: bool = True) -> HealthMetadata:
        """Fetch fresh service metadata and update the explicit cache by default."""
        return self.health(cache=cache, refresh=True)

    def _forecast_payload_from_rows(
        self,
        history: Any,
        *,
        schema: DataFrameSchema | None,
        time_index_mode: TimeIndexMode,
        columns: Sequence[ColumnSpec] | None,
        time_column: str | None,
        query_times: Sequence[Any],
        requested_columns: Sequence[str | int] | None,
        return_mode: ReturnMode,
        model_version: str,
        n_samples: int | None,
        quantiles: Sequence[float | int] | None,
        seed: int | None,
        schema_version: str,
        time_scale_seconds: float | int | None,
        use_local_normalized_time: bool,
        calendar_id: str,
        timezone: str | None,
        condition: Condition | Sequence[Condition] | None = None,
        query_rows: Any | None = None,
        representations: Mapping[str, ColumnRepresentation] | None = None,
        history_missing_cells: HistoryMissingCells | None = None,
    ) -> dict[str, Any]:
        if schema is None:
            if columns is None:
                raise ValueError(
                    "columns or schema is required for row-sequence forecasts"
                )
            schema = DataFrameSchema(
                columns=apply_representations(columns, representations),
                time_index_mode=time_index_mode,
                time_column=time_column,
                time_scale_seconds=time_scale_seconds,
                use_local_normalized_time=use_local_normalized_time,
                calendar_id=calendar_id,
                timezone=timezone,
            )
        return build_forecast_payload(
            model_version=model_version,
            schema=schema,
            history_rows=cast(Sequence[Mapping[str, Any]], history),
            query_times=query_times,
            requested_columns=requested_columns,
            return_mode=return_mode,
            n_samples=n_samples,
            quantiles=quantiles,
            seed=seed,
            schema_version=schema_version,
            query_mode="forecast" if condition is None else "condition",
            condition=condition,
            query_rows=query_rows,
            history_missing_cells=history_missing_cells,
        )

    def _require_payload_support(self, payload: Mapping[str, Any]) -> None:
        """Refuse a built payload whose hints or missing cells the deployment does not read.

        Both checks read the cached health metadata, so a JointFM 1
        deployment is refused here rather than after a round trip.
        """
        hinted_columns = [column for column in payload["columns"] if "traits" in column]
        if hinted_columns:
            require_metadata_trait_support(self.health(cache=True), hinted_columns)
        if "history_missing_cells" in payload:
            require_missing_cell_support(self.health(cache=True))

    def _resolve_sample_batch_sizes(
        self, payload: Mapping[str, Any]
    ) -> list[int] | None:
        """Return per-request sample counts when a sample request is split.

        The deployment advertises its sampling budget as ``max_sample_count`` in
        `/healthz`, so an explicit sample request probes health once and batches
        locally instead of sending a request the service is guaranteed to reject.
        The cap is remembered for the client's lifetime, and the probe is cached
        because the request-size check before each upload reads it too. Clients
        configured without a reachable health route fall back to learning the cap from the
        service's ``INPUT_SIZE_EXCEEDED`` response. Returns ``None`` when the
        request goes out as one prediction.
        """
        requested_samples = _requested_sample_count(payload)
        if requested_samples is None:
            return None
        if self._sample_batch_cap is None and self._health_route_configured():
            self.health(cache=True)
        if self._sample_batch_cap is None:
            return None
        batch_sizes = self._sample_batch_sizes(
            requested_samples, self._sample_batch_cap
        )
        return batch_sizes if len(batch_sizes) > 1 else None

    def _sample_batch_sizes(self, requested_samples: int, sample_cap: int) -> list[int]:
        """Split ``requested_samples`` evenly into batches of at most ``sample_cap``.

        A pool spreads every sample request over all routable peers, at least one
        sample per batch, because downloading the response dominates a sample
        request and concurrent downloads from separate peers overlap. A single
        endpoint batches only what exceeds its cap.
        """
        peer_count = self._require_pool().instance_count if self._uses_pool() else 1
        batch_count = max(
            -(-requested_samples // sample_cap), min(requested_samples, peer_count)
        )
        base_size, remainder = divmod(requested_samples, batch_count)
        return [
            base_size + (1 if batch_index < remainder else 0)
            for batch_index in range(batch_count)
        ]

    def _forecast_sample_batches(
        self,
        payload: Mapping[str, Any],
        batch_sizes: Sequence[int],
    ) -> SampleForecastResult:
        batch_payloads: list[dict[str, Any]] = []
        for batch_index, batch_samples in enumerate(batch_sizes):
            batch_payload = dict(payload)
            batch_payload["n_samples"] = batch_samples
            _set_batch_seed(batch_payload, batch_index)
            batch_payloads.append(batch_payload)

        merger = _SampleBatchMerger(payload, batch_sizes)
        if self._uses_pool() and len(batch_payloads) > 1:
            self._forecast_sample_batches_parallel(batch_payloads, merger)
        else:
            for batch_index, batch_payload in enumerate(batch_payloads):
                merger.add(
                    batch_index, self._sample_forecast_from_batch_payload(batch_payload)
                )
        return merger.result()

    def _forecast_sample_batches_parallel(
        self,
        batch_payloads: Sequence[Mapping[str, Any]],
        merger: _SampleBatchMerger,
    ) -> None:
        pool = self._require_pool()
        for batch_payload in batch_payloads:
            self._require_body_within_cap(batch_payload)
        # Batches beyond the peer count queue on the per-peer POST lock, so no
        # peer ever serves two of this client's batches at once.
        max_workers = min(len(batch_payloads), pool.instance_count)

        def _run_batch(item: tuple[int, Mapping[str, Any]]) -> SampleForecastResult:
            batch_index, batch_payload = item
            response_payload = pool.post_json_to(
                pool.instance_at(batch_index), batch_payload
            )
            return self._sample_forecast_from_response(response_payload, batch_payload)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            batch_indexes = {
                executor.submit(_run_batch, item): item[0]
                for item in enumerate(batch_payloads)
            }
            # A finished future holds its batch, so each one is copied and
            # dropped as it lands instead of waiting for the slowest peer.
            for future in as_completed(batch_indexes):
                merger.add(batch_indexes.pop(future), future.result())
                del future

    def _sample_forecast_from_batch_payload(
        self, batch_payload: Mapping[str, Any]
    ) -> SampleForecastResult:
        return self._sample_forecast_from_response(
            self._post_predict_json(batch_payload), batch_payload
        )

    def _sample_forecast_from_response(
        self, response_payload: Mapping[str, Any], batch_payload: Mapping[str, Any]
    ) -> SampleForecastResult:
        batch_result = _forecast_response_from_payload(response_payload, batch_payload)
        if not isinstance(batch_result, SampleForecastResult):
            raise JointFMServiceError(
                "JointFM forecast response violated the service contract: "
                "sample batching requires sample forecast responses"
            )
        return batch_result

    def _post_predict_json(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        self._require_body_within_cap(payload)
        if self._uses_pool():
            return self._require_pool().post_json(payload)
        predict_url = self._require_predict_url("predict")
        return self._transport_for_request().post_json(predict_url, payload)

    def _require_body_within_cap(self, payload: Mapping[str, Any]) -> None:
        """Refuse ``payload`` before the upload when its body exceeds the advertised cap.

        The cap is ``max_request_bytes`` of the cached health probe, the
        smallest across a pool's peers. A deployment that does not advertise
        it, or a client without a health route, gets no local check, and the
        service stays the authority on what it reads. The body is encoded here
        to be measured and once more by the transport, because the
        ``JSONTransport`` interface takes the payload, not its bytes.

        Raises:
            JointFMCapacityError: when the encoded body is larger than the cap;
                the message names both sizes and the request's list lengths.
        """
        if not self._health_route_configured():
            return
        max_request_bytes = self.health(cache=True).max_request_bytes
        if max_request_bytes is None:
            return
        body_bytes = len(encode_json_body(payload))
        if body_bytes > max_request_bytes:
            raise JointFMCapacityError(
                f"request body of {body_bytes} bytes exceeds the deployment's "
                f"max_request_bytes {max_request_bytes} ({_request_shape(payload)}); "
                "send fewer history rows, query times, or columns"
            )

    def _uses_pool(self) -> bool:
        return self.settings is not None and len(self.settings.instances) > 1

    def _require_pool(self) -> JointFMInstancePool:
        if not self._uses_pool():
            raise JointFMConfigurationError(
                "JointFMClient pool routing requires multiple instances"
            )
        if self._pool is None:
            assert self.settings is not None
            # One Session per peer for thread-safe parallel sample batches.
            # An injected transport is reused across peers (tests/mocks only);
            # production from_env builds a distinct fail-fast transport each.
            if self._transport is not None:
                transports = tuple(self._transport for _ in self.settings.instances)
            else:
                transports = tuple(
                    self._new_pool_peer_transport() for _ in self.settings.instances
                )
            self._pool = JointFMInstancePool(
                instances=self.settings.instances,
                transports=transports,
                expected_model_version=self.settings.model_version,
            )
        return self._pool

    def _new_pool_peer_transport(self) -> JSONTransport:
        assert self.settings is not None
        return JointFMHTTPTransport.from_settings(
            self.settings,
            timeout=self._timeout,
            retry_config=JointFMRetryConfig(max_attempts=1),
            response_body_excerpt_characters=(self._response_body_excerpt_characters),
            datarobot_request_id_headers=self._datarobot_request_id_headers,
        )

    def _require_settings(self, method_name: str) -> JointFMSettings:
        if self.settings is None:
            raise JointFMConfigurationError(
                f"JointFMClient.{method_name}() requires settings; use from_env() or pass settings"
            )
        return self.settings

    def _require_health_url(self) -> str:
        if self.health_url is None:
            raise JointFMConfigurationError(
                "JointFMClient.health() requires settings or health_url"
            )
        return self.health_url

    def _require_predict_url(self, method_name: str) -> str:
        if self.predict_url is None:
            raise JointFMConfigurationError(
                f"JointFMClient.{method_name}() requires settings or predict_url"
            )
        return self.predict_url

    def _transport_for_request(self) -> JSONTransport:
        if self._transport is None:
            if self.settings is None:
                self._transport = JointFMHTTPTransport(
                    timeout=self._timeout,
                    retry_config=self._retry_config,
                    response_body_excerpt_characters=self._response_body_excerpt_characters,
                    datarobot_request_id_headers=self._datarobot_request_id_headers,
                )
            else:
                self._transport = JointFMHTTPTransport.from_settings(
                    self.settings,
                    timeout=self._timeout,
                    retry_config=self._retry_config,
                    response_body_excerpt_characters=self._response_body_excerpt_characters,
                    datarobot_request_id_headers=self._datarobot_request_id_headers,
                )
        return self._transport

    def _resolve_model_version(
        self,
        *,
        model_version: str | None,
    ) -> str:
        configured_model_version = model_version
        if configured_model_version is None and self.settings is not None:
            configured_model_version = self.settings.model_version
        if configured_model_version is None:
            if self._health_metadata is None:
                self.health(cache=True)
            assert self._health_metadata is not None
            return self._health_metadata.model_version

        # Pool peers must share checkpoint identity before any traffic.
        if self._uses_pool() and self._health_metadata is None:
            self.health(cache=True)

        normalized_model_version = validate_jointfm_model_version(
            configured_model_version
        )
        if (
            self._health_metadata is not None
            and normalized_model_version != self._health_metadata.model_version
        ):
            raise UnsupportedModelVersionError(
                "Unsupported JointFM model_version: "
                f"expected {self._health_metadata.model_version!r}, got {normalized_model_version!r}"
            )
        return normalized_model_version

    def _resolve_schema_version(self, schema_version: str | None) -> str:
        if schema_version is not None:
            return schema_version
        if self.settings is not None:
            return self.settings.schema_version
        return SCHEMA_VERSION


def _configured_url(
    field: str,
    *,
    configured_url: str | None,
    explicit_url: str | None,
) -> str | None:
    normalized_configured_url = (
        None if configured_url is None else _normalize_client_url(configured_url, field)
    )
    normalized_explicit_url = (
        None if explicit_url is None else _normalize_client_url(explicit_url, field)
    )
    if (
        normalized_configured_url is not None
        and normalized_explicit_url is not None
        and normalized_configured_url != normalized_explicit_url
    ):
        raise JointFMConfigurationError(
            f"JointFMClient {field} conflicts with settings.{field}"
        )
    return normalized_explicit_url or normalized_configured_url


def _normalize_client_url(value: str, field: str) -> str:
    if value == "":
        raise JointFMConfigurationError(f"{field} must be non-empty")
    if value.strip() != value or any(character.isspace() for character in value):
        raise JointFMConfigurationError(f"{field} must not contain whitespace")
    normalized_url = value.rstrip("/")
    parsed_url = urlparse(normalized_url)
    if parsed_url.scheme not in {"http", "https"}:
        raise JointFMConfigurationError(f"{field} must be an http or https URL")
    if not parsed_url.netloc:
        raise JointFMConfigurationError(f"{field} must include a hostname")
    if parsed_url.params or parsed_url.query or parsed_url.fragment:
        raise JointFMConfigurationError(
            f"{field} must not include params, query, or fragment"
        )
    return normalized_url


def _resolve_timeout_config(
    timeout: JointFMTimeoutConfig | None,
    config: JointFMConfig,
) -> JointFMTimeoutConfig:
    if timeout is not None:
        return timeout
    return JointFMTimeoutConfig(
        connect_seconds=config.transport.timeout.connect_seconds,
        read_seconds=config.transport.timeout.read_seconds,
    )


def _resolve_retry_config(
    retry_config: JointFMRetryConfig | None,
    config: JointFMConfig,
) -> JointFMRetryConfig:
    if retry_config is not None:
        return retry_config
    return JointFMRetryConfig(
        max_attempts=config.transport.retry.max_attempts,
        backoff_seconds=config.transport.retry.backoff_seconds,
        status_codes=config.transport.retry.status_codes,
        allowed_methods=config.transport.retryable_methods,
    )


def _resolve_response_body_excerpt_characters(
    response_body_excerpt_characters: int | None,
    config: JointFMConfig,
) -> int:
    if response_body_excerpt_characters is not None:
        return response_body_excerpt_characters
    return config.transport.response_body_excerpt_characters


def _resolve_datarobot_request_id_headers(
    datarobot_request_id_headers: Sequence[str] | None,
    config: JointFMConfig,
) -> Sequence[str]:
    if datarobot_request_id_headers is not None:
        return datarobot_request_id_headers
    return config.transport.datarobot_request_id_headers


def _is_history_row_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(
        value, str | bytes | bytearray
    )


def _pool_instance_settings(
    settings: JointFMSettings, instance_id: str | None
) -> JointFMSettings:
    """Return the settings one instance of a pool would have on its own.

    A local pool instance becomes a ``JOINTFM_LOCAL_BASE_URL`` target probed
    on ``GET /healthz``; a hosted one becomes a ``JOINTFM_DEPLOYMENT_ID``
    target.
    """
    instance = next(
        (
            instance
            for instance in settings.instances
            if instance.instance_id == instance_id
        ),
        None,
    )
    if instance is None:
        raise JointFMConfigurationError(
            f"instance_id {instance_id!r} is not one of the configured pool "
            f"instances {[entry.instance_id for entry in settings.instances]}"
        )
    if settings.is_local:
        return replace(
            settings,
            health_url=build_local_health_url(instance.instance_id),
            predict_url=instance.predict_url,
            deployment_selector="local_service",
            instances=(),
            local_base_url=instance.instance_id,
        )
    assert settings.datarobot_endpoint is not None
    return replace(
        settings,
        health_url=instance.predict_url,
        predict_url=instance.predict_url,
        deployment_selector="deployment_id",
        instances=(),
        deployment_id=instance.instance_id,
        deployment_url=build_hosted_deployment_url(
            settings.datarobot_endpoint, instance.instance_id
        ),
    )


def _forecast_response_from_payload(
    response_payload: Mapping[str, Any],
    request_payload: Mapping[str, Any],
) -> ForecastResponse:
    try:
        return ForecastResponse.from_payload(
            response_payload,
            request_payload=request_payload,
        )
    except JointFMServiceError:
        raise
    except ValueError as error:
        raise JointFMServiceError(
            f"JointFM forecast response violated the service contract: {error}"
        ) from error


def _table_response_from_payload(
    response_payload: Mapping[str, Any],
    request_payload: Mapping[str, Any],
) -> TableResponse:
    try:
        return TableResponse.from_payload(
            response_payload,
            request_payload=request_payload,
        )
    except JointFMServiceError:
        raise
    except ValueError as error:
        raise JointFMServiceError(
            f"JointFM table response violated the service contract: {error}"
        ) from error


def _sample_batch_cap_from_error(
    error: JointFMHTTPStatusError,
    payload: Mapping[str, Any],
) -> int | None:
    requested_samples = _requested_sample_count(payload)
    if requested_samples is None:
        return None

    cap_details = _sample_cap_details_from_error(error)
    if cap_details is None:
        return None
    reported_requested_samples, sample_cap = cap_details
    if reported_requested_samples != requested_samples:
        return None
    if requested_samples <= sample_cap:
        return None
    return sample_cap


def _request_shape(payload: Mapping[str, Any]) -> str:
    """Name the length of every request list that drives the body size."""
    return ", ".join(
        f"{len(payload[key])} {label}"
        for key, label in _REQUEST_SHAPE_LISTS
        if isinstance(payload.get(key), Sequence)
    )


def _requested_sample_count(payload: Mapping[str, Any]) -> int | None:
    if payload.get("return_mode") != "samples":
        return None
    requested_samples = payload.get("n_samples")
    if isinstance(requested_samples, bool) or not isinstance(requested_samples, int):
        return None
    return requested_samples


def _sample_cap_details_from_error(
    error: JointFMHTTPStatusError,
) -> tuple[int, int] | None:
    for jointfm_error in error.jointfm_errors:
        message = jointfm_error.get("message")
        if isinstance(message, str):
            cap_details = _sample_cap_details_from_text(message)
            if cap_details is not None:
                return cap_details
    return _sample_cap_details_from_text(error.response_body_excerpt)


def _sample_cap_details_from_text(text: str) -> tuple[int, int] | None:
    match = _SAMPLE_CAP_ERROR_PATTERN.search(text)
    if match is None:
        return None
    requested_samples = int(match.group("requested"))
    sample_cap = int(match.group("cap"))
    if sample_cap < 1:
        return None
    return requested_samples, sample_cap


def _set_batch_seed(batch_payload: dict[str, Any], batch_index: int) -> None:
    seed = batch_payload.get("seed")
    if seed is None:
        return
    if isinstance(seed, bool) or not isinstance(seed, int):
        return
    batch_payload["seed"] = seed + batch_index


class _SampleBatchMerger:
    """Copy sample batches into one merged array as they arrive.

    The merged array is allocated once, when the first batch arrives, and batch
    ``i`` fills the rows its position in ``batch_sizes`` reserves, so the result
    does not depend on the order batches arrive in. The merger keeps no batch's
    samples after copying them, so each batch can be freed at once instead of
    every batch staying alive next to the merged copy.
    """

    def __init__(
        self, request_payload: Mapping[str, Any], batch_sizes: Sequence[int]
    ) -> None:
        self._request_payload = request_payload
        self._row_offsets = tuple(accumulate(batch_sizes, initial=0))
        self._requested_samples = cast(int, request_payload["n_samples"])
        # The first batch's metadata, holding the merged array as its samples.
        self._template: SampleForecastResult | None = None
        self._merged_rows = 0

    def add(self, batch_index: int, batch_result: SampleForecastResult) -> None:
        """Validate one batch against the first and copy it into its rows."""
        try:
            self._add(batch_index, batch_result)
        except ValueError as error:
            raise _sample_batch_contract_error(error) from error

    def result(self) -> SampleForecastResult:
        """Return the merged result once every batch has been added."""
        try:
            return self._result()
        except ValueError as error:
            raise _sample_batch_contract_error(error) from error

    def _add(self, batch_index: int, batch_result: SampleForecastResult) -> None:
        batch_samples = batch_result.samples
        if self._template is None:
            merged_samples = np.empty(
                (self._requested_samples, *batch_samples.shape[1:]),
                dtype=batch_samples.dtype,
            )
            self._template = replace(batch_result, samples=merged_samples)
        else:
            _validate_sample_batch_result(batch_result, self._template)
        rows = self._template.samples[
            self._row_offsets[batch_index] : self._row_offsets[batch_index + 1]
        ]
        # Assignment would broadcast a smaller batch over its rows unnoticed.
        if batch_samples.shape != rows.shape:
            raise ValueError(
                f"sample batch {batch_index} shape mismatch: "
                f"expected {rows.shape}, got {batch_samples.shape}"
            )
        rows[...] = batch_samples
        self._merged_rows += len(rows)

    def _result(self) -> SampleForecastResult:
        first_result = self._template
        if first_result is None:
            raise ValueError("sample batching produced no responses")
        request_payload = self._request_payload
        merged_samples = first_result.samples
        merged_samples.flags.writeable = False
        requested_samples = self._requested_samples
        if self._merged_rows != requested_samples:
            raise ValueError(
                "sample batching produced the wrong sample count: "
                f"expected {requested_samples}, got {self._merged_rows}"
            )

        seed = request_payload.get("seed")
        diagnostics_seed = (
            seed if isinstance(seed, int) and not isinstance(seed, bool) else None
        )
        return SampleForecastResult(
            schema_version=first_result.schema_version,
            image_version=first_result.image_version,
            model_version=first_result.model_version,
            checkpoint_version=first_result.checkpoint_version,
            head=first_result.head,
            query_mode=first_result.query_mode,
            return_mode=first_result.return_mode,
            query_times=first_result.query_times,
            requested_columns=first_result.requested_columns,
            diagnostics=ForecastDiagnostics(
                history_rows=first_result.diagnostics.history_rows,
                horizon_count=first_result.diagnostics.horizon_count,
                seed=diagnostics_seed,
                condition_draws=(
                    None
                    if first_result.diagnostics.condition_draws is None
                    else len(merged_samples)
                ),
                interval_estimator=first_result.diagnostics.interval_estimator,
                importance_estimator=first_result.diagnostics.importance_estimator,
            ),
            # Every batch answers the same request, so what the model thinks of
            # the conditions does not vary across them; the region probability
            # reported here is the first batch's estimate of it.
            plausibility=first_result.plausibility,
            missing_probabilities=first_result.missing_probabilities,
            errors=(),
            samples=merged_samples,
        )


def _sample_batch_contract_error(error: ValueError) -> JointFMServiceError:
    return JointFMServiceError(
        f"JointFM forecast response violated the service contract: {error}"
    )


def _validate_sample_batch_result(
    batch_result: SampleForecastResult,
    first_result: SampleForecastResult,
) -> None:
    if batch_result.schema_version != first_result.schema_version:
        raise ValueError("sample batch schema_version mismatch")
    if batch_result.image_version != first_result.image_version:
        raise ValueError("sample batch image_version mismatch")
    if batch_result.model_version != first_result.model_version:
        raise ValueError("sample batch model_version mismatch")
    if batch_result.checkpoint_version != first_result.checkpoint_version:
        raise ValueError("sample batch checkpoint_version mismatch")
    if batch_result.head != first_result.head:
        raise ValueError("sample batch head mismatch")
    if batch_result.query_mode != first_result.query_mode:
        raise ValueError("sample batch query_mode mismatch")
    if batch_result.return_mode != first_result.return_mode:
        raise ValueError("sample batch return_mode mismatch")
    if batch_result.query_times != first_result.query_times:
        raise ValueError("sample batch query_times mismatch")
    if batch_result.requested_columns != first_result.requested_columns:
        raise ValueError("sample batch requested_columns mismatch")
    if batch_result.diagnostics.history_rows != first_result.diagnostics.history_rows:
        raise ValueError("sample batch history_rows mismatch")
    if batch_result.diagnostics.horizon_count != first_result.diagnostics.horizon_count:
        raise ValueError("sample batch horizon_count mismatch")
