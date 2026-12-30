# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Releases are cut with `task release`, which uses Commitizen to read
[Conventional Commits](https://www.conventionalcommits.org/) since the last
release tag, infer the next SemVer bump, prepend the new section here,
commit the bump, and create an annotated tag.

## v0.20.2 (2026-12-30)

## v0.20.1 (2026-12-30)

### Fix

- **transport**: replace orjson with meteorjson for response decoding

## v0.20.0 (2026-12-21)

### Feat

- Updated examples

## v0.19.0 (2026-12-21)

### Feat

- **client**: Condition table requests and pin discrete, datetime, and nullable columns on JointFM 2 deployments: predict_table, forecast_probabilities, build_table_payload, and build_table_payload_from_dataframe take a condition whose indices count query rows, sent with query_mode condition and refused unless it names requested query cells and leaves one requested cell free per row, and a table answer now carries query_mode and plausibility; an equality condition accepts a boolean, a mapped label, or a timestamp and an interval condition ISO 8601 or datetime bounds of matching timezone awareness, each checked against the declared column before any round trip; responses parse missing_probabilities, present_mean, present_quantiles, and the importance_estimator diagnostic, and return datetime value columns as Python datetimes in object arrays; openapi_document reads another service's document from a path, and the wire contract tests check each service's fixtures against its own document through the new --service-contract option and validate every documented example request; the JointFM 2 fixtures are captured again, the JointFM 2 notebooks name the python3 kernel, and the README, API reference, and CONTRIBUTING describe the changes
- **client**: Add historical completion, missing history cells, and column representations for JointFM 2 deployments, with one notebook per JointFM 2 capability
- Enhance support for known future values in forecast requests
- Request and read class probabilities through the new probabilities return mode, which a JointFM 2 deployment answers with the probability of each class of a binary, categorical, or ordinal cell, so a classification forecast or table gets its answer from one call: forecast_probabilities and forecast or predict_table with return_mode probabilities send the mode only once require_class_probability_support finds it among the advertised supported_return_modes and the request asks for at least one column with classes, so a JointFM 1 deployment and a request of numeric columns alone are refused before any round trip, the new ClassProbabilities parses outputs.probabilities into one read-only (row, column, class) array padded with NaN, with per column the number of listed classes, whether the last is the missing state of a nullable column, and class_labels taken from the request's mapping, and refuses a probability outside 0 to 1, a list that does not sum to one, and lists of different lengths in one column, ClassProbabilityForecastResult and TableClassProbabilityResult carry it with tidy and wide pandas frames and refuse a list in a cell without classes, null in a requested class cell, and a binary column with other than two codes, every other mode's parser keeps refusing a probabilities block, tests parse a health payload, a table answer with a numeric, a binary, and a categorical column, and a forecast answer with a nullable binary column, all captured from a JointFM 2 deployment for requests the client built, and still accept the JointFM 1 health payload, and the README and API reference describe the mode
- Never publish artifacts

### Fix

- **client**: preserve known future values in forecast outputs

## v0.18.0 (2026-11-26)

## v0.17.1 (2026-11-26)

### Fix

- Speak the wire contract of runner 0.10.2 by moving RUNNER_VERSION to 0.10.2 and copying its OpenAPI document with task contract:sync, so openapi_document() now says that data_generation.min_series describes the training data and limits no request, that max_series is the most columns one request may declare, and that more columns answer INPUT_SIZE_EXCEEDED with requested and allowed counted in columns; and recapture the fixtures from a 0.10.2 service, which moves only the interval condition's effective_sample_size in its last digits

## v0.17.0 (2026-11-25)

### Feat

- Keep working with every newer deployment of the same schema_version by passing advertised query modes, condition kinds, return modes, time index modes, and decoding strategies the client does not know instead of refusing the deployment at its health check, which now refuses only another schema_version, a model version mismatch, or a missing or malformed field, while the condition, table, and expert-hint gates still refuse a call before sending and the service refuses any other unserved mode; read precision, tail_map, max_request_bytes, and sample_row_draws in HealthMetadata and requested and allowed in StructuredError, each None from a deployment that does not send it; ship the runner's OpenAPI document as package data, copied by task contract:sync from the runner release RUNNER_VERSION names and returned by openapi_document(), and add unknown_contract_terms(document), which names every health field, error field, error code, or advertised mode of a service's document that the client does not read; capture every fixture from a running service with task fixtures:capture, which checks each answer against the document, replaces versions and the checkpoint path by placeholders, and runs the leak guard, keep one fixture directory per service, add request fixtures for the two missing condition modes, a two-column interval condition, and the four refusals, read the numbers tests assert from the captured fixtures, and fail test_wire_contract.py when a fixture is not a body the document describes or the document lists a term the client does not read; split contract.py into a contract package grouped by concern; and document the compatibility rule, the new fields and functions, and how to follow a runner release in the README, the API reference, AGENTS.md, and CONTRIBUTING.md
- Send tables with JointFMClient.predict_table, build_table_payload, and build_table_payload_from_dataframe, which list context rows and query rows and name the cells to predict in requested_cells whatever their columns' roles, and parse their answers into TableMeanResult, TableSampleResult, TableQuantileResult, and TableLogProbResult, refusing a deployment without the unordered time index mode before the round trip (require_table_support), accept health metadata that advertises a subset of KNOWN_TIME_INDEX_MODES and KNOWN_QUERY_MODES, the complete query mode included, instead of requiring the exact lists, so the client no longer refuses the health of a deployment that answers tables or completions, test both with fixtures captured from a running service, and document tables in the README's Predictive Modes section and the API reference

### Fix

- Stop refusing a forecast plan with fewer columns than min_series in plan_forecast_columns, because min_series is the fewest columns a training sample carried and limits no request, so any width from one column up to max_series plans, and say so in DataGenerationCapabilities and the API reference

## v0.16.2 (2026-11-21)

## v0.16.1 (2026-11-20)

### Feat

- Average permutation feature importance over n_repeats shuffles per feature and demonstrate it on a synthetic history with a known driver and a placebo column

## v0.16.0 (2026-11-09)

### Feat

- add stats task to display lines added and removed by commits over various timeframes

## v0.15.0 (2026-10-29)

## v0.14.0 (2026-10-22)

### Feat

- Updating CUDA (#35)

## v0.13.1 (2026-10-21)

## v0.13.0 (2026-10-16)

### Feat

- Speak service schema v6, add leak guard (#23)

### Fix

- Isolate tests from the calling git process's environment (#24)

## v0.12.0 (2026-10-13)

### Feat

- Update health payload and pool client to use instance_id and new time index encoding
- Add a local instance pool selector and name pool peers by instance_id (#22)

## v0.11.0 (2026-10-06)

### Feat

- Split pool sample forecasts across all endpoints and drop the single-request utilization stage (#20)

## v0.10.0 (2026-10-06)

### Feat

- Return forecasts as NumPy arrays and add a concurrency-aware maximum-utilization check (#19)

## v0.9.0 (2026-09-24)

### Feat

- Let each condition name its own positions and move the envelope to schema v5 (#18)
- Add the log_prob return mode and move the envelope to schema v4 (#17)

## v0.8.0 (2026-09-22)

### Feat

- Conditional queries and schema v3 (#15)

## v0.7.0 (2026-09-08)

### Feat

- Model and schema update (#14)

## v0.6.0 (2026-09-08)

### Feat

- add permutation feature importance to JointFMClient (#12)

## v0.5.0 (2026-09-08)

### Feat

- Improved version management (#13)

## v0.4.1 (2026-08-27)

### Fix

- enhance service health notebook with detailed topology descripti… (#11)
- update README and Taskfile (#9)

## v0.4.0 (2026-08-26)

### Feat

- add CLAUDE.md to document agent instructions reference
- specify uv version in CI and publish workflows, update required version in pyproject.toml

### Fix

- update AGENTS.md to clarify agent command execution and configuration comment guidelines

## v0.3.0 (2026-08-17)

### Feat

- add support for decoding strategies in health metadata (#6)

### Fix

- ensure chat editing settings are preserved in VSCode configuration

## v0.2.2 (2026-08-01)

## v0.2.1 (2026-07-28)

### Fix

- increase timeout and retry settings for transport configuration (#3)

## v0.2.0 (2026-07-28)

### Feat

- add .env file creation step in setup task

### Fix

- clarify guidelines on handling destructive git operations and temporary identifiers
- update notebook kernel display name to match version format

## v0.1.0 (2026-07-06)

### Feat

- enhance release process with pre-bump hooks and improved checks
- add GitHub Actions workflow for publishing to PyPI and authors file
- introducing commitizen chore: introducing ruff format

### Fix

- remove default_sample_count from HealthMetadata and related tests
- add copyright notice
- no unnecessary typo exceptions
- pre-commit install type

## v0.0.1 (2026-06-26)
