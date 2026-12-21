# JointFM 2 Notebooks

Each notebook demonstrates one capability that a JointFM 2 deployment has and a JointFM 1 deployment lacks. Every notebook checks the health advertisement first and stops with a clear message on a deployment of another generation; the SDK itself refuses these requests before sending them to a JointFM 1 deployment. The notebooks one folder up run on both generations ([../README.md](../README.md)).

| Notebook | Capability | SDK surface |
|---|---|---|
| `column_modalities.ipynb` | Binary, categorical, ordinal, count, and time-value columns beside numeric ones, forecast jointly | `count_columns`, `categorical_mappings`, `ordinal_mappings`, the column's pandas dtype |
| `column_roles.ipynb` | The roles `known_dynamic` and `past_dynamic` beside `target` and `feature` | `column_roles`, `known_dynamic_columns`, `past_dynamic_columns` |
| `nullable_columns.ipynb` | A column whose empty cell is an observed state, forecast with its probability | `nullable_columns` |
| `missing_history_cells.ipynb` | Gaps in the history, and columns recorded on their own clocks | NaN in a data frame, `history_missing_cells` |
| `known_future_values.ipynb` | A forecast conditioned on covariate values known at the query times | `query_rows` |
| `class_probabilities.ipynb` | The probability of each class of a binary, categorical, or ordinal cell | `return_mode="probabilities"` |
| `tables.ipynb` | Unordered rows: predict, sample, and score cells of new rows from context rows | `predict_table(...)` |
| `history_completion.ipynb` | Fill in, or check, cells inside the history | `complete_history(...)` |
| `column_representations.ipynb` | Mark a column as a level, log level, simple return, log return, or difference | `representations` |
| `irregular_times.ipynb` | A history read at uneven times and query times at any spacing, as timestamps and as elapsed hours | `time_index_mode`, `time_column`, `query_times` |

## What a deployment must advertise

The notebooks read these fields of the deployment's `/healthz` answer: `generation` `jointfm-2`; `complete` among `supported_query_modes` for completion; `probabilities` among `supported_return_modes` for class probabilities; `unordered` among `supported_time_index_modes` for tables; and `representation` among `supported_metadata_traits` for representations.

Select a JointFM 2 deployment in `.env` as [../README.md](../README.md#choosing-the-deployment) describes, or run the folder headless:

```bash
task notebooks:run SELECTOR=JOINTFM_DEPLOYMENT_ID VALUE=<id> NOTEBOOKS="$(ls notebooks/jf2/*.ipynb)"
```
