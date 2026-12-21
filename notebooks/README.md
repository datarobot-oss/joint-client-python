# Example Notebooks

Each notebook demonstrates one capability of a JointFM deployment in isolation, on small checked-in or synthetic data. The notebooks in this folder run against a JointFM 1 and a JointFM 2 deployment alike; [jf2/](jf2/README.md) holds the capabilities only JointFM 2 has.

| Notebook | Capability | JointFM 1 | JointFM 2 |
|---|---|---|---|
| `service_health.ipynb` | Read the health advertisement of every configured instance | yes | yes |
| `max_utilization.ipynb` | Fill every request slot with the largest admitted request, with a PASS or FAIL verdict | yes | yes |
| `predict_json.ipynb` | Build a raw JSON payload and submit it through `predict(...)` | yes | yes |
| `forecast_mean.ipynb` | Mean forecast | yes | yes |
| `forecast_samples.ipynb` | Joint sample paths | yes | yes |
| `forecast_quantiles.ipynb` | Quantile forecast | yes | yes |
| `forecast_log_prob.ipynb` | Score held-out observations by their log probability | yes | yes |
| `forecast_condition.ipynb` | Conditional forecasts: equality and interval conditions, ranked candidates | yes | yes |
| `forecast_skipped_grid.ipynb` | A weekday-only history with datetime, day-number, and row-count time axes | yes | yes |
| `forecast_csv.ipynb` | The `jointfm-client forecast-csv` command | yes | yes |
| `feature_importance.ipynb` | Permutation feature importance with a placebo column | yes | yes |
| `pandas_result_conversion.ipynb` | Tidy, wide, and NumPy forms of a parsed answer, without a service call | yes | yes |

`history.csv` holds the 100-row finance history several notebooks share; its size fits the envelope of either generation, and `plan_forecast_columns(...)` checks each request against the deployment's `data_generation` envelope before sending it.

## Choosing the deployment

Every notebook builds its client with `JointFMClient.from_env()`, which reads exactly one deployment selector from `.env` in the repository root (see `.env.sample`). Switch between deployments by keeping one selector line active and commenting out the other:

```bash
# A pool of JointFM 1 deployments, used together
JOINTFM_DEPLOYMENT_IDS=<deployment-id-1>,<deployment-id-2>
# One JointFM 2 deployment
# JOINTFM_DEPLOYMENT_ID=<deployment-id>
```

Restart the notebook kernel after the switch, since the client caches the health advertisement. Every service notebook prints the instance IDs it used, so a saved run names the deployment that produced it.

## Running every notebook

`task notebooks:run` runs notebooks headless and prints OK or FAIL per notebook. Its selector overrides `.env` for that run only:

```bash
task notebooks:run SELECTOR=JOINTFM_DEPLOYMENT_IDS VALUE=<id-1>,<id-2>
task notebooks:run SELECTOR=JOINTFM_DEPLOYMENT_ID VALUE=<id> NOTEBOOKS="notebooks/jf2/tables.ipynb"
```

Each run sends real requests and spends GPU time on the deployment; `max_utilization.ipynb` sends the largest requests the deployment admits.
