# CodeRisk AI

Leakage-free temporal defect risk scoring and explainability for Python repositories.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run the FastAPI Backend

```bash
uvicorn backend.api.main:app --reload
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

### Endpoints

- `GET /health` — service health check (`{"status": "ok"}`)
- `POST /analyze` — validate a GitHub repository URL (`{"repo_url": "https://github.com/<owner>/<repo>"}`), queue background ingestion/training/ranking, and return `202` with `job_id`
- `GET /jobs/{job_id}` — poll job `status`, pipeline `stage`, and sanitized `error`
- `GET /repos` — list analyzed repositories and their latest completed `job_id`
- `GET /repos/{repo_id}/risk?top=50` — top ranked risky files, within-repo `risk_percentile` (`high` / `medium` / `low`), SHAP reasons, and risky functions

## Tests

```bash
pytest -v
```

## Evaluation Results

> Generated automatically from `docs/results/*.json` by `python scripts/make_results.py` and verified by `python scripts/check_results.py`. No metric or timing number in this section is typed by hand; full tables are in [docs/RESULTS.md](docs/RESULTS.md) and claim audits are in [docs/CLAIMS.md](docs/CLAIMS.md).

<!-- RESULTS:START -->
_Schema v5 (`label_config_hash=e91849e8`) — all metrics rounded to 3 decimals._

### File-Level & Cross-Repo Defect Models

| Study / Model | Metric | Value (95% CI) | Comparison vs Baseline | Diff (95% CI) | Direction |
| --- | --- | --- | --- | --- | --- |
| `requests` (`xgboost_mono`) | ROC-AUC | 0.828 [0.776, 0.874] | `xgboost_mono vs nloc_only` | -0.005 [-0.033, +0.020] | **not significant** |
| `requests` (`xgboost_mono`) | ROC-AUC | 0.828 [0.776, 0.874] | `xgboost_mono vs random` | +0.413 [+0.328, +0.503] | **model better** |
| `rich` (`xgboost_mono`) | ROC-AUC | 0.792 [0.744, 0.847] | `xgboost_mono vs nloc_only` | -0.028 [-0.086, +0.035] | **not significant** |
| `rich` (`xgboost_mono`) | ROC-AUC | 0.792 [0.744, 0.847] | `xgboost_mono vs random` | +0.229 [+0.126, +0.325] | **model better** |
| `pooled` (`per_repo_xgboost_small`) | Macro ROC-AUC | 0.729 | `per_repo_xgboost_small vs random` | +0.291 [+0.219, +0.362] | **model better** |
| `pooled` (`per_repo_xgboost_small`) | Macro ROC-AUC | 0.729 | `per_repo_xgboost_small vs nloc_only` | -0.017 [-0.050, +0.014] | **not significant** |
| `pooled` (`pooled_xgboost`) | Macro ROC-AUC | 0.696 | `pooled xgboost vs nloc_only` | -0.040 [-0.079, +0.010] | **not significant** |
| `pooled` (`pooled_logistic`) | Macro ROC-AUC | 0.716 | `pooled logistic vs nloc_only` | -0.029 [-0.058, -0.001] | **model worse** |
| `pooled` (`pooled_xgboost`) | Macro ROC-AUC | 0.696 | `pooled xgboost vs per-repo xgboost` | +0.030 [-0.028, +0.085] | **not significant** |
| `strict` (10B tail, ok=0) | ROC-AUC | nan (insufficient) | `xgboost_small vs nloc_only` | nan | **not significant** |
| `strict_walkforward` (10B-2 Cond A) | Macro ROC-AUC | 0.674 [0.624, 0.726] | `xgboost_small vs nloc_only` | -0.089 [-0.129, -0.050] | **model worse** |

### Pull Request / Commit Backtest (`v2`, 7 Repositories)

- **Shipped PR scorer:** `jit` | **Status:** `partially validated` (did not beat: `max_file_nloc, touched_files_prior_bugfixes, churn_touched_files_90d`)
- **Pooled ROC-AUC / PR-AUC:** `0.721 [0.688, 0.752]` / `0.690 [0.640, 0.737]`
- **Heuristic Percentile Levels (`High >= 90th`, `Low < 70th`):** High rate `0.750 [0.670, 0.817]` vs Low rate `0.367 [0.332, 0.404]` | **High/Low ratio:** `2.041 [1.790, 2.320]`

| Baseline Compared (`jit`) | Mean Diff ROC-AUC | 95% CI | Direction |
| --- | ---: | --- | --- |
| `size_baseline` | +0.117 | [+0.082, +0.154] | **model better** |
| `files_baseline` | +0.141 | [+0.107, +0.174] | **model better** |
| `max_file_nloc` | +0.028 | [-0.008, +0.065] | **not significant** |
| `max_file_ccn` | +0.051 | [+0.015, +0.090] | **model better** |
| `touched_files_prior_bugfixes` | +0.013 | [-0.018, +0.042] | **not significant** |
| `author_experience` | +0.259 | [+0.214, +0.298] | **model better** |
| `churn_touched_files_90d` | -0.006 | [-0.039, +0.027] | **not significant** |

> Note: `author_experience` alone scores below chance (ROC-AUC `0.462 [0.429, 0.497]`, opposite to the classic direction), so wins against it are not counted as model value.

### Dataset Mining Throughput (7 Repositories)

- **Warm cached rebuild time:** mean `1.466 s` | max `2.469 s` | total `10.265 s` across `22522` rows.
<!-- RESULTS:END -->

## Known Limitations

- **File-level labels & function heuristic:** The XGBoost model is trained on file-level post-cutoff bug-fix labels, so SHAP values explain the file-level risk score. The per-function breakdown ranks functions using a transparent complexity/size heuristic (`ccn`, `nloc`, `parameter_count`), not a second trained model.
- **In-process background jobs:** FastAPI `BackgroundTasks` runs analysis inside the API server process, so active or queued jobs vanish if the server restarts. That is acceptable for local/portfolio usage; a production deployment should offload jobs to a persistent task queue such as RQ or Celery.
- POST /analyze is unauthenticated and not rate limited; run it locally only.
- **New files in pull requests:** Newly added files have no prior commit or bug-fix history at the base commit, so they are scored using structural complexity from `head_sha` with zeroed history/churn features and the lookback recency sentinel.
- **PR risk scorer & triage status:** Phase 10C Amendment A1 (`docs/results_pr_backtest_v2.md`) evaluated PR scorers on the outcome **a later bug-fix commit touching one of the same files within 90 days** (never claiming that the change itself introduced a defect). Level cut-offs (`High`, `Medium`, `Low` percentiles of repository score history) are **heuristic**. See the generated summary above for exact metrics, direction against every baseline, and validation status.
- **First-run GitHub Action training:** When no cached model exists for the target repository, the Action trains a per-repo model strictly from commits reachable at `base_sha` on the first run and caches the artifacts under `data/models/` for subsequent PR runs.
