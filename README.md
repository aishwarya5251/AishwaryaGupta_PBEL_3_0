# AI-Powered Financial Fraud Detection — MVP

A working FastAPI + dashboard MVP built from your existing notebooks/model,
scoped down from the full spec (Next.js/Postgres/JWT/WebSockets/etc.) so what
ships here actually runs. See "What's not built yet" below for the path to
the fuller stack.

> **Note on this pass:** this sandbox has no network access, so the new
> `shap` dependency and the SHAP/gzip/cache code below were written and
> syntax-checked (`py_compile`) but not `pip install`ed or run against a
> live server — unlike the original MVP backend, which was booted and hit
> end-to-end. The frontend perf changes (lazy Chart.js, preconnects) were
> verified by extracting and syntax-checking the inline JS, and don't touch
> anything that needs a server to validate. Run `pip install -r
> requirements.txt && pytest ../tests/test_api.py -v` locally to confirm the
> new endpoints before relying on them.

## What's actually in your repo (found by inspection)

- 5 notebooks, all variants of the same LightGBM fraud pipeline
  (baseline / outlier suppression / feature selection / combinations).
- `fraud_model.pkl` — a fitted `LGBMClassifier`, 30 features
  (`Time`, `V1`–`V28`, `Amount`), traced back to
  `creditcard_-_with_outlier_suppression.ipynb`.
- A broken `app.py` (Streamlit) that references a hardcoded relative model
  path and doesn't actually run predictions.
- `MachineLearningModels.py` / `DeepLearningModels.py` — shared training
  helpers used across notebooks.

## Bug found: the shipped model is the worst-performing version

The notebook's own comparison table (reproduced in
`backend/artifacts/model_metadata.json`) shows:

| model | F1 | AUC |
|---|---|---|
| **LGBMClassifier_RandomOverSampler** | **0.804** | **0.898** |
| LGBMClassifier_ADASYN | 0.769 | 0.898 |
| LGBMClassifier_SMOTE | 0.725 | 0.894 |
| **LGBMClassifier_baseline (what's actually in fraud_model.pkl)** | **0.271** | **0.752** |

Cell 67 of the notebook re-fits the final saved model on the raw imbalanced
`X_train`/`y_train` instead of the RandomOverSampler-balanced data that
scored best. `fraud_model.pkl` is that baseline fit — the API surfaces this
via `/model/metrics` (`notes` field) and the dashboard's Model Info tab shows
it as a warning banner, so nobody mistakes it for the good version.

**Fix:** run `backend/train_pipeline.py` against the real dataset (see below).

## Second issue: the Amount scaler was never saved

The notebook fits a `StandardScaler` on the `Amount` column inline and never
persists it — only the model was saved. Without the original
`creditcard.csv` I can't legitimately reconstruct those exact mean/std
values, so I didn't fake them.

What's shipped instead:
- IQR outlier-clipping bounds — reproduced exactly from the notebook's
  printed output, so that part is faithful.
- Amount scaling — skipped by default ("demo mode"). The API and dashboard
  both flag every response with `demo_mode: true` when this is the case, so
  it's never silently wrong.
- `backend/train_pipeline.py` retrains the whole pipeline correctly from
  scratch (fixes the leakage bug too — bounds/scaler are now fit on the
  train split only) and writes a real scaler artifact. Once that's run,
  `demo_mode` flips to `false` automatically.

## Running it

### Locally
```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# in another terminal
cd frontend
python -m http.server 3000
```
Open `http://localhost:3000`, point the "API" field at `http://localhost:8000` (default).

### Docker
```bash
docker compose up --build
```
Backend on `:8000` (docs at `/docs`), frontend on `:3000`.

### Tests
```bash
cd backend
pytest ../tests/test_api.py -v
```
7 tests, all passing against the live model artifact (health, single/batch/CSV
predict, validation errors, metrics).

### Retraining with the real dataset (recommended before real use)
```bash
cd backend
python train_pipeline.py --csv /path/to/creditcard.csv
```
Downloads: Kaggle "Credit Card Fraud Detection" (`mlg-ulb/creditcardfraud`) —
not included here, ~150MB, needs a Kaggle account.
This overwrites `artifacts/fraud_model.pkl`, adds `artifacts/amount_scaler.pkl`,
and updates the metrics in `model_metadata.json` with real numbers from the fix.

## API surface

| Endpoint | What it does |
|---|---|
| `GET /health` | model loaded? demo mode? |
| `GET /model/metrics` | precision/recall/F1/AUC + any known issues |
| `GET /model/comparison` | full notebook comparison table |
| `GET /model/feature-importance` | LightGBM's own split-based feature importances (not SHAP) |
| `POST /predict` | single transaction → probability |
| `POST /predict/batch` | list of transactions → probabilities |
| `POST /predict/explain` | single transaction → real SHAP (TreeExplainer) values, top contributing features |
| `POST /predict/csv` | upload CSV → summary stats + histogram + 50-row preview |
| `POST /predict/csv/download` | upload CSV → full scored CSV streamed back, all rows |

Interactive docs at `/docs` (Swagger) once the server's running.

`shap==0.46.0` is in `backend/requirements.txt`. It's a heavy dependency, so
the `TreeExplainer` is built lazily on the first call to `/predict/explain`
rather than at startup — `/health` and everything else stays fast even if a
client never touches that endpoint.

**Caveat carried over from the bug above:** until `train_pipeline.py` is run,
`/predict/explain` explains the *currently shipped* baseline model — the one
`/model/metrics` already flags as the worst-performing variant. The SHAP
values are real, but they're explaining a weak model's reasoning, not the
RandomOverSampler model's. Retrain first if the explanations need to be
representative of production-quality behavior.

## Dashboard

Single-file (`frontend/index.html`), no build step — vanilla JS + Chart.js
from CDN, so it just works when opened against a running backend (no
`npm install` required). Five views:

- **Overview** — model metrics + comparison chart.
- **Upload & Score** — CSV drag-drop, fraud-rate KPIs, probability histogram,
  fraud/safe donut, 50-row results table, and a **"Download full scored
  CSV"** button (streams every row via `/predict/csv/download`, not just the
  preview). Click any row in the preview table to send it straight to
  Explainability.
- **Single Transaction** — manual form (all 30 features), "fill sample
  values" button.
- **Explainability** — global feature importance
  (`/model/feature-importance`, LightGBM's own split-based ranking) plus
  real per-transaction SHAP explanations (`/predict/explain`): a diverging
  bar chart showing which features pushed the score up (amber) or down
  (teal), sorted by impact. Feeds off whatever's currently in the Single
  Transaction form, or a row picked from an uploaded CSV.
- **Model Info** — the bug writeup above, rendered live from the API.

### Performance pass

Concrete, load-time changes made in this round:

- **Chart.js is no longer render-blocking.** It was a `<script>` tag in
  `<head>` before, so the browser had to fetch and parse a ~200KB library
  before painting anything. It's now fetched lazily by a `loadChartJS()`
  helper right before the first chart is actually drawn (Overview loads on
  page load; Upload's charts load on first CSV score) — the sidebar, ticker,
  and nav paint immediately instead of waiting on it.
- **Missing font preconnect fixed.** `fonts.googleapis.com` was preconnected
  but not `fonts.gstatic.com` (the actual host serving the font files), so
  the browser was opening that connection cold. Added, plus a preconnect for
  the Chart.js CDN so its lazy fetch doesn't pay a fresh DNS/TLS handshake.
- **Gzip compression on the API** (`GZipMiddleware`, `backend/app/main.py`).
  Compresses any JSON/CSV response over ~1KB — meaningfully cuts transfer
  time for `/model/comparison`, `/predict/csv`, and `/predict/csv/download`
  on anything slower than localhost, for effectively free CPU cost.
- **Cache-Control on static-ish GET endpoints.** `/model/metrics`,
  `/model/comparison`, and `/model/feature-importance` only change when the
  server restarts (after a retrain), so they now send
  `Cache-Control: public, max-age=300` instead of being re-fetched on every
  reconnect.

What wasn't touched: `/predict`, `/predict/batch`, `/predict/csv`,
`/predict/explain` stay uncached (they're not idempotent-cacheable — each
call can return a different result for different input). The Next.js
frontend described in earlier notes was never actually exported/zipped, so
it doesn't exist in this repo to optimize — see "What's not built yet."

## What's not built yet (from your original spec)

Deliberately out of scope for this pass — flagging honestly rather than
shipping broken stubs:

- **Next.js/TypeScript/Shadcn frontend** — a fuller build of this was
  attempted in an earlier session but was never exported/zipped, so it
  doesn't exist in any repo state I can pull from — it would need to be
  rebuilt from scratch. This sandbox also has no network access (`npm
  install` / `pip install` both fail — confirmed by testing), so a from-
  scratch Next.js rebuild here couldn't be installed, type-checked, or run,
  same constraint as the SHAP/gzip work below. The plain-HTML dashboard
  stays the only frontend that's actually been booted and hit end-to-end.
  Happy to rebuild the Next.js version next if you want it despite that —
  just flag it and I'll be upfront each time something can't be verified.
- **Postgres + SQLAlchemy** — no persistence yet; predictions aren't stored.
  Needed for prediction history / audit trail.
- **JWT auth, RBAC, rate limiting** — API is currently open. Needed before
  any real deployment.
- **WebSockets / real-time monitoring** — not started.
- **CI/CD, Docker Compose for Postgres, Render/Railway configs** — not
  started.
- **CatBoost, XGBoost variants** — only the existing LightGBM model is
  served; the notebook's CNN/RNN/ANN/LSTM results are documented in
  `model_metadata.json` but not deployed (would need TensorFlow serving
  infra, different tradeoff).

Happy to build any of these next — just say which piece matters most.
