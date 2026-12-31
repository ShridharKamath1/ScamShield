# ScamShield — Intelligent SMS Scam Detection & Risk Analysis System

ScamShield is a full-stack, offline-first SMS fraud and smishing detection application combining adversarial text normalization, calibrated ensemble machine learning, deterministic URL/behavioral cybersecurity heuristics, local feature attribution, privacy-first SQLite persistence, and a high-contrast web dashboard.

> **Disclaimer:** ScamShield predictions are **probabilistic risk signals** combining statistical ML models with deterministic offline rules. They are not guarantees of safety or mathematical proof of fraud. Always verify urgent financial, account, delivery, or OTP requests directly through official channels.

---

## 1. Key Capabilities

- **Adversarial NLP De-obfuscation:** NFKC Unicode normalization, zero-width/invisible character stripping, Cyrillic/Greek homoglyph mapping, defanged URL normalization (`hxxp://`, `[.]`), spaced/punctuated word collapse (`B @ n k` → `bank`, `v-e-r-i-f-y` → `verify`, `o t p` → `otp`), inline leetspeak handling, and canonical entity tokens (`tokurl`, `tokphone`, `tokmoney`, `tokotpcode`, `tokemail`).
- **Calibrated Ensemble ML:** Word `(1, 2)` + character-within-word `(3, 5)` TF-IDF `FeatureUnion` inside leak-free scikit-learn `Pipeline`s combining **Multinomial Naive Bayes**, **Logistic Regression**, and **Calibrated Linear SVM** via soft voting.
- **Offline, Non-Executing URL & Sender Analysis:** Static lexical inspection only — zero outbound HTTP requests, DNS lookups, or rendering. Detects URL shorteners, raw IPv4 URLs, non-standard ports, excessive subdomains, punycode (`xn--`), high-risk TLDs, brand lookalike/typosquatting domains, defanged links, and configurable allowlist/blocklist overrides.
- **Behavioral & Linguistic Risk Rules:** Identifies urgency/deadlines, account suspension threats, OTP/MFA harvesting, credential/KYC requests, prize/refund/job lures, payment/toll/parcel demands, impersonation cues, high-risk callback patterns, and explicit protective 2FA wording (`do not share this code`).
- **Explainability (ML vs. Heuristics Separated):** Local TF-IDF × linear coefficient log-odds attribution from the fitted Logistic Regression member inside the ensemble is explicitly separated from deterministic URL/phone/rule triggers.
- **Privacy-First Persistence:** SQLite (SQLAlchemy 2.x) stores only a redacted preview (masking URL paths/query tokens, emails, phones, card numbers, and OTP codes) plus a SHA-256 hash by default. Raw SMS storage requires explicit opt-in (`STORE_RAW_MESSAGES=true`).
- **Interactive Cybersecurity Dashboard:** Overview KPIs, Message Analyzer with sample presets and SVG risk gauge, searchable/filterable Analysis History, Chart.js telemetry & real ML evaluation views, and integrated Swagger UI (`/docs`).

---

## 2. Project Architecture

```text
ScamShield/
├── backend/
│   ├── main.py                  # FastAPI app, lifespan model loader, CORS, security headers, static UI
│   ├── config.py                # Pydantic Settings environment configuration
│   ├── routes/
│   │   └── analysis.py          # REST API endpoints (/api/*)
│   ├── services/
│   │   ├── redaction.py         # SHA-256 hashing & PII/token redaction
│   │   └── history_service.py   # SQLAlchemy 2.x CRUD, filtering & telemetry aggregations
│   ├── schemas/
│   │   └── analysis.py          # Pydantic v2 request/response contracts
│   ├── database/
│   │   ├── models.py            # AnalysisRecord ORM model
│   │   └── session.py           # Engine (WAL mode) & session factory
│   └── ml_engine/
│       ├── preprocessing.py     # Adversarial normalization & obfuscation cue detection
│       ├── dataset.py           # UCI SMS downloader, validation, optional --augment, grouped splits
│       ├── train.py             # CV tuning, calibration, soft-voting ensemble, Joblib serialization
│       ├── evaluate.py          # Binary metrics, F2 threshold tuning, ROC/PR curve sampling
│       ├── risk_analyzer.py     # Offline URL/phone heuristics, behavioral rules, hybrid scoring
│       ├── explainability.py    # Local linear/NB attribution & separated explanation builder
│       └── predict.py           # Singleton startup predictor orchestrating the full pipeline
├── data/
│   ├── raw/                     # Cached UCI SMSSpamCollection dataset
│   └── processed/               # train.csv, val.csv, test.csv, full_cleaned.csv, dataset_summary.json
├── models/
│   ├── scamshield_model.joblib  # Serialized ensemble pipeline + metadata bundle (1.48 MB)
│   ├── model_metadata.json      # Checksum, split counts, threshold, test metrics
│   ├── evaluation_metrics.json  # Augmented model benchmark, curves, confusion matrix, trade-offs
│   └── baseline_uci_metrics.json# Pure-UCI baseline benchmark (reproducible comparison)
├── frontend/
│   ├── index.html               # Single-page dashboard shell
│   ├── css/styles.css           # High-contrast dark cybersecurity theme
│   ├── js/
│   │   ├── api.js               # REST API client
│   │   ├── charts.js            # Chart.js render helpers
│   │   └── app.js               # Views, XSS-safe rendering, highlighter, modals
│   └── assets/favicon.svg       # Shield SVG favicon
├── notebooks/README.md          # Scripted reproducibility guide
├── tests/
│   ├── conftest.py              # Isolated temp SQLite & TestClient fixtures
│   ├── test_preprocessing.py    # Normalization & de-obfuscation edge cases
│   ├── test_risk_analyzer.py    # Offline URL, network-forbid guarantee, guardrails
│   └── test_ml_and_api.py       # Artifact validation, redaction, API contracts, CRUD
├── requirements.txt
├── render.yaml                  # Render deployment blueprint
├── Dockerfile                   # Optional containerized deployment
├── .env.example
└── .gitignore
```

---

## 3. Dataset & Leakage-Safe Splitting

- **Baseline Source:** [UCI SMS Spam Collection (Dataset 228)](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
  - Raw file bytes: `477,907`
  - SHA-256: `7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d`
- **Optional Modern Augmentation (`--augment`):** Adds **84** curated modern smishing and legitimate transactional SMS examples (delivery/parcel, toll, banking/KYC, OTP harvesting, prize/crypto, impersonation, obfuscated homoglyphs, and genuine 2FA OTPs) while keeping pure-UCI evaluation completely separate.
- **Deduplication & Integrity Check (augmented run):**
  - Raw rows: `5,656` (`5,572` UCI + `84` augmented)
  - Invalid/empty dropped: `0`
  - Exact duplicates detected & removed: `403`
  - Near-duplicates detected via normalized hash: `469` (`0` conflicting-label groups)
  - Deduplicated dataset: `5,253` (`4,544` ham / `709` spam — `13.5%` spam ratio)
- **Leakage-Safe Splits:** `StratifiedGroupKFold` grouped on normalized text MD5 hash (`leakage_check_passed: true`, zero overlap across splits):
  - **Train:** `3,677` (`496` spam / `3,181` ham)
  - **Validation:** `525` (`71` spam / `454` ham)
  - **Test:** `1,051` (`142` spam / `909` ham)

---

## 4. Real Model Evaluation Metrics

All metrics below are directly read from `models/baseline_uci_metrics.json` and `models/evaluation_metrics.json` on untouched held-out test splits. Decision thresholds are tuned on the validation split to maximize **F2-score** (prioritizing recall over precision) with a precision floor of `≥ 0.88`.

### Pure-UCI Baseline (`5,169` unique, `1,034` test rows)

| Model | Best Params | Thr | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC | PR-AUC | CM (TN/FP/FN/TP) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Multinomial NB | `alpha=0.1` | 0.54 | 98.45% | 93.23% | 94.66% | 93.94% | 94.37% | 0.9892 | 0.9754 | 894 / 9 / 7 / 124 |
| Logistic Regression | `C=2.0, balanced` | 0.29 | 98.07% | 89.93% | 95.42% | 92.59% | 94.27% | 0.9933 | 0.9810 | 889 / 14 / 6 / 125 |
| Calibrated Linear SVM | `C=0.25, balanced` | 0.45 | 99.03% | 97.64% | 94.66% | 96.12% | 95.24% | 0.9934 | 0.9819 | 900 / 3 / 7 / 124 |
| **Soft-Voting Ensemble** | `weights=[1,2,2]` | **0.25** | **98.65%** | **93.33%** | **96.18%** | **94.74%** | **95.60%** | **0.9936** | **0.9829** | **894 / 9 / 5 / 126** |

### Deployed Augmented Model (`5,253` unique, `1,051` test rows, `24,560` features)

| Model | Best Params | Thr | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC | PR-AUC | CM (TN/FP/FN/TP) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Multinomial NB | `alpha=0.05` | 0.71 | 97.81% | 90.48% | 93.66% | 92.04% | 93.01% | 0.9905 | 0.9692 | 895 / 14 / 9 / 133 |
| Logistic Regression | `C=1.0, balanced` | 0.57 | 98.00% | 92.91% | 92.25% | 92.58% | 92.38% | 0.9945 | 0.9773 | 899 / 10 / 11 / 131 |
| Calibrated Linear SVM | `C=0.25, balanced` | 0.48 | 98.00% | 92.31% | 92.96% | 92.63% | 92.83% | 0.9946 | 0.9774 | 898 / 11 / 10 / 132 |
| **Soft-Voting Ensemble (Deployed)** | `weights=[1,2,2]` | **0.61** | **98.29%** | **94.93%** | **92.25%** | **93.57%** | **92.78%** | **0.9946** | **0.9779** | **902 / 7 / 11 / 131** |

### Threshold Trade-off Table (Deployed Ensemble, Held-Out Test Set)

| Threshold | Precision | Recall | F1 | F2 | Missed Scams (FN) | False Alerts (FP) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 84.05% | 96.48% | 89.84% | 93.71% | 5 | 26 |
| 0.35 | 89.47% | 95.77% | 92.52% | 94.44% | 6 | 16 |
| 0.50 | 92.31% | 92.96% | 92.63% | 92.83% | 10 | 11 |
| 0.60 | 94.24% | 92.25% | 93.24% | 92.64% | 11 | 8 |
| 0.70 | 97.01% | 91.55% | 94.20% | 92.59% | 12 | 4 |
| 0.80 | 96.90% | 88.03% | 92.25% | 89.67% | 17 | 4 |

---

## 5. Deterministic Hybrid Risk Scoring Formula

Defined in `backend/ml_engine/risk_analyzer.py` and exposed in every `/api/analyze` response:

```text
ml_score        = clamp(ml_probability * 100, 0, 100)
heuristic_score = min(100, 0.45 * url_score + 0.45 * behavioral_score + 0.10 * obfuscation_score)
                  (floored at 0.85 * max(url_score, behavioral_score) when either >= 65)
risk_score      = 0.58 * ml_score + 0.42 * heuristic_score
```

**Explicit Guardrails:**
1. **Single-keyword guard:** One low-severity keyword alone without URL risk, obfuscation, or ML support (`p < 0.35`) is capped at `48.0` (cannot trigger `High`).
2. **Protective 2FA guard:** Explicit `"do not share"` / `"never ask you for"` disclaimers without risky URLs, obfuscation, or OTP-harvesting prompts dampen behavioral risk (`0.25x`) so genuine OTP messages stay `Low`.
3. **Severe URL threat floor:** Blocklisted, raw-IP, punycode, or high-severity lookalike URLs combined with social-engineering cues floor risk at `68.0` (`High`).
4. **OTP harvesting floor:** Explicit requests to share/send/forward an OTP or security code without a protective warning floor risk at `66.0` (`High`).

**Risk Bands:** `Low` (`0–34.9`), `Medium` (`35.0–64.9`), `High` (`65.0–100.0`).

---

## 6. REST API Endpoints

Interactive OpenAPI docs are served at **`/docs`** (Swagger UI) and **`/redoc`**.

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/analyze` | Validate & analyze an SMS, return verdict, sub-scores, attributions, URL/phone findings, safety actions, and persist redacted record |
| `GET` | `/api/history` | Paginated history (`page`, `page_size`, `search`, `verdict`, `risk_level`) |
| `GET` | `/api/history/{id}` | Retrieve full stored audit details for a single record |
| `DELETE` | `/api/history/{id}` | Delete a stored record |
| `GET` | `/api/dashboard/stats` | Live SQLite KPIs, detection rate, risk distribution, category breakdown, daily volume |
| `GET` | `/api/model/info` | Model metadata, dataset checksum/splits, and full evaluation report |
| `GET` | `/api/health` | Service health check returning `model_loaded`, `database_connected`, and privacy mode |

---

## 7. Local Setup & Running

```bash
cd ScamShield
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env

# Optional: re-download UCI dataset & retrain models
python -m backend.ml_engine.train            # Pure-UCI baseline
python -m backend.ml_engine.train --augment  # Deployed augmented ensemble

# Start FastAPI server + web dashboard
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Open `http://127.0.0.1:8000` for the web dashboard and `http://127.0.0.1:8000/docs` for Swagger UI.

---

## 8. Running Tests

```bash
pytest -v
```

Verified result: **22 passed** covering Unicode/zero-width/homoglyph/de-obfuscation preprocessing, offline URL/domain/allowlist/blocklist checks, zero-outbound-network guarantee (socket & urllib monkeypatched), single-keyword & protective-OTP guardrails, privacy redaction/SHA-256 hashing, model artifact loading, directional API classifications, `422`/`404` validation, and SQLite CRUD persistence.

---

## 9. Privacy & Security Design

- **Default Redacted Storage:** `STORE_RAW_MESSAGES=false` ensures raw SMS text is never saved to SQLite. Only masked previews (`[REDACTED]`, `[PHONE]`, `[EMAIL]`, `[CODE]`, `[CARD/ACCOUNT]`) and a SHA-256 hash are stored.
- **No Outbound Fetching:** URLs inside submitted SMS messages are analyzed purely as text strings—ScamShield never opens HTTP connections or resolves DNS for user input.
- **Safe Web Rendering:** All dynamic strings in the frontend are HTML-escaped prior to DOM insertion, and FastAPI returns `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: no-referrer`.
- **Parameterized Queries:** All database operations use SQLAlchemy 2.x ORM bindings with zero raw SQL interpolation.

---

## 10. Configuration Reference (`.env.example`)

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_PATH` | `./data/scamshield.db` | SQLite database file location |
| `STORE_RAW_MESSAGES` | `false` | Opt-in raw SMS storage for local debugging only |
| `MAX_MESSAGE_LENGTH` | `2000` | Maximum allowed SMS character length |
| `CORS_ORIGINS` | `http://localhost:8000,http://127.0.0.1:8000` | Comma-separated allowed CORS origins |
| `CUSTOM_ALLOWLIST_DOMAINS` | _(empty)_ | Comma-separated trusted domain overrides |
| `CUSTOM_BLOCKLIST_DOMAINS` | _(empty)_ | Comma-separated explicitly blocked domains |

---

## 11. Deployment (Render / Docker)

**Render (`render.yaml`):**
- Build command: `pip install --upgrade pip && pip install -r requirements.txt && python -m backend.ml_engine.train --augment`
- Start command: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
- Health check path: `/api/health`
- **Model Artifacts:** `models/scamshield_model.joblib` is only `1.48 MB`, so you can either commit the trained artifact directly or rebuild it during deployment via the `buildCommand` above.
- **Persistent Disk Caveat:** Render's free tier uses an ephemeral filesystem where SQLite resets across restarts/deploys. Attach a Render persistent disk mounted at `/var/data` (with `DATABASE_PATH=/var/data/scamshield.db`) on a paid plan for durable history.

**Docker (`Dockerfile`):**
```bash
docker build -t scamshield .
docker run -p 8000:8000 -e STORE_RAW_MESSAGES=false scamshield
```

---

## 12. Limitations & Future Work

- The UCI SMS Spam Collection originates primarily from 2000s UK/Singapore SMS; the `--augment` subset adds modern smishing patterns, and larger contemporary public corpora (e.g., Smishtank/localized SMS datasets) would further improve generalization.
- Because the model operates on English/Latin-transliterated text, non-English phishing messages may rely more heavily on offline URL and obfuscation heuristics.
- Future enhancements: sender-ID/STIR-SHAKEN metadata support, optional multilingual transformer tier, automated drift monitoring, and exportable incident JSON/PDF reports.
