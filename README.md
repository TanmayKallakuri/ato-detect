# ATO Detection Engine

Account takeover (ATO) is when an attacker who already has a user's valid
credentials signs in as that user: from credential stuffing, a leaked password,
a phishing kit, or a hijacked session. The password check passes, so the abuse
has to be caught *after* login, from the shape of the login itself.

This project risk-scores individual login events for the likelihood that they
are an account takeover. For each login it looks at the user's recent history and
fires a set of behavioral signals: **velocity** (how many logins in the last
hour/day), **geovelocity / impossible travel** (did the user cross more distance
than is physically possible in the elapsed time), **device change** (new device
type, OS, browser, or network), and **behavioral anomaly** (off-pattern hour,
unusual round-trip latency, failed attempts). Each login gets a continuous risk
score, a band (low / medium / high), and a list of the signals that drove it.

**Scope, stated plainly:** this is a research and portfolio project. It is a
detection-and-scoring engine, not a full production identity stack. It does not
handle authentication, MFA, session management, or password storage; it produces
a risk signal that such a system would consume. See
[THREAT_MODEL.md](THREAT_MODEL.md) for what it does and does not defend against.

---

## Dataset

The engine is designed around the public **"Login Data Set for Risk-Based
Authentication"** (Wiefling et al., 2022): roughly **33 million real login
attempts** with real labels, including the ground-truth `Is Account Takeover`
column this project targets.

- Kaggle: https://www.kaggle.com/datasets/dasgroup/rba-dataset
- Mirror: https://github.com/das-group/rba-dataset
- Zenodo: record 6782156 (https://zenodo.org/record/6782156)

The defining property of this data is **severe class imbalance**: account-takeover
positives are far below 1% of all logins. This shapes every design and evaluation
choice below, including the choice of headline metric.

The real CSV is **not committed** to this repo (it is large and requires Kaggle
authentication). Download it yourself:

```sh
kaggle datasets download -d dasgroup/rba-dataset -p data/raw --unzip
```

The loader expects the file at `data/raw/rba-dataset.csv`. If it is absent, the
loader prints these download instructions and exits cleanly. **No Kaggle
credentials are read or stored by this project** — the Kaggle CLI handles its own
token (`python scripts/download_help.py` prints the same guidance offline).

> **Because the real CSV is not bundled, every number in this README comes from
> the committed synthetic fixture (`data/fixtures/synthetic_logins.csv`), not the
> real RBA dataset.** The project runs end-to-end offline against that fixture.
> The fixture numbers are illustrative of the *method*, not estimates of
> real-world performance.

---

## Architecture

```
   raw login event  +  that user's recent history
                    │
                    ▼
         ┌──────────────────────┐
         │  feature engineering │   velocity, geovelocity / impossible travel,
         │  (leak-free, prior-  │   device / OS / browser / ASN change,
         │   logins-only)       │   unusual hour, RTT z-score, failed login,
         └──────────┬───────────┘   cold-start flag
                    │
                    ▼
   ┌────────────────────────────────────────────────┐
   │                  scorer                          │
   │                                                  │
   │   RuleScorer            MLScorer                 │
   │   (transparent,         ├─ unsupervised:         │
   │    weighted vote,       │    IsolationForest     │
   │    always available     └─ supervised:           │
   │    for reasons)              LogisticRegression  │
   └───────────────────────┬──────────────────────────┘
                           │  risk score in [0, 1]
                           ▼
                  ┌──────────────────┐
                  │ tuned threshold  │   medium ≥ 0.40,  high ≥ 0.70
                  └────────┬─────────┘
                           ▼
              risk band: low / medium / high
                           │
                           ▼
                   POST /score  (HTTP API)
```

Features are computed from a user's **strictly earlier** logins only, so no
feature can depend on the current or any future row. The rule scorer is always
kept alongside whichever scorer is primary, so every verdict carries readable
`reasons` even when an ML model produces the score.

---

## Quickstart

The Makefile targets are for reviewers on Linux/Mac. This was developed on
Windows, which has no `make`; the equivalent direct commands are shown beside
each target. The virtualenv lives at `.venv` (Windows interpreter:
`.venv\Scripts\python.exe`; Linux/Mac: `.venv/bin/python`).

| Step    | Make (Linux/Mac)  | Windows (direct command)                                          |
|---------|-------------------|------------------------------------------------------------------|
| setup   | `make setup`      | `python -m venv .venv` then `.venv\Scripts\pip install -r requirements.txt` and `.venv\Scripts\pip install -e .` |
| data    | `make data`       | `.venv\Scripts\python -m ato_detect.data_loader --sample-rows 50000 --stratified` |
| eval    | `make eval`       | `.venv\Scripts\python scripts\run_eval.py`                        |
| serve   | `make serve`      | `.venv\Scripts\python -m uvicorn ato_detect.service.api:app --reload` |
| test    | `make test`       | `.venv\Scripts\python -m pytest`                                  |
| lint    | `make lint`       | `.venv\Scripts\python -m ruff check .`                            |

`make data` is only meaningful once the real CSV is downloaded; `eval`, `serve`,
and `test` all run against the committed fixture with no download.

### Scoring a login

Start the service (`make serve` or the Windows command above), then POST a login
event together with that user's recent history. The example below is an
established user whose history is US / desktop, followed by a login from Russia
about 2.5 hours later on a new mobile device with a failed attempt:

```sh
curl -X POST http://127.0.0.1:8000/score -H "Content-Type: application/json" -d '{
  "event": {"user_id": 4242, "login_timestamp": "2024-03-02 11:30:00.000", "ip_address": "198.51.100.23", "country": "RU", "region": "Moscow", "city": "Moscow", "asn": 60068, "user_agent": "Mozilla/5.0 (Linux; Android 13) Chrome/119.0 Mobile", "os_name": "Android 13", "browser": "Chrome 119.0", "device_type": "mobile", "login_successful": false, "round_trip_ms": 311.0},
  "history": [
    {"user_id": 4242, "login_timestamp": "2024-03-01 09:14:00.000", "ip_address": "203.0.113.7", "country": "US", "region": "California", "city": "San Jose", "asn": 15169, "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/122.0", "os_name": "Windows 10", "browser": "Chrome 122.0", "device_type": "desktop", "login_successful": true, "round_trip_ms": 42.5}
  ]
}'
```

Response:

```json
{
  "risk_score": 0.9999999946520879,
  "risk_band": "high",
  "reasons": [
    "impossible_travel (+0.26)",
    "new_country_for_user (+0.17)",
    "failed_login (+0.13)",
    "new_device_type_for_user (+0.10)",
    "new_asn_for_user (+0.10)",
    "new_os_for_user (+0.07)",
    "new_browser_for_user (+0.07)"
  ],
  "scorer": "ml_supervised"
}
```

The score here is `~1.0` (0.9999999946...). The `reasons` come from the
transparent rule signals — the explainability layer — and accompany whichever
model produced the score; each `(+x.xx)` is that signal's share of the rule
score. `scorer` names the model that produced `risk_score`.

Liveness check:

```sh
curl http://127.0.0.1:8000/health
# {"status": "ok", "model_loaded": true, "scorer": "ml_supervised"}
```

A batch endpoint, `POST /score/batch`, takes `{"items": [ ...ScoreRequest... ]}`
and returns one verdict per item in request order.

---

## Results

The three scorers were evaluated on a **time-ordered** train/test split: the
model trains on earlier logins and is evaluated on later ones, which mirrors how
detection runs in practice (you only ever have the past). Precision, recall, and
F1 are reported at each scorer's own F1-tuned threshold.

> **All values below are from the synthetic fixture, not the real RBA dataset.**
> The fixture is built with deliberately overlapping, non-trivially-separable
> classes so the pipeline is exercised on a hard problem; the absolute numbers
> are illustrative of the method only. Train rows: 3,568 (39 positives). Test
> rows: 1,530 (16 positives).

| Scorer            | PR-AUC | ROC-AUC | Precision\* | Recall\* | F1\*   |
|-------------------|--------|---------|-------------|----------|--------|
| rule              | 0.2401 | 0.8306  | 0.40        | 0.25     | 0.3077 |
| ml_unsupervised   | 0.2673 | 0.8530  | 0.75        | 0.1875   | 0.30   |
| **ml_supervised** | **0.3280** | 0.8582 | 0.4545  | 0.3125   | 0.3704 |

\* at each scorer's F1-tuned threshold (rule 0.35, ml_unsupervised 0.80,
ml_supervised 0.85).

The supervised logistic-regression scorer has the best PR-AUC (**0.328**) — the
metric that matters most under heavy imbalance (see the next section).

![Precision-Recall curve](reports/pr_curve.png)

![ROC curve](reports/roc_curve.png)

### Threshold sweep (ml_supervised)

Tuning the threshold trades false-positive load against coverage. `flagged` is
the alert volume (logins flagged at that threshold) out of 1,530 test logins;
`flagged_rate` is that as a fraction. Lower the threshold and you catch more
attacks but bury analysts in false positives; raise it and the alert queue is
clean but you miss attacks.

| Threshold | Precision | Recall | Flagged | Flagged rate |
|-----------|-----------|--------|---------|--------------|
| 0.1       | 0.0182    | 0.875  | 770     | 50.33%       |
| 0.2       | 0.0376    | 0.8125 | 346     | 22.61%       |
| 0.3       | 0.0586    | 0.8125 | 222     | 14.51%       |
| 0.4       | 0.0923    | 0.75   | 130     | 8.50%        |
| 0.5       | 0.1124    | 0.625  | 89      | 5.82%        |
| 0.6       | 0.1429    | 0.50   | 56      | 3.66%        |
| 0.7       | 0.175     | 0.4375 | 40      | 2.61%        |
| 0.8       | 0.3333    | 0.3125 | 15      | 0.98%        |
| 0.9       | 0.4444    | 0.25   | 9       | 0.59%        |

Reading this table is the actual triage decision: at 0.1 you catch ~88% of
attacks but flag half of all logins; at 0.9 you flag well under 1% of logins but
catch only a quarter of attacks. Real-world numbers on the real dataset will
differ — this is the *shape* of the tradeoff, on the fixture.

---

## Why PR-AUC over accuracy

When positives are far below 1% of logins, accuracy is meaningless: a classifier
that predicts "never an attack" scores over 99% accuracy while catching zero
attacks. **ROC-AUC** is also optimistic under heavy imbalance, because the true
negatives — the vast majority of logins — dominate the false-positive-rate axis
and make the curve look good even when precision on the rare class is poor.

**Precision-Recall AUC** ignores true negatives and focuses on the rare positive
class and the precision/recall tradeoff that actually drives alert triage. This
project's own numbers show the gap concretely: on the *same* predictions, ROC-AUC
sits at a healthy-looking **~0.83–0.86** across all three scorers, while PR-AUC
is much lower at **~0.24–0.33**. The ROC number flatters the model; the PR number
is the honest one. That is why PR-AUC is the headline metric here.

---

## Limitations and caveats

- **Synthetic-fixture numbers only.** Every metric above is from generated data,
  not real adversaries. The classes are synthetic, so the absolute metrics are
  illustrative of the method, not predictions of real-world performance.
- **No adversary adaptation or evasion modeling.** The fixture does not contain
  an attacker who deliberately mimics normal behavior to dodge the signals; a
  real attacker will.
- **Cold start.** A user's first-ever login has no history, so it is scored with
  neutral defaults and an `is_first_login` flag. Under the trained model a cold
  start can itself read as elevated risk, because every signal ("new country",
  "new device", "new ASN", ...) is true by definition for a first login. This is
  a known tension, not a bug — see THREAT_MODEL.md for how it is framed.
- **Coarse geolocation.** The geo layer uses country-centroid great-circle
  distances. There are no city-level coordinates and no live IP geolocation at
  runtime, so impossible-travel is detected at country granularity only. A hop
  within one large country is invisible to it.

### What would change for production

- A real **historical feature store** (recent per-user history served at low
  latency) instead of history passed in the request.
- **Streaming** ingestion and scoring rather than batch evaluation.
- **Label feedback loops** from analyst review and confirmed takeovers, feeding
  **periodic retraining**.
- **Drift monitoring** on both inputs and score distributions.
- Serving the **unsupervised** model where ground-truth labels are unavailable
  (the common real case), with the supervised model used where labels exist.

---

## License and author

MIT. See [LICENSE](LICENSE). Author: Tanmay Kumar Kallakuri.
