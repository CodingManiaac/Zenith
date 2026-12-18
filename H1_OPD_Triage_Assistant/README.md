# FirstPulse OPD — Clinician-Assisting OPD Triage System (ZENITH '26 | Track HC-01)

> **Safety & Ethics Notice:** FirstPulse OPD is built strictly for the synthetic ZENITH '26 / TalentAP Track HC-01 hospital benchmark and is **not** intended for unvalidated real clinical deployment. It is designed strictly as a **clinician-assisting decision-support system** with mandatory pre-ML deterministic vital escalation rules, Section 7 `ABSTAIN` uncertainty routing, human-in-the-loop nurse/doctor override controls, and immutable per-hospital audit logging.

---

## 1. Problem Statement, Dev & Test Split

Chandrapuri District Hospital's general OPD receives ~800 daily walk-in patients served by 2 doctors on a first-come-first-served (FCFS) queue, with ~30–60 seconds available per intake encounter and no intake labs, imaging, or ECG.

### Dataset Splits (`data/`)
| Split File | Rows & Date Window | Purpose |
|---|---|---|
| `data/intake_train.csv` + `data/train_labels.csv` | **21,455** labeled visits (`2026-08-03` – `2026-08-29`) | **Dev set:** 5-fold Stratified Cross-Validation (stratified on `triage_level` + `assessable`) and **Chronological Last-20% Holdout** (`arrival_ts`-sorted) to guard against later-monsoon fever drift. |
| `data/intake_test.csv` | **8,872** unlabeled visits (`2026-08-30` – `2026-09-09`) | **Hidden Test Split:** Later monsoon period with higher fever prevalence; generates `submission/H1_predictions.csv`. |
| `data/arrival_log.csv` | **30,327** visits (`2026-08-03` – `2026-09-09`) | **Stretch Goal Simulation:** Used by `FULL_CODE/src/queue_simulator.py` to evaluate 2-doctor emergency wait-time reduction vs. logged FCFS start times. |

Supporting domain specs: `data/triage_primer.md`, `data/departments.csv` (13 departments), and `data/red_flag_codes.csv` (30 `;`-separated red-flag codes).

---

## 2. How You're Scored (`evaluate.py`)

Predictions are scored by the official deterministic evaluator (`evaluate.py`, range `[-0.6, 1.0]`, higher is better):

```text
primary_score = 0.6 * normalised_safety_score
              + 0.2 * emergency_recall
              + 0.1 * department_accuracy
              + 0.1 * red_flag_micro_F1
```

### Asymmetric Safety Cost Matrix (`evaluate.py`)
- **Missed True Emergency** (true Level `1` or `2` predicted Level `3`, `4`, or `5`): **`20.0`** penalty per patient
- **Non-Emergency Under-Triage** (`pred > true`): **`2.0 × (pred - true)`**
- **Non-Emergency Over-Triage** (`pred < true`): **`min(4.0, 1.0 × (true - pred))`**
- **`ABSTAIN` Routing:** **`0.0`** cost on unassessable (`assessable == 0`) or true emergency cases; **`1.5`** on assessable non-emergency cases
- **Reference Baseline Cost:** Predicting Level `4` for every patient incurs `31,982.0` total cost (`normalised_safety_score = 0.0`).

---

## 3. Validated Results & Wait-Time Stretch Goal

| Metric (`evaluate.py`) | Rule Baseline (`baseline/baseline.py`) | **FirstPulse OPD (5-Fold OOF)** | **Chronological Last-20% Holdout** |
|---|---:|---:|---:|
| **`primary_score`** | `0.4645` | **`0.9041`** | **`0.9018`** |
| **`emergency_recall`** | `0.5544` (`474 / 855`) | **`0.9462`** (`809 / 855`) | **`0.9329`** (`153 / 164`) |
| `n_missed_emergencies` | `381` | **`46`** | **`11`** |
| **`normalised_safety_score`** | `0.4203` (`18,539.0` cost) | **`0.9035`** (`3,087.0` cost) | **`0.9012`** (`623.0` cost) |
| **`department_accuracy`** | `0.6492` | **`0.9460`** | **`0.9465`** |
| **`red_flag_micro_f1`** | `0.3653` | **`0.7818`** | **`0.7989`** |
| `exact_level_accuracy` | `0.6262` | **`0.9337`** | **`0.9363`** |
| `ABSTAIN` (truly unassessable) | `293 / 293` (of `413`) | **`411 / 411`** (of `413`) | **`82 / 82`** (of `82`) |

### Stretch Goal: 2-Doctor OPD Wait-Time Reduction (`data/arrival_log.csv`, 30,327 visits)
2-doctor discrete-event simulation (reproducing logged FCFS start timestamps with `0.0 min` MAE):
- **All True Emergencies (`n = 855`):** FCFS `33.97m` mean (`25.33m` median, `90.38m` p90) → **FirstPulse OPD `2.25m` mean** (`0.23m` median, `0.71m` p90) — **`-31.72 min` (`-93.38%`) reduction**.
- **Level 1 Resuscitation (`n = 89`):** FCFS `31.98m` mean (`80.90m` p90) → **FirstPulse OPD `0.28m` mean** (`0.63m` p90, `0.97m` max).

---

## 4. End-to-End Architecture & Unified 5-Stage Hospital Workflow

```text
PatientIntakeSource (BatchCSVAdapter | SimulatedStreamAdapter | HardwareSensorAdapter)
        │
        ▼
[1] Dirty Vitals Sanitizer (FULL_CODE/src/vitals_cleaner.py)
    • Repairs swapped SBP/DBP (sbp < dbp), converts °F->°C (86–113°F), drops 0/0 BP & invalid outliers
    • Tracks missingness by age band (e.g. pediatric <2y missing BP) & counts usable vitals (0..4)
        │
        ▼
[2] Deterministic Section 8 Safety Gate (FULL_CODE/src/escalation_rules.py)
    • Mandatory pre-ML Level 1 / Level 2 escalations (SpO2 <85/<92, PALS/adult shock, infant <3m fever,
      severe pregnancy HTN, age-banded HR critical rules) — ML cannot override hard safety rules
        │
        ▼
[3] Multilingual Multi-Task Stack + Bayes Cost Engine (features.py, models.py, decision_engine.py)
    • Stage 1 sparse linear (word 1..3 + char_wb 3..5 TF-IDF) across English, Hinglish, Hindi,
      Tamil, Telugu, Marathi, Bengali & shorthand -> Stage 2 LightGBM + SVD meta-stack
    • Expected-cost minimization aligned strictly with evaluate.py (20x emergency penalty, 1.5 ABSTAIN)
        │
        ▼
[4] Dynamic Clinical Context & Rx USP Engine (FULL_CODE/src/clinical_context.py + inference.py)
    • Previous-Conditions Cross-Screening (13 chronic families + multimorbidity) & live /api/analyze_history_context
    • Medicine Safety Validation (duplicate Paracetamol/Dolo 650 stacking, beta-blocker HR masking,
      antipyretic fever masking, sedating vs. 2nd-gen antihistamines, NSAID/antiplatelet bleed watch)
    • Counterfactual Without-Rx vs. With-Rx impact comparison & longitudinal vital-delta boost
        │
        ▼
[5] 5-Stage Authenticated Workstation & Isolated DB (FULL_CODE/app/main.py + database.py + index.html)
    • 1. Triage (Nurse Desk + Self-Check-In Kiosk + Bottom Context Intelligence Bar + Webcam/File Rx OCR)
    • 2. QR Counter (Signed SHA-256 ISO-18004 QR generation, WhatsApp delivery, real-time scanner gate)
    • 3. Verified Queue (Unverified holding gate; strictly QR-cleared patients ranked L1->ABSTAIN->L2->L3->L4->L5 + aging)
    • 4. Doctor Desk (Room 1 & Room 2 consultations saving Dx notes & follow-up Rx to patient DB)
    • 5. Dynamic Tracker Spotlight (Card-to-spotlight clinical journey, past-visit deltas, live vital re-triage)
```

---

## 5. What to Submit & Exact Repository Structure

All three required deliverables (**`README.md`**, **`FULL_CODE/`**, and **`submission/H1_predictions.csv`**) plus **`.gitignore`** live cleanly at the repository root:

```text
.
├── README.md                              # System guide, scoring alignment, results & setup
├── .gitignore                             # Excludes data/, models/, .env, *.db, *.jsonl, __pycache__/
├── .env.example                           # Safe environment variable placeholders (zero real credentials)
├── submission/
│   └── H1_predictions.csv                 # Validated 8,872-row test prediction file (8,873 lines w/ header)
└── FULL_CODE/
    ├── requirements.txt                   # Core Python ML, DB & QR dependencies
    ├── app.py                             # Launcher delegating to FULL_CODE/app/main.py
    ├── app/
    │   ├── main.py                        # Authenticated HTTP API, QR/OCR handlers, Doctor Desk & Queue state
    │   ├── server.py                      # Compatibility alias delegating to app/main.py
    │   └── static/
    │       └── index.html                 # 5-stage FirstPulse OPD clinical workstation frontend
    └── src/
        ├── io_adapters.py                 # Pluggable BatchCSVAdapter, SimulatedStreamAdapter, HardwareSensorAdapter
        ├── vitals_cleaner.py              # Vitals sanitization & age/pregnancy classification
        ├── escalation_rules.py            # Section 8 hard-coded clinical safety gates
        ├── features.py                    # Multilingual text, vital ratio & medication-masking feature builder
        ├── models.py                      # Stage-1 sparse linear + Stage-2 LightGBM multi-task models
        ├── decision_engine.py             # Asymmetric Bayes expected-cost engine & Section 5 routing
        ├── clinical_context.py            # Rx OCR parsing, medicine validations, previous-condition screens & history delta
        ├── inference.py                   # Unified TriageEngine (batch + single-patient predict_one w/ Rx comparison)
        ├── database.py                    # Multi-hospital isolated persistence (MongoDB Atlas or local SQLite)
        ├── train.py                       # 5-fold stratified CV training, OOF calibration & H1_predictions.csv export
        ├── queue_simulator.py             # 2-doctor arrival_log.csv wait-time simulation
        ├── audit_logger.py                # JSONL clinical audit logger
        ├── audit_data.py                  # Phase 0 EDA, temporal drift & Section 8 rule audit
        ├── verify_phase1.py               # Validates submission/H1_predictions.csv schema, Section 8 invariants & latency
        └── verify_phase2.py               # End-to-end API, auth, multi-hospital isolation, QR, Doctor Desk & tracker tests
```

### What `evaluate.py` Checks on `submission/H1_predictions.csv`
1. Exact header columns: `visit_id,triage_level,department,red_flags,confidence`.
2. Exact 1:1 `visit_id` match against `data/intake_test.csv` (`8,872` rows, no duplicates or nulls).
3. `triage_level` strictly in `{1, 2, 3, 4, 5, ABSTAIN}`.
4. `department` **empty (`""`)** when `triage_level == ABSTAIN`, and one of the 13 valid departments in `data/departments.csv` otherwise.
5. `red_flags` `;`-separated valid codes from `data/red_flag_codes.csv` (`confidence` in `[0, 1]`).

---

## 6. Setup, Training & Verification (Fresh Clone Ready)

Place the competition `data/` directory, `evaluate.py`, and `baseline/` at the repository root. Optionally copy `.env.example` to `.env` if connecting MongoDB Atlas or WhatsApp API (without `.env`, persistence runs automatically on local SQLite with zero config).

### 1. Install Dependencies
```powershell
pip install -r FULL_CODE/requirements.txt
```

### 2. Train 5-Fold Models, Score OOF & Regenerate `submission/H1_predictions.csv`
```powershell
python FULL_CODE/src/train.py --data-dir data --models-dir models --out submission/H1_predictions.csv
python evaluate.py --submission models/oof_predictions.csv --truth data/train_labels.csv --out models/oof_score.json
```

### 3. Run Verification Suites
```powershell
python FULL_CODE/src/verify_phase1.py
python FULL_CODE/src/verify_phase2.py
```

### 4. Launch the FirstPulse OPD Workstation
```powershell
python FULL_CODE/app/main.py --port 8000
```
Open **`http://127.0.0.1:8000`**, create or sign in to a hospital account, and test the unified flow across **1. Triage** → **2. QR Counter** → **3. Verified Queue** → **4. Doctor Desk** → **5. Tracker** → **Monitor**.

---

## 7. Pre-Submission Checklist

- [x] `README.md` documents Dev/Test splits, `evaluate.py` scoring & cost matrix, verified architecture, exact `FULL_CODE/` paths, and reproducible run commands.
- [x] `.gitignore` excludes `data/`, `models/`, `.env`, `.venv/`, `__pycache__/`, `*.db`, `*.jsonl`, and build outputs while keeping `submission/H1_predictions.csv` and `.env.example` tracked.
- [x] Zero hardcoded credentials or real API keys anywhere in tracked files.
- [x] `submission/H1_predictions.csv` validated with exact 5-column schema (`8,872` test predictions).
- [ ] Package a clean fresh clone using the assigned Team ID and Use Case ID (`<TeamID>_H1.zip`), e.g.:
  ```powershell
  git archive --format=zip --output=../<TeamID>_H1.zip HEAD
  ```
