"""Unified inference API (`TriageEngine`) for TriageGuard.

Supports batch scoring (DataFrame or ``BatchCSVAdapter``) and millisecond
single-patient inference (``SimulatedStreamAdapter``, ``HardwareSensorAdapter``,
or Nurse UI dict) with full Section 8 rule explainability and medication-vital
cross-checks.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import joblib
import numpy as np
import pandas as pd

from .clinical_context import (
    analyze_clinical_context,
    build_doctor_brief,
    build_level_reasoning,
    filter_tailored_checks,
)
from .decision_engine import (
    DecisionConfig,
    decide_triage_batch,
    expected_costs_batch,
    route_departments_batch,
)
from .escalation_rules import evaluate_escalation
from .features import extract_structured_dataframe
from .io_adapters import PatientIntakeSource, normalize_intake_record
from .models import DEPARTMENTS, RED_FLAG_CODES, FoldBundle, blend_emerg_into_triage


def _build_clinical_alerts(
    struct_row: Mapping[str, float],
    esc_dict: Dict[str, Any],
    detected_flags: Sequence[str],
) -> List[str]:
    """Generate human-readable medication-vital and atypical presentation alerts for nurses."""
    alerts: List[str] = []
    if struct_row.get("ix_beta_blocker_masked_hr", 0.0) > 0.5:
        alerts.append(
            "MEDICATION-VITAL ALERT: Patient is on a beta-blocker with normal heart rate despite chest/breathing symptoms (tachycardia may be masked)."
        )
    if struct_row.get("ix_elderly_or_dm_gas_ghabrahat", 0.0) > 0.5:
        alerts.append(
            "ATYPICAL ISCHAEMIA ALERT: Elderly/diabetic/cardiac patient presenting with 'gas'/'ghabrahat'/sweating — treat as possible cardiac equivalent."
        )
    if struct_row.get("ix_dm_meds_sweat_drowsy", 0.0) > 0.5:
        alerts.append(
            "DIABETIC EMERGENCY ALERT: Diabetes/insulin therapy with sweating, drowsiness, or confusion — check capillary blood glucose immediately."
        )
    if struct_row.get("ix_chemo_any_fever", 0.0) > 0.5:
        alerts.append(
            "NEUTROPENIC SEPSIS ALERT: Fever in a patient with cancer/chemotherapy history — immediate emergency escalation."
        )
    if struct_row.get("ix_preg_eclampsia_or_bleed", 0.0) > 0.5:
        alerts.append(
            "OBSTETRIC ALERT: Pregnant patient reporting bleeding, eclampsia warning symptoms, or reduced fetal movement."
        )
    cv = esc_dict.get("cleaned_vitals") or {}
    if cv.get("temp_converted_from_f"):
        alerts.append(f"VITAL SANITIZED: Temperature converted from Fahrenheit to {cv.get('temp_c')} C.")
    if cv.get("bp_swapped"):
        alerts.append(
            f"VITAL SANITIZED: Swapped BP corrected to {cv.get('sbp'):.0f}/{cv.get('dbp'):.0f} mmHg."
        )
    if cv.get("bp_zero_or_invalid"):
        alerts.append("VITAL SANITIZED: Zero/invalid BP reading ignored as unmeasured.")
    if cv.get("spo2_out_of_range"):
        alerts.append("VITAL SANITIZED: Out-of-range SpO2 reading ignored as invalid.")
    if detected_flags:
        alerts.append(f"RED FLAGS DETECTED: {', '.join(detected_flags)}")
    return alerts


def _extract_contextual_clues(
    rec: Mapping[str, Any],
    struct_row: Mapping[str, float],
    esc_dict: Dict[str, Any],
) -> List[Dict[str, str]]:
    """Return structured pastel clue chips showing multilingual decoding, masking & sanitization."""
    clues: List[Dict[str, str]] = []
    cc_raw = str(rec.get("chief_complaint") or "").strip()
    cc_low = cc_raw.lower()
    cv = esc_dict.get("cleaned_vitals") or {}

    # 1. Vital sanitization clues
    if cv.get("temp_converted_from_f"):
        clues.append({
            "kind": "sanitized",
            "label": f"{rec.get('temp_c')}°F -> {cv.get('temp_c')}°C auto-fixed",
        })
    if cv.get("bp_swapped"):
        clues.append({
            "kind": "sanitized",
            "label": f"Swapped BP {rec.get('bp_systolic')}/{rec.get('bp_diastolic')} -> {int(cv['sbp'])}/{int(cv['dbp'])} fixed",
        })
    if cv.get("bp_zero_or_invalid"):
        clues.append({"kind": "sanitized", "label": "Invalid/0 BP flagged missing"})
    if cv.get("spo2_out_of_range"):
        clues.append({"kind": "sanitized", "label": f"Out-of-range SpO2 ({rec.get('spo2_pct')}) ignored"})

    # 2. Medication & comorbidity masking clues
    if struct_row.get("ix_beta_blocker_masked_hr", 0.0) > 0.5:
        hr_val = int(cv["hr"]) if cv.get("hr") is not None else "?"
        clues.append({"kind": "masking", "label": f"Beta-blocker may mask HR ({hr_val} bpm)"})
    if struct_row.get("ix_elderly_or_dm_gas_ghabrahat", 0.0) > 0.5:
        clues.append({"kind": "masking", "label": "Diabetic/Elderly + 'gas/ghabrahat' -> cardiac equivalent"})
    if struct_row.get("ix_dm_meds_sweat_drowsy", 0.0) > 0.5:
        clues.append({"kind": "masking", "label": "Diabetes meds + sweat/drowsy -> hypoglycaemia/DKA risk"})
    if struct_row.get("ix_chemo_any_fever", 0.0) > 0.5:
        clues.append({"kind": "masking", "label": "Oncology/chemo + fever -> sepsis risk"})
    if struct_row.get("preg_Y", 0.0) > 0.5:
        clues.append({"kind": "context", "label": "Pregnant (OBG/eclampsia vital thresholds active)"})

    # 3. Multilingual decoding clues
    multilingual_hints = [
        (("potatla", "baal halat nahi", "garbhar"), "Marathi: Reduced fetal movement"),
        (("kuzhandhai asaiyala", "karpam"), "Tamil: Reduced fetal movement"),
        (("irumalla", "ratham"), "Tamil: Coughing blood"),
        (("shash nite", "shash koshto", "koshto hochhe"), "Bengali: Severe breathing difficulty"),
        (("प्रसव", "खून"), "Devanagari Hindi: Bleeding / obstetric alert"),
        (("साँस", "बेहोश", "झटके"), "Devanagari Hindi: Critical respiratory/neuro cue"),
        (("gurthu pattatledu", "jwaram", "oopiri"), "Telugu: Acute neuro/fever/breathing cue"),
        (("kukka",), "Telugu: Dog bite exposure"),
        (("ghabrahat", "paseena"), "Hinglish: Uneasiness + sweating"),
        (("saans phool", "pasli chal", "saans nahi"), "Hinglish: Respiratory distress"),
        (("bukhar", "hararat"), "Hinglish: Fever"),
        (("pet mein gas", "acidity"), "Hinglish: Epigastric 'gas' / acidity"),
        (("dikhana hai", "opd"), "Minimal/vague complaint text"),
    ]
    for tokens, meaning in multilingual_hints:
        if any(tok in cc_low for tok in tokens):
            clues.append({"kind": "multilingual", "label": meaning})

    if struct_row.get("kw_over_dramatic", 0.0) > 0.5 or struct_row.get("cc_exclamations", 0.0) >= 2:
        clues.append({"kind": "context", "label": "Dramatic phrasing / '!!!' checked against objective risk"})
    if struct_row.get("kw_under_report", 0.0) > 0.5:
        clues.append({"kind": "context", "label": "Possible symptom under-reporting ('thoda sa / minor')"})

    return clues[:8]


def _build_guided_questions(triage_action: Any, esc_dict: Dict[str, Any]) -> List[str]:
    """Return guided nurse clarification questions when triage_level is ABSTAIN."""
    if str(triage_action).upper() != "ABSTAIN":
        return []
    cv = esc_dict.get("cleaned_vitals") or {}
    missing = []
    if cv.get("bp_pair_missing"):
        missing.append("BP")
    if cv.get("hr_missing"):
        missing.append("Pulse")
    if cv.get("temp_missing"):
        missing.append("Temperature")
    if cv.get("spo2_missing"):
        missing.append("SpO2")
    missing_str = ", ".join(missing) if missing else "repeat vitals"
    return [
        f"Capture {missing_str} and confirm: Any chest pain, breathlessness, or dizziness?",
        "Ask patient/relative: Any active bleeding, high fever, acute injury, or pregnancy?",
    ]


def _build_escalation_actions(
    triage_action: Any,
    detected_flags: Sequence[str],
    age_years_exact: float,
) -> Dict[str, Any]:
    """Scoped emergency escalation flags (ONLY active for Level 1 or Level 2)."""
    lvl_str = str(triage_action).upper()
    is_emerg = lvl_str in ("1", "2")
    rf_set = set(detected_flags)
    needs_bb = is_emerg and bool(
        rf_set & {"RF_SEVERE_BLEEDING", "RF_PREGNANCY_BLEEDING", "RF_TRAUMA_MAJOR"}
    )
    needs_spec = (lvl_str == "1") or (lvl_str == "2" and bool(rf_set))

    if rf_set & {"RF_PREGNANCY_BLEEDING", "RF_ECLAMPSIA_SIGNS", "RF_REDUCED_FETAL_MOVEMENT"}:
        spec_label = "Dr. Meena — On-Call OBG / Emergency (ETA 4 min)"
    elif "RF_CHEST_PAIN_CARDIAC" in rf_set:
        spec_label = "Dr. Verma — On-Call Cardiology / ICU (ETA 4 min)"
    elif age_years_exact < 12.0 or bool(rf_set & {"RF_CHILD_DANGER_SIGNS", "RF_HIGH_FEVER_INFANT"}):
        spec_label = "Dr. Nair — On-Call Paediatrics / PICU (ETA 4 min)"
    else:
        spec_label = "Dr. Rao — On-Call Anaesthesia / Emergency Physician (ETA 4 min)"

    return {
        "needs_blood_bank": needs_bb,
        "blood_bank_notified": False,
        "needs_specialist": needs_spec,
        "specialist_notified": False,
        "specialist_label": spec_label if needs_spec else "",
    }


def _format_vitals_summary(esc_dict: Dict[str, Any]) -> str:
    cv = esc_dict.get("cleaned_vitals") or {}
    bp = f"{int(cv['sbp'])}/{int(cv['dbp'])}" if cv.get("sbp") is not None and cv.get("dbp") is not None else "—"
    hr = f"{int(cv['hr'])}" if cv.get("hr") is not None else "—"
    temp = f"{cv['temp_c']}°C" if cv.get("temp_c") is not None else "—"
    spo2 = f"{int(cv['spo2'])}%" if cv.get("spo2") is not None else "—"
    return f"BP {bp} | HR {hr} | T {temp} | SpO2 {spo2}"


def _build_section8_checklist(esc_dict: Dict[str, Any]) -> List[Dict[str, str]]:
    """Return all 8 Section 8 threshold evaluations against cleaned vitals."""
    cv = esc_dict.get("cleaned_vitals") or {}
    crit_ids = {r.get("rule_id", "") for r in (esc_dict.get("triggered_rules") or [])}
    amber_ids = {r.get("rule_id", "") for r in (esc_dict.get("amber_rules") or [])}

    age = float(cv.get("age_years_exact") or 0.0)
    preg_y = str(cv.get("pregnant") or "").strip().upper() == "Y"
    sbp = cv.get("sbp")
    dbp = cv.get("dbp")
    hr = cv.get("hr")
    temp_c = cv.get("temp_c")
    spo2 = cv.get("spo2")

    spo2_str = f"{int(spo2)}%" if spo2 is not None else "Missing"
    sbp_str = f"{int(sbp)} mmHg" if sbp is not None else "Missing"
    bp_str = f"{int(sbp)}/{int(dbp)} mmHg" if (sbp is not None and dbp is not None) else sbp_str
    hr_str = f"{int(hr)} /min" if hr is not None else "Missing"
    temp_str = f"{temp_c}°C" if temp_c is not None else "Missing"

    # Check 1: SpO2 Critical
    if "L1_SPO2_CRITICAL" in crit_ids:
        c1_st, c1_lbl = "triggered", "Triggered (L1)"
    elif "L2_SPO2_HYPOXIA" in crit_ids:
        c1_st, c1_lbl = "triggered", "Triggered (L2)"
    else:
        c1_st, c1_lbl = "pass", "Pass"

    # Check 2: Hypotension / Shock
    shock_hits = crit_ids & {
        "L1_SBP_SHOCK_ADULT_TEEN",
        "L1_SBP_SHOCK_PALS_NEONATE",
        "L1_SBP_SHOCK_PALS_INFANT",
        "L1_SBP_SHOCK_PALS_CHILD",
        "L2_SBP_HYPOTENSION",
    }
    if shock_hits:
        c2_st = "triggered"
        c2_lbl = "Triggered (L1)" if any(x.startswith("L1_") for x in shock_hits) else "Triggered (L2)"
    else:
        c2_st, c2_lbl = "pass", "Pass"

    # Check 3: Severe Hypertension
    if "L2_SBP_HYPERTENSIVE_CRISIS" in crit_ids:
        c3_st, c3_lbl = "triggered", "Triggered (L2)"
    else:
        c3_st, c3_lbl = "pass", "Pass" if age >= 16.0 else "N/A (<16y)"

    # Check 4: Heart Rate Danger
    hr_hits = crit_ids & {
        "L1_CHILD_BRADYCARDIA",
        "L2_HR_TACHY_INFANT_LT3M",
        "L2_HR_TACHY_CHILD_3M_3Y",
        "L2_HR_TACHY_CHILD_3Y_8Y",
        "L2_HR_CRITICAL_8Y_15Y",
        "L2_HR_CRITICAL_ADULT",
    }
    if hr_hits:
        c4_st = "triggered"
        c4_lbl = "Triggered (L1)" if "L1_CHILD_BRADYCARDIA" in hr_hits else "Triggered (L2)"
    else:
        c4_st, c4_lbl = "pass", "Pass"

    # Check 5: Hypothermia
    if "L2_HYPOTHERMIA" in crit_ids:
        c5_st, c5_lbl = "triggered", "Triggered (L2)"
    else:
        c5_st, c5_lbl = "pass", "Pass"

    # Check 6: Infant Fever / Hypothermia (<3m)
    if "L2_INFANT_FEVER_LT3M" in crit_ids or "L2_INFANT_HYPOTHERMIA_LT3M" in crit_ids:
        c6_st, c6_lbl = "triggered", "Triggered (L2)"
    else:
        c6_st, c6_lbl = "pass", "Pass" if age < 0.25 else "N/A (>=3m)"

    # Check 7: Pregnancy BP
    if "L2_PREGNANCY_SEVERE_HTN" in crit_ids:
        c7_st, c7_lbl = "triggered", "Triggered (L2)"
    else:
        c7_st, c7_lbl = "pass", "Pass" if preg_y else "N/A (not preg)"

    # Check 8: Amber Vital Check
    if amber_ids:
        c8_st, c8_lbl = "amber", f"Amber ({len(amber_ids)})"
    else:
        c8_st, c8_lbl = "pass", "Pass"

    return [
        {"id": 1, "name": "SpO2 Critical", "threshold": "<85% (L1), <92% (L2)", "observed": spo2_str, "status": c1_st, "badge": c1_lbl},
        {"id": 2, "name": "Hypotension / Shock", "threshold": "SBP <80/<=90 (or PALS <10y)", "observed": sbp_str, "status": c2_st, "badge": c2_lbl},
        {"id": 3, "name": "Severe Hypertension", "threshold": "SBP >=220 (age >=16y)", "observed": sbp_str if age >= 16.0 else f"Age {age:.1f}y", "status": c3_st, "badge": c3_lbl},
        {"id": 4, "name": "Heart Rate Danger", "threshold": "Age-banded tachy / <=40 / <60", "observed": hr_str, "status": c4_st, "badge": c4_lbl},
        {"id": 5, "name": "Hypothermia", "threshold": "Temp <=35.0°C", "observed": temp_str, "status": c5_st, "badge": c5_lbl},
        {"id": 6, "name": "Infant Fever / Cold", "threshold": "Age <3m & >=38.0 or <36.0°C", "observed": temp_str if age < 0.25 else f"Age {age:.1f}y", "status": c6_st, "badge": c6_lbl},
        {"id": 7, "name": "Pregnancy BP", "threshold": "Preg Y & >=160/110 mmHg", "observed": bp_str if preg_y else "Not pregnant", "status": c7_st, "badge": c7_lbl},
        {"id": 8, "name": "Amber Vital Check", "threshold": "SpO2 92-93 / T>=39.1 / HR 111-130", "observed": ", ".join(sorted(amber_ids)) if amber_ids else "Normal band", "status": c8_st, "badge": c8_lbl},
    ]


def _build_masking_checks(struct_row: Mapping[str, float]) -> List[Dict[str, Any]]:
    """Explicitly report all 4 clinical masking / comorbidity checks evaluated in Layer 03."""
    return [
        {
            "name": "Diabetic/Elderly Atypical Cardiac ('gas' / 'ghabrahat')",
            "triggered": struct_row.get("ix_elderly_or_dm_gas_ghabrahat", 0.0) > 0.5,
        },
        {
            "name": "Beta-Blocker Tachycardia Masking",
            "triggered": struct_row.get("ix_beta_blocker_masked_hr", 0.0) > 0.5,
        },
        {
            "name": "Oncology / Chemotherapy + Fever Sepsis Risk",
            "triggered": struct_row.get("ix_chemo_any_fever", 0.0) > 0.5,
        },
        {
            "name": "Pregnancy OBG / Eclampsia / Bleeding Alert",
            "triggered": struct_row.get("ix_preg_eclampsia_or_bleed", 0.0) > 0.5,
        },
    ]


class TriageEngine:
    """Production TriageGuard inference wrapper combining 5-fold ensemble + Section 8 + Bayes cost."""

    def __init__(
        self,
        bundles: List[FoldBundle],
        decision_cfg: DecisionConfig,
        rf_thresholds: np.ndarray,
        emerg_blend_weight: float = 0.55,
        triage_temp: float = 1.0,
    ) -> None:
        self.bundles = bundles
        self.decision_cfg = decision_cfg
        self.rf_thresholds = np.asarray(rf_thresholds, dtype=np.float64)
        self.emerg_blend_weight = float(emerg_blend_weight)
        self.triage_temp = float(triage_temp)
        self.dept_classes = list(DEPARTMENTS)
        self.rf_codes = list(RED_FLAG_CODES)

    def save(self, model_path: str | Path) -> Path:
        path = Path(model_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "bundles": self.bundles,
            "decision_cfg": asdict(self.decision_cfg),
            "rf_thresholds": self.rf_thresholds,
            "emerg_blend_weight": self.emerg_blend_weight,
            "triage_temp": self.triage_temp,
        }
        joblib.dump(payload, path, compress=3)
        return path

    @classmethod
    def load(cls, model_path: str | Path = "models/triage_engine.joblib") -> "TriageEngine":
        payload = joblib.load(Path(model_path))
        cfg = DecisionConfig(**payload["decision_cfg"])
        return cls(
            bundles=payload["bundles"],
            decision_cfg=cfg,
            rf_thresholds=payload["rf_thresholds"],
            emerg_blend_weight=payload["emerg_blend_weight"],
            triage_temp=payload["triage_temp"],
        )

    @staticmethod
    def _coerce_dataframe(source: Union[pd.DataFrame, PatientIntakeSource]) -> pd.DataFrame:
        if isinstance(source, PatientIntakeSource):
            return source.to_dataframe()
        return source.copy()

    def predict_raw_ensemble(
        self,
        df: pd.DataFrame,
        struct_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Run all fold bundles and average calibrated probabilities."""
        if struct_df is None:
            struct_df = extract_structured_dataframe(df)

        n = len(df)
        triage_sum = np.zeros((n, 5), dtype=np.float64)
        emerg_sum = np.zeros(n, dtype=np.float64)
        unassess_sum = np.zeros(n, dtype=np.float64)
        dept_sum = np.zeros((n, len(self.dept_classes)), dtype=np.float64)
        rf_sum = np.zeros((n, len(self.rf_codes)), dtype=np.float64)

        for bundle in self.bundles:
            comps = bundle.predict_components(df, struct_df=struct_df)
            triage_sum += comps["triage_probs"]
            emerg_sum += comps["emerg_prob"]
            unassess_sum += comps["unassess_prob"]
            dept_sum += comps["dept_probs"]
            rf_sum += comps["rf_probs"]

        k = float(len(self.bundles))
        triage_avg = triage_sum / k
        emerg_avg = emerg_sum / k
        unassess_avg = unassess_sum / k
        dept_avg = dept_sum / k
        rf_avg = rf_sum / k

        calibrated_triage = blend_emerg_into_triage(
            triage_avg,
            emerg_avg,
            emerg_weight=self.emerg_blend_weight,
            temp=self.triage_temp,
        )
        return {
            "struct_df": struct_df,
            "triage_probs": calibrated_triage,
            "emerg_prob": emerg_avg,
            "unassess_prob": unassess_avg,
            "dept_probs": dept_avg,
            "rf_probs": rf_avg,
        }

    def predict_batch(
        self,
        source: Union[pd.DataFrame, PatientIntakeSource],
    ) -> pd.DataFrame:
        """Predict competition-formatted 5-column DataFrame for a batch or adapter."""
        df = self._coerce_dataframe(source)
        ens = self.predict_raw_ensemble(df)
        struct_df = ens["struct_df"]

        records = df.to_dict(orient="records")
        escs = [evaluate_escalation(rec) for rec in records]
        forced_levels = [e.forced_level for e in escs]
        amber_floors = [e.amber_floor_level for e in escs]
        ages = struct_df["age_exact_years"].tolist()

        # Red-flag thresholding + deterministic forced red flags
        rf_probs = ens["rf_probs"]
        rf_binary = rf_probs >= self.rf_thresholds[None, :]
        for i, e in enumerate(escs):
            for code in e.forced_red_flags:
                if code in self.rf_codes:
                    rf_binary[i, self.rf_codes.index(code)] = True

        rf_detected_any = rf_binary.any(axis=1)

        actions, confidences, _ = decide_triage_batch(
            probs_1_to_5=ens["triage_probs"],
            p_unassess=ens["unassess_prob"],
            forced_levels=forced_levels,
            amber_floors=amber_floors,
            age_years_exact=ages,
            rf_probs=rf_probs,
            rf_detected_mask=rf_detected_any,
            cfg=self.decision_cfg,
        )

        # Medical vs specialty mask for <12y Paediatrics routing
        specialty_cols = ["kw_eye", "kw_ent", "kw_dental", "kw_derm", "kw_ortho", "kw_surgery"]
        is_specialty = np.zeros(len(df), dtype=bool)
        for c in specialty_cols:
            if c in struct_df.columns:
                is_specialty |= struct_df[c].values > 0.5
        medical_mask = (~is_specialty).tolist()

        depts = route_departments_batch(
            actions=actions,
            dept_probs=ens["dept_probs"],
            dept_classes=self.dept_classes,
            age_years_exact=ages,
            medical_mask=medical_mask,
        )

        rf_strings: List[str] = []
        for i in range(len(df)):
            if actions[i] == "ABSTAIN":
                # Keep red_flags empty on unassessable ABSTAIN unless deterministic vital flag fired
                codes = [c for c in escs[i].forced_red_flags]
            else:
                codes = [self.rf_codes[j] for j in range(len(self.rf_codes)) if rf_binary[i, j]]
            rf_strings.append(";".join(sorted(set(codes))))

        out = pd.DataFrame(
            {
                "visit_id": df["visit_id"].astype(str).values,
                "triage_level": [str(a) for a in actions],
                "department": depts,
                "red_flags": rf_strings,
                "confidence": [round(float(c), 4) for c in confidences],
            }
        )
        return out

    def _predict_core(self, rec: Mapping[str, Any]) -> Dict[str, Any]:
        """Run raw ML ensemble + Section 8 + dynamic clinical context calibration on one record."""
        df_rec = {k: v for k, v in rec.items() if k not in ("uploaded_doc", "prior_visits", "sensor_metadata")}
        df = pd.DataFrame([df_rec])
        ens = self.predict_raw_ensemble(df)
        struct_df = ens["struct_df"]
        struct_row = struct_df.iloc[0].to_dict()

        esc = evaluate_escalation(rec)
        esc_dict = esc.to_dict()

        ctx_eval = analyze_clinical_context(
            rec=rec,
            struct_row=struct_row,
            esc_dict=esc_dict,
            triage_probs=ens["triage_probs"],
            unassess_prob=float(ens["unassess_prob"][0]),
            rf_probs=ens["rf_probs"],
            rf_codes=self.rf_codes,
            rf_thresholds=self.rf_thresholds,
        )
        adj_triage_probs = ctx_eval["adjusted_triage_probs"]
        adj_rf_probs = ctx_eval["adjusted_rf_probs"]

        rf_probs_row = adj_rf_probs[0]
        if ctx_eval.get("cap_level3_max"):
            rf_binary_row = np.zeros(len(self.rf_codes), dtype=bool)
        else:
            rf_binary_row = rf_probs_row >= self.rf_thresholds
        for code in esc.forced_red_flags:
            if code in self.rf_codes:
                rf_binary_row[self.rf_codes.index(code)] = True

        detected_flags = sorted(
            {self.rf_codes[j] for j in range(len(self.rf_codes)) if rf_binary_row[j]}
        )

        actions, confidences, reasons = decide_triage_batch(
            probs_1_to_5=adj_triage_probs,
            p_unassess=ens["unassess_prob"],
            forced_levels=[esc.forced_level],
            amber_floors=[esc.amber_floor_level],
            age_years_exact=[float(struct_row["age_exact_years"])],
            rf_probs=adj_rf_probs,
            rf_detected_mask=np.array([bool(detected_flags)]),
            cfg=self.decision_cfg,
        )
        if ctx_eval.get("cap_level3_max") and esc.forced_level is None and str(actions[0]) in ("1", "2"):
            actions[0] = 3
            reasons[0] = "level3_non_critical_border"

        specialty_cols = ["kw_eye", "kw_ent", "kw_dental", "kw_derm", "kw_ortho", "kw_surgery"]
        is_spec = any(struct_row.get(c, 0.0) > 0.5 for c in specialty_cols)
        depts = route_departments_batch(
            actions=actions,
            dept_probs=ens["dept_probs"],
            dept_classes=self.dept_classes,
            age_years_exact=[float(struct_row["age_exact_years"])],
            medical_mask=[not is_spec],
        )

        triage_action = actions[0]
        dept_final = depts[0]
        if (
            str(triage_action) not in ("1", "2", "ABSTAIN")
            and ctx_eval.get("dept_override")
            and ctx_eval["dept_override"] in self.dept_classes
        ):
            dept_final = str(ctx_eval["dept_override"])

        return {
            "ens": ens,
            "struct_row": struct_row,
            "esc": esc,
            "esc_dict": esc_dict,
            "ctx_eval": ctx_eval,
            "adj_triage_probs": adj_triage_probs,
            "rf_probs_row": rf_probs_row,
            "detected_flags": detected_flags,
            "triage_action": triage_action,
            "dept_final": dept_final,
            "confidence": float(confidences[0]),
            "reason": reasons[0],
        }

    def predict_one(
        self,
        record_or_source: Union[Mapping[str, Any], PatientIntakeSource],
        include_rx_comparison: bool = True,
    ) -> Dict[str, Any]:
        """Fast single-patient inference with full clinical explainability, Rx delta & history impact."""
        if isinstance(record_or_source, PatientIntakeSource):
            recs = record_or_source.read_all()
            if not recs:
                raise ValueError("PatientIntakeSource yielded no records.")
            rec = recs[0]
        else:
            rec = normalize_intake_record(record_or_source, source_type="single_api")

        core = self._predict_core(rec)
        ens = core["ens"]
        struct_row = core["struct_row"]
        esc = core["esc"]
        esc_dict = core["esc_dict"]
        ctx_eval = core["ctx_eval"]
        adj_triage_probs = core["adj_triage_probs"]
        rf_probs_row = core["rf_probs_row"]
        detected_flags = core["detected_flags"]
        triage_action = core["triage_action"]
        dept_final = core["dept_final"]

        # Counterfactual Without-Rx / Without-History baseline comparison so uploading an Rx visibly proves its USP
        has_rx_or_hx = include_rx_comparison and bool(
            rec.get("uploaded_doc")
            or str(rec.get("known_conditions") or "").strip()
            or str(rec.get("current_medications") or "").strip()
            or rec.get("prior_visits")
        )
        rx_impact_comparison: Optional[Dict[str, Any]] = None
        if has_rx_or_hx:
            rec_base = dict(rec)
            rec_base["known_conditions"] = ""
            rec_base["current_medications"] = ""
            rec_base["uploaded_doc"] = None
            rec_base["prior_visits"] = []
            base_core = self._predict_core(rec_base)
            wo_lvl = base_core["triage_action"]
            wo_acuity = int(base_core["ctx_eval"]["acuity_score"])
            wo_dept = base_core["dept_final"]
            wo_flags = list(base_core["detected_flags"])
            w_acuity = int(ctx_eval["acuity_score"])
            acuity_delta = w_acuity - wo_acuity
            lvl_changed = str(wo_lvl) != str(triage_action)
            med_vals = list(ctx_eval.get("medicine_validations") or [])
            if lvl_changed:
                summary_txt = (
                    f"Uploading Rx / History shifted priority from Level {wo_lvl} (Acuity {wo_acuity}) "
                    f"to Level {triage_action} (Acuity {w_acuity}, {acuity_delta:+d} pts)"
                    + (f" via {med_vals[0]['title']}." if med_vals else " via clinical history & masking rules.")
                )
            elif acuity_delta > 0:
                summary_txt = (
                    f"Rx & History added {acuity_delta:+d} acuity points ({wo_acuity} -> {w_acuity}) "
                    f"and triggered {len(med_vals)} medicine safety validation(s) within Level {triage_action}."
                )
            else:
                summary_txt = (
                    f"Rx & History validated stable baseline (Level {triage_action}, Acuity {w_acuity}) "
                    f"with {len(med_vals)} medicine check(s) documented for the doctor."
                )
            rx_impact_comparison = {
                "has_uploaded_rx": bool(rec.get("uploaded_doc")),
                "without_rx": {
                    "triage_level": wo_lvl,
                    "acuity_score": wo_acuity,
                    "department": wo_dept,
                    "red_flags": wo_flags,
                },
                "with_rx": {
                    "triage_level": triage_action,
                    "acuity_score": w_acuity,
                    "department": dept_final,
                    "red_flags": detected_flags,
                },
                "acuity_delta": acuity_delta,
                "level_changed": lvl_changed,
                "department_changed": str(wo_dept) != str(dept_final),
                "impact_summary": summary_txt,
            }

        top_rf_scores = sorted(
            [
                {"code": self.rf_codes[j], "probability": round(float(rf_probs_row[j]), 4)}
                for j in range(len(self.rf_codes))
                if rf_probs_row[j] >= 0.08 or self.rf_codes[j] in detected_flags
            ],
            key=lambda x: -x["probability"],
        )[:6]

        clinical_alerts = _build_clinical_alerts(struct_row, esc_dict, detected_flags)
        for note in ctx_eval.get("context_notes") or []:
            clinical_alerts.append(f"CLINICAL CONTEXT: {note}")

        contextual_clues = _extract_contextual_clues(rec, struct_row, esc_dict)
        if ctx_eval.get("fever_discordance"):
            contextual_clues.insert(0, {"kind": "masking", "label": "Reported High Fever vs Normal Temp"})
        elif ctx_eval.get("dept_override") == "Psychiatry":
            contextual_clues.insert(0, {"kind": "context", "label": "Non-crisis Anxiety / Stable Vitals"})

        guided_questions = _build_guided_questions(triage_action, esc_dict)
        escalation_actions = _build_escalation_actions(
            triage_action, detected_flags, float(struct_row["age_exact_years"])
        )
        vitals_summary = _format_vitals_summary(esc_dict)
        masking_alerts = [c["label"] for c in contextual_clues if c["kind"] == "masking"]
        raw_section8_checks = _build_section8_checklist(esc_dict)
        section8_checks = filter_tailored_checks(
            rec=rec,
            esc_dict=esc_dict,
            raw_checks=raw_section8_checks,
            history=ctx_eval.get("history"),
        )
        masking_checks = _build_masking_checks(struct_row)
        doctor_brief = build_doctor_brief(
            rec=rec,
            esc_dict=esc_dict,
            triage_action=triage_action,
            department=dept_final,
            detected_flags=detected_flags,
            clinical_ctx=ctx_eval,
        )
        level_reasoning = build_level_reasoning(
            rec=rec,
            esc_dict=esc_dict,
            triage_action=triage_action,
            department=dept_final,
            detected_flags=detected_flags,
            clinical_ctx=ctx_eval,
            adj_triage_probs=adj_triage_probs,
            vitals_summary=vitals_summary,
        )

        exp_lvl, exp_abs = expected_costs_batch(adj_triage_probs, ens["unassess_prob"], self.decision_cfg)
        expected_costs = {
            str(lvl): round(float(exp_lvl[0, lvl - 1]), 3) for lvl in range(1, 6)
        }
        expected_costs["ABSTAIN"] = round(float(exp_abs[0]), 3)

        plain_argmax = int(np.argmax(adj_triage_probs[0]) + 1)
        if_else_vital = esc.forced_level if esc.forced_level is not None else (3 if esc.amber_floor_level == 3 else 4)
        saved_vs_if_else = (if_else_vital >= 3) and (str(triage_action) in ("1", "2", "ABSTAIN"))
        saved_vs_argmax = (plain_argmax >= 3) and (str(triage_action) in ("1", "2", "ABSTAIN"))

        return {
            "visit_id": rec["visit_id"],
            "triage_level": triage_action,
            "department": dept_final,
            "red_flags": detected_flags,
            "confidence": core["confidence"],
            "acuity_score": int(ctx_eval["acuity_score"]),
            "severity_band": ctx_eval["severity_band"],
            "doctor_brief": doctor_brief,
            "level_reasoning": level_reasoning,
            "prescription_analysis": ctx_eval.get("prescription_analysis"),
            "rx_impact_comparison": rx_impact_comparison,
            "medicine_validations": list(ctx_eval.get("medicine_validations") or []),
            "condition_intelligence": ctx_eval.get("condition_intelligence"),
            "history_impact": ctx_eval.get("history_impact"),
            "context_notes": ctx_eval["context_notes"],
            "history_summary": ctx_eval["history"],
            "decision_reason": core["reason"],
            "emergency_probability": round(float(adj_triage_probs[0, 0] + adj_triage_probs[0, 1]), 4),
            "unassessable_probability": round(float(ens["unassess_prob"][0]), 4),
            "level_probabilities": {
                str(lvl): round(float(adj_triage_probs[0, lvl - 1]), 4) for lvl in range(1, 6)
            },
            "expected_costs": expected_costs,
            "naive_comparison": {
                "if_else_vital_level": if_else_vital,
                "plain_argmax_level": plain_argmax,
                "saved_vs_if_else": saved_vs_if_else,
                "saved_vs_plain_argmax": saved_vs_argmax,
            },
            "contextual_clues": contextual_clues,
            "masking_alerts": masking_alerts,
            "masking_checks": masking_checks,
            "section8_checks": section8_checks,
            "guided_questions": guided_questions,
            "escalation_actions": escalation_actions,
            "vitals_summary": vitals_summary,
            "triggered_critical_rules": esc_dict["triggered_rules"],
            "triggered_amber_rules": esc_dict["amber_rules"],
            "cleaned_vitals": esc_dict["cleaned_vitals"],
            "clinical_alerts": clinical_alerts,
            "top_red_flag_scores": top_rf_scores,
            "source_type": rec.get("source_type", "unknown"),
            "sensor_metadata": rec.get("sensor_metadata"),
            "clinician_assisting_notice": (
                "FirstPulse OPD is a clinician-assisting decision-support tool. "
                "Final triage assignment remains with the attending nurse/clinician."
            ),
        }
