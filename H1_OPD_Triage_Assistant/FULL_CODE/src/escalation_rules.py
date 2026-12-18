"""Deterministic Section 8 critical-vital escalation layer for TriageGuard.

Runs BEFORE any ML model and overrides the predicted triage level whenever
sanitized recorded vitals cross ``triage_primer.md`` Step A (Level 1), Step B
(Level 2 danger-zone), or Step C (Level 3 amber) thresholds.

Every triggered rule emits a structured, human-readable explanation for nurses
and judges, plus audit metadata showing any vital sanitization applied first.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .vitals_cleaner import CleanedVitals, clean_vitals_record


@dataclass(frozen=True)
class TriggeredRule:
    """Single deterministic clinical vital-sign rule that fired."""

    rule_id: str
    level: int                     # 1 (Resuscitation), 2 (Emergent danger), or 3 (Amber)
    severity: str                  # "LEVEL_1_CRITICAL" | "LEVEL_2_DANGER" | "LEVEL_3_AMBER"
    vital_name: str
    observed_value: float
    threshold_desc: str
    explanation: str
    forced_red_flags: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EscalationResult:
    """Full deterministic escalation assessment for a patient intake record."""

    forced_level: Optional[int]          # 1 or 2 for Section 8 critical escalation; else None
    amber_floor_level: Optional[int]     # 3 if an amber vital sign is present; else None
    triggered_rules: List[TriggeredRule] = field(default_factory=list)
    amber_rules: List[TriggeredRule] = field(default_factory=list)
    forced_red_flags: List[str] = field(default_factory=list)
    cleaned_vitals: Optional[CleanedVitals] = None

    @property
    def all_rules(self) -> List[TriggeredRule]:
        return self.triggered_rules + self.amber_rules

    def to_dict(self) -> Dict[str, Any]:
        return {
            "forced_level": self.forced_level,
            "amber_floor_level": self.amber_floor_level,
            "triggered_rules": [r.to_dict() for r in self.triggered_rules],
            "amber_rules": [r.to_dict() for r in self.amber_rules],
            "forced_red_flags": list(self.forced_red_flags),
            "cleaned_vitals": self.cleaned_vitals.to_dict() if self.cleaned_vitals else None,
        }


def evaluate_escalation(
    record: Mapping[str, Any],
    cleaned: Optional[CleanedVitals] = None,
) -> EscalationResult:
    """Evaluate all deterministic Section 8 vital escalation rules on sanitized vitals."""
    cv = cleaned if cleaned is not None else clean_vitals_record(record)
    age = cv.age_years_exact
    preg_y = cv.pregnant.strip().upper() == "Y"

    critical_rules: List[TriggeredRule] = []
    amber_rules: List[TriggeredRule] = []
    forced_flags: List[str] = []

    sbp, dbp, hr, temp_c, spo2 = cv.sbp, cv.dbp, cv.hr, cv.temp_c, cv.spo2

    # ------------------------------------------------------------------
    # STEP A: LEVEL 1 CRITICAL VITAL SIGN RULES
    # ------------------------------------------------------------------
    if spo2 is not None and spo2 < 85.0:
        critical_rules.append(
            TriggeredRule(
                rule_id="L1_SPO2_CRITICAL",
                level=1,
                severity="LEVEL_1_CRITICAL",
                vital_name="spo2_pct",
                observed_value=spo2,
                threshold_desc="SpO2 < 85%",
                explanation=f"Critical hypoxaemia: SpO2 {spo2:.0f}% (< 85%, Level 1 resuscitation).",
            )
        )

    if sbp is not None:
        if age >= 10.0 and sbp < 80.0:
            critical_rules.append(
                TriggeredRule(
                    rule_id="L1_SBP_SHOCK_ADULT_TEEN",
                    level=1,
                    severity="LEVEL_1_CRITICAL",
                    vital_name="bp_systolic",
                    observed_value=sbp,
                    threshold_desc="Age >= 10y and SBP < 80 mmHg",
                    explanation=f"Severe hypotension / shock: systolic BP {sbp:.0f} mmHg (< 80 mmHg at age {age:.1f}y).",
                )
            )
        elif age < (1.0 / 12.0) and sbp < 60.0:
            critical_rules.append(
                TriggeredRule(
                    rule_id="L1_SBP_SHOCK_PALS_NEONATE",
                    level=1,
                    severity="LEVEL_1_CRITICAL",
                    vital_name="bp_systolic",
                    observed_value=sbp,
                    threshold_desc="Neonate < 1m and SBP < 60 mmHg (PALS)",
                    explanation=f"Neonatal shock (PALS): systolic BP {sbp:.0f} mmHg (< 60 mmHg).",
                )
            )
        elif (1.0 / 12.0) <= age < 1.0 and sbp < 70.0:
            critical_rules.append(
                TriggeredRule(
                    rule_id="L1_SBP_SHOCK_PALS_INFANT",
                    level=1,
                    severity="LEVEL_1_CRITICAL",
                    vital_name="bp_systolic",
                    observed_value=sbp,
                    threshold_desc="Infant 1–12m and SBP < 70 mmHg (PALS)",
                    explanation=f"Infant shock (PALS): systolic BP {sbp:.0f} mmHg (< 70 mmHg).",
                )
            )
        elif 1.0 <= age < 10.0:
            pals_cut = 70.0 + 2.0 * int(math.floor(age))
            if sbp < pals_cut:
                critical_rules.append(
                    TriggeredRule(
                        rule_id="L1_SBP_SHOCK_PALS_CHILD",
                        level=1,
                        severity="LEVEL_1_CRITICAL",
                        vital_name="bp_systolic",
                        observed_value=sbp,
                        threshold_desc=f"Child 1–<10y and SBP < {pals_cut:.0f} mmHg (PALS 70 + 2*age)",
                        explanation=f"Paediatric hypotension/shock (PALS): systolic BP {sbp:.0f} mmHg (< {pals_cut:.0f} mmHg for age {int(math.floor(age))}y).",
                    )
                )

    if hr is not None and age < 8.0 and hr < 60.0:
        critical_rules.append(
            TriggeredRule(
                rule_id="L1_CHILD_BRADYCARDIA",
                level=1,
                severity="LEVEL_1_CRITICAL",
                vital_name="pulse_bpm",
                observed_value=hr,
                threshold_desc="Age < 8y and HR < 60 /min",
                explanation=f"Critical paediatric bradycardia: pulse {hr:.0f} /min (< 60 /min at age {age:.2f}y).",
            )
        )

    # ------------------------------------------------------------------
    # STEP B: LEVEL 2 DANGER-ZONE VITAL SIGN RULES
    # ------------------------------------------------------------------
    if spo2 is not None and 85.0 <= spo2 < 92.0:
        critical_rules.append(
            TriggeredRule(
                rule_id="L2_SPO2_HYPOXIA",
                level=2,
                severity="LEVEL_2_DANGER",
                vital_name="spo2_pct",
                observed_value=spo2,
                threshold_desc="SpO2 < 92%",
                explanation=f"Danger-zone hypoxaemia: SpO2 {spo2:.0f}% (< 92%).",
            )
        )

    if temp_c is not None:
        if temp_c <= 35.0:
            critical_rules.append(
                TriggeredRule(
                    rule_id="L2_HYPOTHERMIA",
                    level=2,
                    severity="LEVEL_2_DANGER",
                    vital_name="temp_c",
                    observed_value=temp_c,
                    threshold_desc="Temp <= 35.0 C",
                    explanation=f"Danger-zone hypothermia: temperature {temp_c:.1f} C (<= 35.0 C).",
                )
            )
        elif age < 0.25 and temp_c >= 38.0:
            forced_flags.append("RF_HIGH_FEVER_INFANT")
            critical_rules.append(
                TriggeredRule(
                    rule_id="L2_INFANT_FEVER_LT3M",
                    level=2,
                    severity="LEVEL_2_DANGER",
                    vital_name="temp_c",
                    observed_value=temp_c,
                    threshold_desc="Infant < 3m and Temp >= 38.0 C",
                    explanation=f"High fever in infant < 3 months: {temp_c:.1f} C (>= 38.0 C); sets RF_HIGH_FEVER_INFANT.",
                    forced_red_flags=("RF_HIGH_FEVER_INFANT",),
                )
            )
        elif age < 0.25 and temp_c < 36.0:
            critical_rules.append(
                TriggeredRule(
                    rule_id="L2_INFANT_HYPOTHERMIA_LT3M",
                    level=2,
                    severity="LEVEL_2_DANGER",
                    vital_name="temp_c",
                    observed_value=temp_c,
                    threshold_desc="Infant < 3m and Temp < 36.0 C",
                    explanation=f"Neonatal/young-infant hypothermia (< 3 months): temperature {temp_c:.1f} C (< 36.0 C).",
                )
            )

    if hr is not None:
        if age < 0.25 and hr > 180.0:
            critical_rules.append(
                TriggeredRule(
                    rule_id="L2_HR_TACHY_INFANT_LT3M",
                    level=2,
                    severity="LEVEL_2_DANGER",
                    vital_name="pulse_bpm",
                    observed_value=hr,
                    threshold_desc="Age < 3m and HR > 180 /min",
                    explanation=f"Danger-zone infant tachycardia (< 3m): pulse {hr:.0f} /min (> 180 /min).",
                )
            )
        elif 0.25 <= age < 3.0 and hr > 160.0:
            critical_rules.append(
                TriggeredRule(
                    rule_id="L2_HR_TACHY_CHILD_3M_3Y",
                    level=2,
                    severity="LEVEL_2_DANGER",
                    vital_name="pulse_bpm",
                    observed_value=hr,
                    threshold_desc="Age 3m–<3y and HR > 160 /min",
                    explanation=f"Danger-zone toddler tachycardia (3m–<3y): pulse {hr:.0f} /min (> 160 /min).",
                )
            )
        elif 3.0 <= age < 8.0 and hr > 140.0:
            critical_rules.append(
                TriggeredRule(
                    rule_id="L2_HR_TACHY_CHILD_3Y_8Y",
                    level=2,
                    severity="LEVEL_2_DANGER",
                    vital_name="pulse_bpm",
                    observed_value=hr,
                    threshold_desc="Age 3–<8y and HR > 140 /min",
                    explanation=f"Danger-zone child tachycardia (3–<8y): pulse {hr:.0f} /min (> 140 /min).",
                )
            )
        elif 8.0 <= age < 16.0 and (hr > 120.0 or hr <= 40.0):
            critical_rules.append(
                TriggeredRule(
                    rule_id="L2_HR_CRITICAL_8Y_15Y",
                    level=2,
                    severity="LEVEL_2_DANGER",
                    vital_name="pulse_bpm",
                    observed_value=hr,
                    threshold_desc="Age 8–<16y and (HR > 120 or HR <= 40 /min)",
                    explanation=f"Danger-zone school-age heart rate (8–<16y): pulse {hr:.0f} /min.",
                )
            )
        elif age >= 16.0 and (hr >= 131.0 or hr <= 40.0):
            critical_rules.append(
                TriggeredRule(
                    rule_id="L2_HR_CRITICAL_ADULT",
                    level=2,
                    severity="LEVEL_2_DANGER",
                    vital_name="pulse_bpm",
                    observed_value=hr,
                    threshold_desc="Age >= 16y and (HR >= 131 or HR <= 40 /min)",
                    explanation=f"Danger-zone adult heart rate (NEWS2): pulse {hr:.0f} /min.",
                )
            )

    if sbp is not None:
        if age >= 10.0 and 80.0 <= sbp <= 90.0:
            critical_rules.append(
                TriggeredRule(
                    rule_id="L2_SBP_HYPOTENSION",
                    level=2,
                    severity="LEVEL_2_DANGER",
                    vital_name="bp_systolic",
                    observed_value=sbp,
                    threshold_desc="Age >= 10y and SBP <= 90 mmHg",
                    explanation=f"Danger-zone hypotension: systolic BP {sbp:.0f} mmHg (<= 90 mmHg).",
                )
            )
        if age >= 16.0 and sbp >= 220.0:
            critical_rules.append(
                TriggeredRule(
                    rule_id="L2_SBP_HYPERTENSIVE_CRISIS",
                    level=2,
                    severity="LEVEL_2_DANGER",
                    vital_name="bp_systolic",
                    observed_value=sbp,
                    threshold_desc="Age >= 16y and SBP >= 220 mmHg",
                    explanation=f"Severe hypertension / crisis range: systolic BP {sbp:.0f} mmHg (>= 220 mmHg).",
                )
            )

    if preg_y and ((sbp is not None and sbp >= 160.0) or (dbp is not None and dbp >= 110.0)):
        obs = sbp if (sbp is not None and sbp >= 160.0) else float(dbp)
        vname = "bp_systolic" if (sbp is not None and sbp >= 160.0) else "bp_diastolic"
        critical_rules.append(
            TriggeredRule(
                rule_id="L2_PREGNANCY_SEVERE_HTN",
                level=2,
                severity="LEVEL_2_DANGER",
                vital_name=vname,
                observed_value=obs,
                threshold_desc="Pregnant (Y) and (SBP >= 160 or DBP >= 110 mmHg)",
                explanation=(
                    f"Severe pregnancy hypertension (eclampsia risk): BP "
                    f"{sbp if sbp is not None else '?'}/{dbp if dbp is not None else '?'} mmHg (>= 160/110)."
                ),
            )
        )

    # ------------------------------------------------------------------
    # STEP C: LEVEL 3 AMBER VITAL SIGN RULES (non-emergency floor)
    # ------------------------------------------------------------------
    if spo2 is not None and 92.0 <= spo2 <= 93.0:
        amber_rules.append(
            TriggeredRule(
                rule_id="L3_SPO2_AMBER",
                level=3,
                severity="LEVEL_3_AMBER",
                vital_name="spo2_pct",
                observed_value=spo2,
                threshold_desc="SpO2 92–93%",
                explanation=f"Amber oxygen saturation: SpO2 {spo2:.0f}% (92–93%).",
            )
        )

    if temp_c is not None and age >= 0.25 and temp_c >= 39.1:
        amber_rules.append(
            TriggeredRule(
                rule_id="L3_HIGH_FEVER_AMBER",
                level=3,
                severity="LEVEL_3_AMBER",
                vital_name="temp_c",
                observed_value=temp_c,
                threshold_desc="Age >= 3m and Temp >= 39.1 C",
                explanation=f"High fever (amber vital): temperature {temp_c:.1f} C (>= 39.1 C).",
            )
        )

    if hr is not None and age >= 16.0 and 111.0 <= hr <= 130.0:
        amber_rules.append(
            TriggeredRule(
                rule_id="L3_HR_TACHY_AMBER_ADULT",
                level=3,
                severity="LEVEL_3_AMBER",
                vital_name="pulse_bpm",
                observed_value=hr,
                threshold_desc="Age >= 16y and HR 111–130 /min",
                explanation=f"Amber adult tachycardia: pulse {hr:.0f} /min (111–130 /min).",
            )
        )

    if preg_y and not (
        (sbp is not None and sbp >= 160.0) or (dbp is not None and dbp >= 110.0)
    ):
        if (sbp is not None and 140.0 <= sbp <= 159.0) or (dbp is not None and 90.0 <= dbp <= 109.0):
            obs = sbp if (sbp is not None and 140.0 <= sbp <= 159.0) else float(dbp)
            vname = "bp_systolic" if (sbp is not None and 140.0 <= sbp <= 159.0) else "bp_diastolic"
            amber_rules.append(
                TriggeredRule(
                    rule_id="L3_PREGNANCY_MILD_HTN_AMBER",
                    level=3,
                    severity="LEVEL_3_AMBER",
                    vital_name=vname,
                    observed_value=obs,
                    threshold_desc="Pregnant (Y) and (SBP 140–159 or DBP 90–109 mmHg)",
                    explanation=(
                        f"Mild/moderate pregnancy hypertension (amber): BP "
                        f"{sbp if sbp is not None else '?'}/{dbp if dbp is not None else '?'} mmHg."
                    ),
                )
            )

    forced_level: Optional[int] = min((r.level for r in critical_rules), default=None)
    amber_floor_level: Optional[int] = 3 if amber_rules else None

    return EscalationResult(
        forced_level=forced_level,
        amber_floor_level=amber_floor_level,
        triggered_rules=critical_rules,
        amber_rules=amber_rules,
        forced_red_flags=sorted(set(forced_flags)),
        cleaned_vitals=cv,
    )


def check_critical_escalation(
    record: Mapping[str, Any],
) -> Tuple[Optional[int], List[Dict[str, Any]], List[str]]:
    """Return ``(forced_level, triggered_rules, forced_red_flags)`` for Section 8 overrides."""
    res = evaluate_escalation(record)
    return (
        res.forced_level,
        [r.to_dict() for r in res.triggered_rules],
        res.forced_red_flags,
    )
