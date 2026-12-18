"""Bayes Expected-Cost Decision Engine aligned with ``evaluate.py`` and ``triage_primer.md``.

Applies deterministic Section 8 critical-vital overrides first, then selects
the cost-optimal action in ``{1, 2, 3, 4, 5, ABSTAIN}`` under the exact
asymmetric cost matrix from ``evaluate.py`` plus primer clinical constraints.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

COST_MISSED_EMERGENCY = 20.0
COST_UNDER_PER_LEVEL = 2.0
COST_OVER_PER_LEVEL = 1.0
COST_OVER_CAP = 4.0
COST_ABSTAIN_ASSESSABLE = 1.5
COST_ABSTAIN_OK = 0.0

DEPARTMENTS: Tuple[str, ...] = (
    "General Medicine",
    "Paediatrics",
    "Obstetrics & Gynaecology",
    "General Surgery",
    "Orthopaedics",
    "ENT",
    "Ophthalmology",
    "Dermatology",
    "Psychiatry",
    "Dental",
    "Cardiology",
    "Pulmonology/Chest & TB",
    "Emergency/Casualty",
)

NON_EMERGENCY_DEPTS = [d for d in DEPARTMENTS if d != "Emergency/Casualty"]
PAEDS_REDIRECT_MEDICAL = {"General Medicine", "Pulmonology/Chest & TB", "Cardiology"}


def _build_cost_matrix() -> np.ndarray:
    """Return 5x5 cost matrix C[true_idx 0..4, pred_idx 0..4] matching evaluate.py."""
    mat = np.zeros((5, 5), dtype=np.float64)
    for t_idx in range(5):
        t = t_idx + 1
        emerg = t <= 2
        for p_idx in range(5):
            p = p_idx + 1
            if emerg:
                mat[t_idx, p_idx] = 0.0 if p <= 2 else COST_MISSED_EMERGENCY
            elif p > t:
                mat[t_idx, p_idx] = COST_UNDER_PER_LEVEL * (p - t)
            elif p < t:
                mat[t_idx, p_idx] = min(COST_OVER_PER_LEVEL * (t - p), COST_OVER_CAP)
            else:
                mat[t_idx, p_idx] = 0.0
    return mat


COST_MATRIX_5X5 = _build_cost_matrix()


@dataclass
class DecisionConfig:
    """Tunable parameters calibrated strictly on 5-fold OOF predictions."""

    emerg_cost_multiplier: float = 1.0      # Scales missed-emergency weight around 20.0
    abstain_cost_multiplier: float = 1.0    # Scales nurse-time penalty around 1.5
    abstain_min_prob: float = 0.35          # Minimum P(unassessable) to allow ABSTAIN when non-vital
    rf_escalate_prob: float = 0.50          # If any RF prob >= threshold, cap level at <= 2
    l1_prob_threshold: float = 0.45         # Choose Level 1 over Level 2 if P(L1) >= threshold when L<=2
    enforce_amber_floor: bool = False       # Whether Section 3 amber vitals cap level at <= 3
    use_amber_soft_boost: float = 0.0       # Optional penalty for predicting >3 when amber fires


def expected_costs_batch(
    probs_1_to_5: np.ndarray,
    p_unassess: np.ndarray,
    cfg: DecisionConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute expected cost for actions [L1, L2, L3, L4, L5] and ABSTAIN."""
    p = np.asarray(probs_1_to_5, dtype=np.float64)
    p = np.clip(p, 0.0, 1.0)
    row_sums = np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    p = p / row_sums

    cost_mat = COST_MATRIX_5X5.copy()
    cost_mat[:2, 2:] *= cfg.emerg_cost_multiplier

    # Shape: (N, 5)
    exp_lvl_costs = p @ cost_mat

    # E[Cost(ABSTAIN)] = 1.5 * (1 - p_unassess) * (p_3 + p_4 + p_5)
    p_non_emerg = p[:, 2] + p[:, 3] + p[:, 4]
    p_u = np.clip(np.asarray(p_unassess, dtype=np.float64), 0.0, 1.0)
    exp_abstain_cost = (COST_ABSTAIN_ASSESSABLE * cfg.abstain_cost_multiplier) * (1.0 - p_u) * p_non_emerg

    return exp_lvl_costs, exp_abstain_cost


def decide_triage_batch(
    probs_1_to_5: np.ndarray,
    p_unassess: np.ndarray,
    forced_levels: Sequence[Optional[int]],
    amber_floors: Sequence[Optional[int]],
    age_years_exact: Sequence[float],
    rf_probs: Optional[np.ndarray] = None,
    rf_detected_mask: Optional[np.ndarray] = None,
    cfg: Optional[DecisionConfig] = None,
) -> Tuple[List[Any], np.ndarray, List[str]]:
    """Select final triage actions (1..5 or 'ABSTAIN'), confidences, and reason tags."""
    cfg = cfg or DecisionConfig()
    exp_lvl, exp_abs = expected_costs_batch(probs_1_to_5, p_unassess, cfg)
    n = len(probs_1_to_5)

    actions: List[Any] = []
    confidences = np.zeros(n, dtype=np.float64)
    reasons: List[str] = []

    max_rf = rf_probs.max(axis=1) if rf_probs is not None else np.zeros(n)

    for i in range(n):
        f_lvl = forced_levels[i]
        a_lvl = amber_floors[i]
        age = float(age_years_exact[i])
        p_row = probs_1_to_5[i]
        p_u = float(p_unassess[i])
        has_rf = bool(rf_detected_mask[i]) if rf_detected_mask is not None else bool(max_rf[i] >= cfg.rf_escalate_prob)

        # 1. Section 8 Mandatory Level-1 Override
        if f_lvl == 1:
            actions.append(1)
            confidences[i] = float(max(0.85, min(0.99, 0.85 + 0.14 * p_row[0])))
            reasons.append("section8_level1_override")
            continue

        # Build candidate level indices 0..4 (representing levels 1..5)
        allowed = [True, True, True, True, True]
        reason = "bayes_expected_cost"

        # Section 8 Mandatory Level-2 Danger Override
        if f_lvl == 2:
            allowed[2] = allowed[3] = allowed[4] = False
            reason = "section8_level2_override"
        elif has_rf:
            allowed[2] = allowed[3] = allowed[4] = False
            reason = "red_flag_level2_constraint"

        # Section 3 Step D: Infants < 3 months are never Level 5
        if age < 0.25:
            allowed[4] = False

        # Section 3 Step C: Optional amber floor
        if cfg.enforce_amber_floor and a_lvl == 3 and allowed[3]:
            allowed[3] = allowed[4] = False
            if reason == "bayes_expected_cost":
                reason = "section3_amber_floor"

        # Check ABSTAIN eligibility: allowed if not blocked by Section 8 vitals & meets p_u threshold (or extreme emergency uncertainty)
        can_abstain = (f_lvl is None) and (p_u >= cfg.abstain_min_prob)

        best_cost = float("inf")
        best_action: Any = 4
        for idx in range(5):
            if not allowed[idx]:
                continue
            c = float(exp_lvl[i, idx])
            if idx >= 3 and a_lvl == 3 and cfg.use_amber_soft_boost > 0:
                c += cfg.use_amber_soft_boost
            if c < best_cost:
                best_cost = c
                best_action = idx + 1

        if can_abstain and float(exp_abs[i]) < best_cost:
            best_cost = float(exp_abs[i])
            best_action = "ABSTAIN"
            reason = "section7_bayes_abstain"

        # Distinguish Level 1 vs Level 2 clinically when emergency is chosen
        if best_action == 2 and allowed[0] and p_row[0] >= cfg.l1_prob_threshold and p_row[0] >= p_row[1] * 0.85:
            best_action = 1

        # Confidence in [0.05, 0.99] derived from probability / normalized expected cost
        if best_action == "ABSTAIN":
            conf = float(np.clip(p_u, 0.10, 0.95))
        else:
            p_emerg = float(p_row[0] + p_row[1])
            if best_action <= 2:
                conf = float(np.clip(max(p_emerg, 1.0 - best_cost / 4.0), 0.50, 0.99))
            else:
                conf = float(np.clip(max(float(p_row[best_action - 1]), 1.0 - best_cost / 5.0), 0.35, 0.98))

        actions.append(best_action)
        confidences[i] = round(conf, 4)
        reasons.append(reason)

    return actions, confidences, reasons


def route_departments_batch(
    actions: Sequence[Any],
    dept_probs: np.ndarray,
    dept_classes: Sequence[str],
    age_years_exact: Sequence[float],
    medical_mask: Optional[Sequence[bool]] = None,
) -> List[str]:
    """Apply Section 5 department routing rules on top of predicted department probabilities."""
    cls_list = list(dept_classes)
    emerg_idx = cls_list.index("Emergency/Casualty") if "Emergency/Casualty" in cls_list else -1
    paeds_idx = cls_list.index("Paediatrics") if "Paediatrics" in cls_list else -1

    routed: List[str] = []
    for i, act in enumerate(actions):
        if act == "ABSTAIN":
            routed.append("")
            continue
        lvl = int(act)
        if lvl <= 2:
            routed.append("Emergency/Casualty")
            continue

        probs = np.array(dept_probs[i], dtype=np.float64)
        if emerg_idx >= 0:
            probs[emerg_idx] = -1.0  # Emergency/Casualty is strictly for Levels 1 & 2

        age = float(age_years_exact[i])
        if age >= 12.0 and paeds_idx >= 0:
            # Children >= 12y don't go to Paediatrics per Section 5
            probs[paeds_idx] *= 0.05

        best_dept = cls_list[int(np.argmax(probs))]
        if age < 0.25 and best_dept in PAEDS_REDIRECT_MEDICAL:
            best_dept = "Paediatrics"
        elif age < 12.0 and best_dept in PAEDS_REDIRECT_MEDICAL:
            if medical_mask is None or bool(medical_mask[i]):
                best_dept = "Paediatrics"
        routed.append(best_dept)

    return routed
