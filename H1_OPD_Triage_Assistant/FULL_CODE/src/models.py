"""Multi-task ML models (Pure Sparse Multilingual Text + GBDT Meta-Stack) for TriageGuard.

Architecture (fast ~15s/fold on CPU, zero leakage):
  - Stage 1 (Pure Sparse Multilingual Text):
      TF-IDF (word 1..3 + char_wb 3..5) over complaints, conditions, and meds
      feeding fast sparse LogisticRegression classifiers for Triage, Emergency,
      Unassessable, Department, and all 30 Red Flags.
  - Stage 2 (Clinical + Text Meta-GBDT):
      LightGBM (or HistGradientBoosting fallback) combining all sanitized vital
      features, clinical ratios, Section 8 flags, medication-vital interactions,
      SVD text components, and leak-free Stage-1 text probabilities.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .decision_engine import DEPARTMENTS
from .features import build_text_series, extract_structured_dataframe

try:
    import lightgbm as lgb  # type: ignore[import-not-found]

    HAS_LIGHTGBM = True
except ImportError:
    lgb = None
    HAS_LIGHTGBM = False
    from sklearn.ensemble import HistGradientBoostingClassifier

RED_FLAG_CODES: Tuple[str, ...] = (
    "RF_CHEST_PAIN_CARDIAC",
    "RF_STROKE_SIGNS",
    "RF_RESP_DISTRESS",
    "RF_ALTERED_SENSORIUM",
    "RF_SEIZURE",
    "RF_SEVERE_BLEEDING",
    "RF_PREGNANCY_BLEEDING",
    "RF_ECLAMPSIA_SIGNS",
    "RF_REDUCED_FETAL_MOVEMENT",
    "RF_POISONING",
    "RF_SNAKEBITE",
    "RF_SCORPION_STING",
    "RF_SEVERE_DEHYDRATION",
    "RF_HIGH_FEVER_INFANT",
    "RF_CHILD_DANGER_SIGNS",
    "RF_SEPSIS_SIGNS",
    "RF_MENINGITIS_SIGNS",
    "RF_DENGUE_WARNING",
    "RF_SUICIDAL",
    "RF_ACUTE_PSYCHOSIS_AGITATION",
    "RF_TRAUMA_MAJOR",
    "RF_ANAPHYLAXIS",
    "RF_DKA_SIGNS",
    "RF_HYPOGLYCAEMIA",
    "RF_HEAT_STROKE",
    "RF_ACUTE_ABDOMEN",
    "RF_THUNDERCLAP_HEADACHE",
    "RF_TESTICULAR_TORSION",
    "RF_EYE_EMERGENCY",
    "RF_BURNS_MAJOR",
)


def _make_gbdt(
    n_estimators: int = 160,
    learning_rate: float = 0.07,
    num_leaves: int = 24,
    max_depth: int = -1,
    min_child_samples: int = 20,
    random_state: int = 42,
) -> Any:
    if HAS_LIGHTGBM:
        return lgb.LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            max_depth=max_depth,
            min_child_samples=min_child_samples,
            max_bin=63,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=0.5,
            reg_lambda=1.0,
            force_col_wise=True,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
    return HistGradientBoostingClassifier(
        max_iter=n_estimators,
        learning_rate=learning_rate,
        max_leaf_nodes=num_leaves,
        max_depth=None if max_depth <= 0 else max_depth,
        min_samples_leaf=min_child_samples,
        l2_regularization=1.0,
        random_state=random_state,
    )


class TextTabularFeaturizer:
    """Fits sparse TF-IDF + SVD strictly on a training fold (no dense scaler inside CSR)."""

    def __init__(self, svd_components: int = 24, random_state: int = 42) -> None:
        self.cc_word = TfidfVectorizer(
            ngram_range=(1, 3),
            min_df=2,
            max_features=10000,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        self.cc_char = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=3,
            max_features=12000,
            sublinear_tf=True,
        )
        self.cond_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=1500,
            sublinear_tf=True,
        )
        self.med_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=2000,
            sublinear_tf=True,
        )
        self.svd = TruncatedSVD(n_components=svd_components, random_state=random_state)
        self.feature_names: List[str] = []

    def fit_transform(
        self,
        df: pd.DataFrame,
        struct_df: Optional[pd.DataFrame] = None,
    ) -> Tuple[sparse.csr_matrix, np.ndarray]:
        if struct_df is None:
            struct_df = extract_structured_dataframe(df)
        self.feature_names = list(struct_df.columns)

        cc, cond, med = build_text_series(df)
        x_cc_w = self.cc_word.fit_transform(cc)
        x_cc_c = self.cc_char.fit_transform(cc)
        x_cond = self.cond_vec.fit_transform(cond)
        x_med = self.med_vec.fit_transform(med)

        cc_combined = sparse.hstack([x_cc_w, x_cc_c], format="csr")
        svd_feats = self.svd.fit_transform(cc_combined).astype(np.float32)

        # Keep Stage-1 matrix purely sparse TF-IDF for 10x faster convergence
        x_text_sparse = sparse.hstack([x_cc_w, x_cc_c, x_cond, x_med], format="csr")
        x_struct_raw = struct_df.to_numpy(dtype=np.float32)
        x_dense = np.hstack([x_struct_raw, svd_feats]).astype(np.float32)
        return x_text_sparse, x_dense

    def transform(
        self,
        df: pd.DataFrame,
        struct_df: Optional[pd.DataFrame] = None,
    ) -> Tuple[sparse.csr_matrix, np.ndarray]:
        if struct_df is None:
            struct_df = extract_structured_dataframe(df)
        cc, cond, med = build_text_series(df)
        x_cc_w = self.cc_word.transform(cc)
        x_cc_c = self.cc_char.transform(cc)
        x_cond = self.cond_vec.transform(cond)
        x_med = self.med_vec.transform(med)

        cc_combined = sparse.hstack([x_cc_w, x_cc_c], format="csr")
        svd_feats = self.svd.transform(cc_combined).astype(np.float32)

        x_text_sparse = sparse.hstack([x_cc_w, x_cc_c, x_cond, x_med], format="csr")
        x_struct_raw = struct_df[self.feature_names].to_numpy(dtype=np.float32)
        x_dense = np.hstack([x_struct_raw, svd_feats]).astype(np.float32)
        return x_text_sparse, x_dense


@dataclass
class FoldBundle:
    """Stage-1 sparse text linear models + Stage-2 GBDT meta-models for one CV fold."""

    fold_id: int
    featurizer: TextTabularFeaturizer

    lin_triage: LogisticRegression
    lin_emerg: LogisticRegression
    lin_unassess: LogisticRegression
    lin_dept: LogisticRegression
    lin_rf: Dict[str, Optional[LogisticRegression]]

    gbdt_triage: Any
    gbdt_emerg: Any
    gbdt_unassess: Any
    gbdt_dept: Any
    gbdt_rf: Dict[str, Optional[Any]]

    dept_classes: List[str] = field(default_factory=lambda: list(DEPARTMENTS))
    rf_codes: List[str] = field(default_factory=lambda: list(RED_FLAG_CODES))

    def _stage1_predict_probs(self, x_text_sparse: sparse.csr_matrix) -> Dict[str, np.ndarray]:
        p_tri = self.lin_triage.predict_proba(x_text_sparse)
        p_em = self.lin_emerg.predict_proba(x_text_sparse)[:, 1:2]
        p_un = self.lin_unassess.predict_proba(x_text_sparse)[:, 1:2]
        p_dep = self.lin_dept.predict_proba(x_text_sparse)

        n = x_text_sparse.shape[0]
        p_rf = np.zeros((n, len(self.rf_codes)), dtype=np.float32)
        for j, code in enumerate(self.rf_codes):
            clf = self.lin_rf.get(code)
            if clf is not None:
                p_rf[:, j] = clf.predict_proba(x_text_sparse)[:, 1]

        meta = np.hstack([p_tri, p_em, p_un, p_dep, p_rf]).astype(np.float32)
        return {
            "p_tri": p_tri,
            "p_em": p_em[:, 0],
            "p_un": p_un[:, 0],
            "p_dep": p_dep,
            "p_rf": p_rf,
            "meta": meta,
        }

    def predict_components(
        self,
        df: pd.DataFrame,
        struct_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, np.ndarray]:
        """Predict blended Stage-1 text and Stage-2 GBDT probabilities."""
        if struct_df is None:
            struct_df = extract_structured_dataframe(df)
        x_text_sparse, x_dense = self.featurizer.transform(df, struct_df=struct_df)
        s1 = self._stage1_predict_probs(x_text_sparse)
        x_stage2 = np.hstack([x_dense, s1["meta"]]).astype(np.float32)

        p2_tri = self.gbdt_triage.predict_proba(x_stage2)
        p2_em = self.gbdt_emerg.predict_proba(x_stage2)[:, 1]
        p2_un = self.gbdt_unassess.predict_proba(x_stage2)[:, 1]
        p2_dep = self.gbdt_dept.predict_proba(x_stage2)

        p2_rf = np.array(s1["p_rf"], copy=True)
        for j, code in enumerate(self.rf_codes):
            clf = self.gbdt_rf.get(code)
            if clf is not None:
                p2_rf[:, j] = 0.70 * clf.predict_proba(x_stage2)[:, 1] + 0.30 * s1["p_rf"][:, j]

        # Deterministic RF_HIGH_FEVER_INFANT rule (age < 3m and temp >= 38.0 C)
        if "is_infant_under_3m" in struct_df.columns:
            inf_mask = (struct_df["is_infant_under_3m"].values > 0.5) & (struct_df["temp_ge_38"].values > 0.5)
            rf_idx = self.rf_codes.index("RF_HIGH_FEVER_INFANT")
            p2_rf[inf_mask, rf_idx] = np.maximum(p2_rf[inf_mask, rf_idx], 0.99)

        triage_probs = 0.80 * p2_tri + 0.20 * s1["p_tri"]
        emerg_prob = 0.80 * p2_em + 0.20 * s1["p_em"]
        unassess_prob = 0.82 * p2_un + 0.18 * s1["p_un"]
        dept_probs = 0.78 * p2_dep + 0.22 * s1["p_dep"]

        return {
            "triage_probs": triage_probs,
            "emerg_prob": emerg_prob,
            "unassess_prob": unassess_prob,
            "dept_probs": dept_probs,
            "rf_probs": p2_rf,
        }


def fit_fold_bundle(
    fold_id: int,
    tr_df: pd.DataFrame,
    tr_struct: pd.DataFrame,
    y_level_tr: np.ndarray,
    y_emerg_tr: np.ndarray,
    y_unassess_tr: np.ndarray,
    y_dept_tr: np.ndarray,
    y_assess_tr: np.ndarray,
    y_rf_tr: np.ndarray,
    random_state: int = 42,
) -> FoldBundle:
    """Fit Stage-1 sparse text linear models + Stage-2 GBDTs for a single fold."""
    t_s = time.time()
    featurizer = TextTabularFeaturizer(svd_components=24, random_state=random_state + fold_id)
    x_text_sparse, x_dense = featurizer.fit_transform(tr_df, struct_df=tr_struct)
    print(
        f"      [Fold {fold_id + 1}] Featurized ({x_text_sparse.shape[1]} text-sparse, {x_dense.shape[1]} dense) in {time.time() - t_s:.1f}s",
        flush=True,
    )

    # 2-fold internal OOF on pure sparse TF-IDF for leak-free Stage-2 meta features
    t_s = time.time()
    n_tr = len(tr_df)
    n_meta = 5 + 1 + 1 + len(DEPARTMENTS) + len(RED_FLAG_CODES)
    inner_oof_meta = np.zeros((n_tr, n_meta), dtype=np.float32)
    strat_key = np.where(y_unassess_tr == 1, 5, y_level_tr)
    inner_skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=random_state + fold_id)

    for in_tr_idx, in_val_idx in inner_skf.split(np.zeros(n_tr), strat_key):
        xs_tr = x_text_sparse[in_tr_idx]
        xs_va = x_text_sparse[in_val_idx]

        lt = LogisticRegression(solver="lbfgs", C=2.0, max_iter=100, tol=3e-3)
        lt.fit(xs_tr, y_level_tr[in_tr_idx])
        p_tri = lt.predict_proba(xs_va)

        le = LogisticRegression(solver="liblinear", C=2.0, max_iter=100, tol=2e-3)
        le.fit(xs_tr, y_emerg_tr[in_tr_idx])
        p_em = le.predict_proba(xs_va)[:, 1:2]

        lu = LogisticRegression(solver="liblinear", C=2.5, max_iter=100, tol=2e-3)
        lu.fit(xs_tr, y_unassess_tr[in_tr_idx])
        p_un = lu.predict_proba(xs_va)[:, 1:2]

        ass_mask = y_assess_tr[in_tr_idx] == 1
        ld = LogisticRegression(solver="lbfgs", C=2.5, max_iter=100, tol=3e-3)
        ld.fit(xs_tr[ass_mask], y_dept_tr[in_tr_idx][ass_mask])
        p_dep = ld.predict_proba(xs_va)

        p_rf = np.zeros((len(in_val_idx), len(RED_FLAG_CODES)), dtype=np.float32)
        for j in range(len(RED_FLAG_CODES)):
            yj = y_rf_tr[in_tr_idx, j]
            if yj.sum() >= 2:
                lr = LogisticRegression(solver="liblinear", C=3.5, max_iter=100, tol=2e-3)
                lr.fit(xs_tr, yj)
                p_rf[:, j] = lr.predict_proba(xs_va)[:, 1]

        inner_oof_meta[in_val_idx] = np.hstack([p_tri, p_em, p_un, p_dep, p_rf]).astype(np.float32)

    print(f"      [Fold {fold_id + 1}] Stage-1 inner OOF done in {time.time() - t_s:.1f}s", flush=True)

    # Full Stage-1 linear text models
    t_s = time.time()
    lin_triage = LogisticRegression(solver="lbfgs", C=2.0, max_iter=120, tol=2e-3)
    lin_triage.fit(x_text_sparse, y_level_tr)

    lin_emerg = LogisticRegression(solver="liblinear", C=2.0, max_iter=120, tol=1e-3)
    lin_emerg.fit(x_text_sparse, y_emerg_tr)

    lin_unassess = LogisticRegression(solver="liblinear", C=2.5, max_iter=120, tol=1e-3)
    lin_unassess.fit(x_text_sparse, y_unassess_tr)

    ass_full = y_assess_tr == 1
    lin_dept = LogisticRegression(solver="lbfgs", C=2.5, max_iter=120, tol=2e-3)
    lin_dept.fit(x_text_sparse[ass_full], y_dept_tr[ass_full])

    lin_rf: Dict[str, Optional[LogisticRegression]] = {}
    for j, code in enumerate(RED_FLAG_CODES):
        yj = y_rf_tr[:, j]
        if yj.sum() >= 2:
            lr = LogisticRegression(solver="liblinear", C=3.5, max_iter=120, tol=1e-3)
            lr.fit(x_text_sparse, yj)
            lin_rf[code] = lr
        else:
            lin_rf[code] = None
    print(f"      [Fold {fold_id + 1}] Stage-1 full linear done in {time.time() - t_s:.1f}s", flush=True)

    # Stage-2 GBDT meta-models
    t_s = time.time()
    x_stage2 = np.hstack([x_dense, inner_oof_meta]).astype(np.float32)

    gbdt_triage = _make_gbdt(n_estimators=160, learning_rate=0.07, num_leaves=24, min_child_samples=25, random_state=random_state + fold_id)
    gbdt_triage.fit(x_stage2, y_level_tr)

    gbdt_emerg = _make_gbdt(n_estimators=160, learning_rate=0.07, num_leaves=20, min_child_samples=20, random_state=random_state + fold_id)
    gbdt_emerg.fit(x_stage2, y_emerg_tr)

    gbdt_unassess = _make_gbdt(n_estimators=110, learning_rate=0.08, num_leaves=16, min_child_samples=15, random_state=random_state + fold_id)
    gbdt_unassess.fit(x_stage2, y_unassess_tr)

    gbdt_dept = _make_gbdt(n_estimators=120, learning_rate=0.09, num_leaves=16, max_depth=6, min_child_samples=25, random_state=random_state + fold_id)
    gbdt_dept.fit(x_stage2[ass_full], y_dept_tr[ass_full])

    gbdt_rf: Dict[str, Optional[Any]] = {}
    for j, code in enumerate(RED_FLAG_CODES):
        yj = y_rf_tr[:, j]
        if int(yj.sum()) >= 8:
            clf = _make_gbdt(
                n_estimators=80,
                learning_rate=0.07,
                num_leaves=10,
                max_depth=4,
                min_child_samples=8,
                random_state=random_state + fold_id + j,
            )
            clf.fit(x_stage2, yj)
            gbdt_rf[code] = clf
        else:
            gbdt_rf[code] = None
    print(f"      [Fold {fold_id + 1}] Stage-2 GBDTs done in {time.time() - t_s:.1f}s", flush=True)

    return FoldBundle(
        fold_id=fold_id,
        featurizer=featurizer,
        lin_triage=lin_triage,
        lin_emerg=lin_emerg,
        lin_unassess=lin_unassess,
        lin_dept=lin_dept,
        lin_rf=lin_rf,
        gbdt_triage=gbdt_triage,
        gbdt_emerg=gbdt_emerg,
        gbdt_unassess=gbdt_unassess,
        gbdt_dept=gbdt_dept,
        gbdt_rf=gbdt_rf,
    )


def blend_emerg_into_triage(
    triage_probs: np.ndarray,
    emerg_prob: np.ndarray,
    emerg_weight: float = 0.55,
    temp: float = 1.0,
) -> np.ndarray:
    """Reconcile 5-class probabilities with dedicated binary emergency probability + temperature."""
    p = np.clip(np.asarray(triage_probs, dtype=np.float64), 1e-7, 1.0)
    if temp != 1.0:
        logits = np.log(p) / max(0.2, temp)
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)

    p_em_5 = p[:, 0] + p[:, 1]
    p_em_target = np.clip(
        (1.0 - emerg_weight) * p_em_5 + emerg_weight * np.clip(emerg_prob, 1e-7, 1.0 - 1e-7),
        1e-6,
        1.0 - 1e-6,
    )
    p_non_target = 1.0 - p_em_target

    out = p.copy()
    em_denom = np.maximum(p_em_5, 1e-7)
    out[:, 0] = p[:, 0] / em_denom * p_em_target
    out[:, 1] = p[:, 1] / em_denom * p_em_target

    non_denom = np.maximum(p[:, 2] + p[:, 3] + p[:, 4], 1e-7)
    out[:, 2] = p[:, 2] / non_denom * p_non_target
    out[:, 3] = p[:, 3] / non_denom * p_non_target
    out[:, 4] = p[:, 4] / non_denom * p_non_target
    return out
