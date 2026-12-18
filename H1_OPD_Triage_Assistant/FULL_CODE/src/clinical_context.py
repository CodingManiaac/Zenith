"""Dynamic clinical context, severity calibration, history reasoning & doctor brief builder.

Used by ``TriageEngine.predict_one()`` for live single-patient encounters so that:
1. Conversational / dynamic free-text inputs with normal vitals and mild or chronic
   complaints (e.g., recurring anxiety on small things) are NOT falsely pushed to
   Level 2 Emergency by out-of-distribution epistemic uncertainty + 23x Bayes weights.
2. Explicit severity modifiers ('severe', 'intense', 'worsening', 'high fever' even
   when measured temperature is normal/antipyretic-masked) dynamically elevate acuity.
3. Previous health history (known conditions + current medications) is explicitly
   reasoned over and factored into acuity & clinical warnings without hallucinating
   unrecorded diagnoses (like hypertension when BP and history are normal).
4. A concise, doctor-ready clinical reference brief is produced for every visit.
"""
from __future__ import annotations

import base64
import difflib
import json
import os
import re
import subprocess
import tempfile
import urllib.request
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .decision_engine import DecisionConfig

_ANXIETY_NONCRISIS_RE = re.compile(
    r"\b(anxiety|anxious|tense|tensed|tension|stress|stressed|worried|worry|"
    r"overthink\w*|nervous|panic\w*|restless|small things|overwhelmed|insomnia)\b",
    re.I,
)
_MILD_CHRONIC_RE = re.compile(
    r"\b(small things|small issue|little bit|mild|slight|minor|tiny|"
    r"frequently|often|sometimes|on and off|every day|everyday|always|"
    r"for months|since months|for years|since years|routine|follow[- ]?up|"
    r"check ?up|certificate|refill|thoda sa|halka|mamuli)\b",
    re.I,
)
_SEVERE_MODIFIER_RE = re.compile(
    r"\b(severe|very severe|intense|unbearable|excruciating|extreme|worst|"
    r"agonizing|terrible|horrible|rapidly worsening|getting worse|worsening|"
    r"continuous|non[- ]?stop|nonstop|can'?t walk|unable to walk|unable to stand|"
    r"can'?t eat|unable to eat|couldn'?t sleep|bahut tez dard|bahut zyada|assahya)\b",
    re.I,
)
_MODERATE_MODIFIER_RE = re.compile(
    r"\b(moderate|persistent|keeps coming|since \d+ days?|for \d+ days?|high pain|"
    r"body ache|headache|vomiting|dizziness|weakness|chills|rigors|shivering)\b",
    re.I,
)
_HIGH_FEVER_CLAIM_RE = re.compile(
    r"\b(very high fever|high fever|high grade fever|high temperature|burning up|"
    r"tez bukhar|tez bukhaar|102\b|103\b|104\b|105\b|rigors|severe chills)\b",
    re.I,
)
_ANY_FEVER_CLAIM_RE = re.compile(
    r"\b(fever|febrile|bukhar|bukhaar|hararat|jwar|jvaram|kaichal|taap|temperature)\b",
    re.I,
)
_HYPERTENSION_TEXT_RE = re.compile(
    r"\b(htn|hypertension|high bp|high blood pressure|bp spike)\b",
    re.I,
)
_ADMIN_CERT_RE = re.compile(
    r"\b(medical certificate|fitness certificate|sick leave|leave certificate|certificate|fitness|form sign|clearance)\b",
    re.I,
)
_ADMIN_REFILL_RE = re.compile(
    r"\b(refill|repeat prescription|dawai lene|dawai khatam|tablets over|medicine over|same medicine|repeat medicine|chashma|spectacles|glasses check)\b",
    re.I,
)
_LIVER_TEXT_RE = re.compile(
    r"\b(liver|hepatic|cirrhosis|jaundice|peeliya|piliya|yellow eyes|yellow skin|icterus|"
    r"hepatitis|fatty liver|ascites|dark urine|sgpt|sgot|bilirubin|cld|lactulose|rifaximin)\b",
    re.I,
)
_LIVER_DECOMP_RE = re.compile(
    r"(vomiting blood|khoon ki ulti|black stool|tarry stool|kaali tatti|confused|drowsy|behosh|"
    r"tremor|flapping|swollen belly|ascites|abdominal distension|pet phool)",
    re.I,
)
_TRUE_CRISIS_TEXT_RE = re.compile(
    r"(chest pain|chest tightness|chest pressure|chest heaviness|seene mein dard|chhati mein dard|सीने में दर्द|"
    r"stroke|face droop|mouth tilted|muh tedha|munh tedha|मुँह टेढ़ा|slurred|paralysis|lakwa|one[- ]sided weakness|"
    r"unconscious|unresponsive|not waking|complete mental|delirious|disoriented|not recogni[sz]|pehchaan nahi|behosh|बेहोश|hosh nahi|"
    r"seizure|fits|jhatke|झटके|convuls|mirgi|daura|"
    r"suicid|kill myself|end my life|harm myself|marne ka|आत्महत्या|violent|maar peet|tod phod|"
    r"major trauma|road accident|\brta\b|head injury|sar mein chot|open fracture|limb crush|bone sticking|deep cut|"
    r"heavy bleed|severe bleed|bleeding not stopping|khoon band nahi|बहुत खून|खून की उल्टी|vomiting blood|khoon ki ulti|"
    r"coughing blood|khoon ki khansi|black stool|kaali tatti|burn|burnt|jal gay|electrocution|"
    r"poison|pesticide|overdose|zeher|snake|saanp|scorpion|bichhu|anaphylax|throat closing|tongue swollen|lips swollen|"
    r"vaginal bleeding|bleeding in pregnancy|neeche se khoon|प्रसव के बाद|baal halat nahi|kuzhandhai asaiyala|baby not moving|"
    r"blurred vision|worst headache|thunderclap)",
    re.I,
)
_ACTIVE_BREATH_CRISIS_RE = re.compile(
    r"(cannot breathe|can't breathe|unable to breathe|struggling to breathe|gasping|turning blue|cyanosis|"
    r"choking now|active choking|saans nahi le|saans bilkul|साँस नहीं ले|shash nite.*koshto|moochu.*mudiyala)",
    re.I,
)
_PAST_EPISODE_RE = re.compile(
    r"\b(previously|earlier|before|yesterday|last night|last week|few days ago|days ago|"
    r"once had|used to|recovered|subsided|resolved|past history|had earlier)\b",
    re.I,
)
_PALPITATION_RE = re.compile(
    r"\b(palpitation\w*|heart racing|racing heart|skipped beat\w*|fluttering|pounding heart)\b",
    re.I,
)
_NON_FATAL_URGENT_RE = re.compile(
    r"\b(palpitation\w*|heart racing|fluttering|nausea|nauseous|vomiting|ulti|gastritis|acidity|"
    r"fever|bukhar|bukhaar|chills|rigors|shivering|dizziness|dizzy|vertigo|chakkar|"
    r"choke|cough|khansi|headache|sar dard|body ache|weakness)\b",
    re.I,
)

HISTORY_LABELS: Tuple[Tuple[str, str], ...] = (
    ("cond_diabetes", "Diabetes Mellitus"),
    ("cond_htn", "Hypertension"),
    ("cond_heart", "Cardiac / IHD"),
    ("cond_asthma_copd", "Asthma / COPD"),
    ("cond_ckd", "Chronic Kidney Disease"),
    ("cond_cancer_chemo", "Oncology / Chemo"),
    ("cond_epilepsy", "Epilepsy / Seizure Disorder"),
    ("cond_tb", "Tuberculosis History"),
    ("cond_thyroid", "Thyroid Disorder"),
    ("cond_arthritis", "Arthritis / Joint Disorder"),
)

MED_LABELS: Tuple[Tuple[str, str], ...] = (
    ("med_beta_blocker", "Beta-blocker"),
    ("med_anti_htn", "Antihypertensive"),
    ("med_insulin", "Insulin"),
    ("med_oral_dm", "Oral hypoglycaemic"),
    ("med_antiplatelet", "Antiplatelet / Statin"),
    ("med_inhaler", "Bronchodilator / Inhaler"),
    ("med_chemo", "Chemotherapy"),
    ("med_anti_epileptic", "Anti-epileptic"),
    ("med_thyroid", "Thyroid hormone"),
)


def parse_history_summary(
    rec: Mapping[str, Any],
    struct_row: Mapping[str, float],
) -> Dict[str, Any]:
    """Extract clean human-readable conditions, medications, and active history risks."""
    cond_raw = str(rec.get("known_conditions") or "").strip()
    med_raw = str(rec.get("current_medications") or "").strip()

    conditions: List[str] = [lbl for key, lbl in HISTORY_LABELS if struct_row.get(key, 0.0) > 0.5]
    medications: List[str] = [lbl for key, lbl in MED_LABELS if struct_row.get(key, 0.0) > 0.5]

    if not conditions and cond_raw and cond_raw.lower() not in {"nil", "none", "na", "n/a", "-", "nothing"}:
        # Check free-text anxiety/asthma/migraine/lipid/liver/etc. not in fixed patterns
        if re.search(r"liver|cirrhosis|hepatit|jaundice|cld", cond_raw, re.I):
            conditions.append("Liver Disease / CLD")
        elif re.search(r"anxi|depress|panic|psych", cond_raw, re.I):
            conditions.append("Anxiety / Psychiatric Hx")
        elif re.search(r"cholesterol|lipid|dyslipid|fatty liver|obesity", cond_raw, re.I):
            conditions.append("Dyslipidemia / Metabolic Risk")
        elif re.search(r"migraine|headache", cond_raw, re.I):
            conditions.append("Migraine / Headache Hx")
        else:
            conditions.append(cond_raw[:60])
    else:
        if re.search(r"liver|cirrhosis|hepatit|jaundice|cld", cond_raw, re.I) and "Liver Disease / CLD" not in conditions:
            conditions.append("Liver Disease / CLD")
        if re.search(r"cholesterol|lipid|dyslipid|fatty liver", cond_raw, re.I) and "Dyslipidemia / Metabolic Risk" not in conditions:
            conditions.append("Dyslipidemia / Metabolic Risk")

    if not medications and med_raw and med_raw.lower() not in {"nil", "none", "na", "n/a", "-", "nothing"}:
        medications.append(med_raw[:60])
    elif re.search(r"lactulose|rifaximin|ursodeoxycholic|udca", med_raw, re.I) and "Hepatic therapy" not in medications:
        medications.append("Hepatic therapy (Lactulose/UDCA)")

    return {
        "conditions": conditions,
        "medications": medications,
        "has_history": bool(conditions or medications),
        "raw_conditions": cond_raw,
        "raw_medications": med_raw,
    }


def _vitals_normality(cv: Mapping[str, Any], age: float) -> Tuple[bool, bool, List[str]]:
    """Return (all_measured_normal, has_borderline_abnormal, abnormal_notes)."""
    sbp = cv.get("sbp")
    dbp = cv.get("dbp")
    hr = cv.get("hr")
    temp_c = cv.get("temp_c")
    spo2 = cv.get("spo2")
    notes: List[str] = []
    borderline = False

    if sbp is not None and dbp is not None:
        if sbp >= 160 or dbp >= 100:
            borderline = True
            notes.append(f"Markedly elevated BP ({int(sbp)}/{int(dbp)} mmHg)")
        elif sbp >= 140 or dbp >= 90:
            borderline = True
            notes.append(f"Elevated BP ({int(sbp)}/{int(dbp)} mmHg)")
        elif age >= 10.0 and sbp < 95:
            borderline = True
            notes.append(f"Low-normal BP ({int(sbp)}/{int(dbp)} mmHg)")

    if hr is not None and age >= 12.0:
        if hr >= 105:
            borderline = True
            notes.append(f"Mild tachycardia (HR {int(hr)}/min)")
        elif hr <= 52:
            borderline = True
            notes.append(f"Bradycardia (HR {int(hr)}/min)")

    if temp_c is not None:
        if temp_c >= 38.0:
            borderline = True
            notes.append(f"Measured pyrexia ({temp_c}°C)")
        elif temp_c >= 37.5:
            borderline = True
            notes.append(f"Low-grade temp ({temp_c}°C)")

    if spo2 is not None and spo2 < 95.0:
        borderline = True
        notes.append(f"Borderline SpO2 ({int(spo2)}%)")

    n_usable = int(cv.get("n_usable_vitals") or 0)
    all_normal = (n_usable >= 2) and (not borderline)
    return all_normal, borderline, notes


def evaluate_medicine_validations(
    meds_raw: str,
    conds_raw: str,
    uploaded_doc: Optional[Mapping[str, Any]],
    cc_raw: str,
    cv: Mapping[str, Any],
    age: float,
) -> Tuple[List[Dict[str, Any]], float, List[str]]:
    """Validate prescription medicines against patient vitals/symptoms and compute probability boost."""
    u_meds = [str(m) for m in (uploaded_doc.get("medications") or [])] if uploaded_doc else []
    u_conds = [str(c) for c in (uploaded_doc.get("conditions") or [])] if uploaded_doc else []
    med_blob = f"{meds_raw} {' '.join(u_meds)}".lower()
    cond_blob = f"{conds_raw} {' '.join(u_conds)}".lower()
    cc_low = (cc_raw or "").lower()
    temp_c = cv.get("temp_c")
    hr = cv.get("hr")
    sbp = cv.get("sbp")

    validations: List[Dict[str, Any]] = []
    prob_boost = 0.0
    notes: List[str] = []

    has_dolo = bool(re.search(r"\bdolo\b", med_blob))
    has_pcm = bool(re.search(r"\b(paracetamol|pcm|acetaminophen|crocin|calpol)\b", med_blob))
    if has_dolo and has_pcm:
        validations.append({
            "code": "DUPLICATE_PARACETAMOL_STACK",
            "severity": "warning",
            "title": "Duplicate Paracetamol / Dolo 650 Stacking",
            "tablet_type": "Antipyretic & Analgesic (Paracetamol)",
            "clinical_effect": "Both Dolo 650 & Paracetamol appear on Rx — verify cumulative daily mg to prevent hepatotoxicity before giving another antipyretic.",
            "acuity_bump": 6,
        })
        prob_boost += 0.08
        notes.append("Medicine validation: Duplicate Paracetamol/Dolo 650 flagged for hepatotoxicity dose check.")

    if (has_dolo or has_pcm) and (temp_c is None or temp_c < 38.0) and re.search(r"fever|bukhar|tap|chill|hot|jwara|kaichal", cc_low):
        validations.append({
            "code": "ANTIPYRETIC_FEVER_MASK",
            "severity": "warning",
            "title": "Antipyretic Masking True Fever",
            "tablet_type": "Antipyretic (Dolo 650 / Paracetamol)",
            "clinical_effect": f"Patient took antipyretic — measured Temp ({temp_c if temp_c is not None else 'pending'}°C) can hide active fever/infection.",
            "acuity_bump": 10,
        })
        prob_boost += 0.16
        notes.append("Medicine validation: Antipyretic (Dolo/Paracetamol) explains low measured temp vs subjective fever.")

    if re.search(r"atenolol|metoprolol|propranolol|betaloc|bisoprolol", med_blob):
        is_masked = (hr is None or hr <= 95) and (re.search(r"chest|pain|breath|saans|dizzy|chakkar|sweat|gas|ghabrahat", cc_low) or (sbp is not None and sbp < 105))
        validations.append({
            "code": "BETA_BLOCKER_HR_MASK",
            "severity": "critical" if is_masked else "info",
            "title": "Beta-Blocker Heart Rate Masking" if is_masked else "Beta-Blocker Active Therapy",
            "tablet_type": "Beta-Blocker Cardiac / BP Tablet",
            "clinical_effect": "Blunts compensatory tachycardia — calm HR cannot rule out shock, sepsis, or acute coronary ischemia.",
            "acuity_bump": 14 if is_masked else 2,
        })
        if is_masked:
            prob_boost += 0.22
            notes.append("Medicine validation: Beta-blocker blunting HR response during acute distress.")

    if re.search(r"diphenhydramine|benadryl", med_blob):
        drowsy_risk = age >= 60 or re.search(r"drowsy|sleep|dizzy|confus|weak|chakkar", cc_low)
        validations.append({
            "code": "SEDATING_ANTIHISTAMINE",
            "severity": "warning" if drowsy_risk else "info",
            "title": "1st-Gen Sedating Antihistamine (Diphenhydramine)",
            "tablet_type": "1st-Gen Sedating Antihistamine",
            "clinical_effect": "Crosses blood-brain barrier and causes drowsiness/anticholinergic dry mouth — check if lethargy is drug-induced vs neurological.",
            "acuity_bump": 6 if drowsy_risk else 2,
        })
        if drowsy_risk:
            prob_boost += 0.08

    if re.search(r"cetirizine|cetrizine|cetzine|levocetirizine|fexofenadine|allegra", med_blob):
        validations.append({
            "code": "NON_SEDATING_ANTIHISTAMINE",
            "severity": "info",
            "title": "2nd-Gen Non-Sedating Antihistamine (Cetirizine)",
            "tablet_type": "2nd-Gen Antihistamine (Allergy Tablet)",
            "clinical_effect": "Allergy/rhinitis maintenance with minimal sedation — if drowsy/confused, do NOT blame Cetirizine; check primary illness.",
            "acuity_bump": 2,
        })

    if re.search(r"ibuprofen|diclofenac|aceclofenac|zerodol|voveran|combiflam|naproxen", med_blob):
        gi_risk = age >= 60 or ("ckd" in cond_blob) or re.search(r"stomach|abdom|pet|vomit|nausea|ulcer|black stool|bleed|gas", cc_low)
        validations.append({
            "code": "NSAID_GI_RENAL_CAUTION",
            "severity": "warning" if gi_risk else "info",
            "title": "NSAID GI / Renal Risk Validation",
            "tablet_type": "NSAID Pain / Anti-Inflammatory Tablet",
            "clinical_effect": "NSAIDs mask pain/fever and risk gastric ulceration, GI bleed, or acute kidney injury when paired with GI pain or CKD.",
            "acuity_bump": 9 if gi_risk else 2,
        })
        if gi_risk:
            prob_boost += 0.14
            notes.append("Medicine validation: NSAID + GI/renal vulnerability flagged.")

    if re.search(r"aspirin|ecosprin|clopidogrel|clopitab|warfarin", med_blob):
        bleed_cue = re.search(r"bleed|khoon|blood|fall|headache|trauma|injury|vomit|black", cc_low)
        validations.append({
            "code": "ANTIPLATELET_BLEED_RISK",
            "severity": "critical" if bleed_cue else "info",
            "title": "Antiplatelet / Anticoagulant Bleed Watch",
            "tablet_type": "Antiplatelet Blood-Thinner Tablet",
            "clinical_effect": "Significantly increases occult/acute haemorrhage risk during trauma, GI vomiting, or severe headache.",
            "acuity_bump": 12 if bleed_cue else 3,
        })
        if bleed_cue:
            prob_boost += 0.18

    if re.search(r"insulin|glimepiride|gliclazide|metformin", med_blob):
        met_cue = re.search(r"sweat|dizzy|chakkar|drowsy|vomit|gas|weak|ghabrahat|fasting", cc_low)
        validations.append({
            "code": "DM_THERAPY_HYPO_WATCH",
            "severity": "critical" if met_cue else "info",
            "title": "Active Antidiabetic Therapy Check",
            "tablet_type": "Diabetes Control Medication (Insulin / Oral DM)",
            "clinical_effect": "Mandates immediate capillary blood glucose (GRBS) + atypical cardiac check on sweating, dizziness, or epigastric 'gas'.",
            "acuity_bump": 10 if met_cue else 3,
        })
        if met_cue:
            prob_boost += 0.15

    if re.search(r"azithromycin|amoxicillin|augmentin|ciprofloxacin|ofloxacin|cefixime|metronidazole", med_blob):
        if re.search(r"fever|cough|chill|breath|worsen|not better|days", cc_low):
            validations.append({
                "code": "ANTIBIOTIC_NONRESPONSE_CHECK",
                "severity": "warning",
                "title": "Ongoing Antibiotic Course — Re-Evaluate",
                "tablet_type": "Oral Antibiotic Tablet",
                "clinical_effect": "Symptoms persisting despite active antibiotic course — check viral/dengue, abscess, or resistant infection.",
                "acuity_bump": 7,
            })
            prob_boost += 0.10

    return validations, min(0.35, prob_boost), notes


_CONDITION_RULES: Tuple[Tuple[str, str, str, str, str, int, float], ...] = (
    # (code, cond_label, cond_regex, trigger_symptom_regex, active_msg, acuity_bump, prob_boost)
    (
        "COND_DIABETES_RISK",
        "Diabetes Mellitus",
        r"\b(diabetes|diabetic|dm|t2dm|t1dm|sugar|iddm|niddm|hyperglyc)\b",
        r"(sweat|paseena|dizzy|chakkar|gas|ghabrahat|chest|vomit|ulti|fever|bukhar|drowsy|confus|weak|fasting)",
        "Cross-screens epigastric 'gas'/sweating/dizziness for silent cardiac ischemia, hypoglycemia (GRBS <70), and DKA.",
        10,
        0.18,
    ),
    (
        "COND_HTN_RISK",
        "Hypertension",
        r"\b(hypertension|htn|high bp|blood pressure)\b",
        r"(headache|sar dard|chest|breath|dizzy|vision|blur|bleed|nose|epistaxis)",
        "Pairs chronic BP baseline against headache/vision/chest cues for hypertensive urgency vs benign anxiety.",
        8,
        0.14,
    ),
    (
        "COND_CARDIAC_RISK",
        "Heart / CAD",
        r"\b(heart|cardiac|cad|ihd|angina|mi|stent|bypass|cabg|chf|heart failure|arrhythmia)\b",
        r"(pain|chest|seene|breath|saans|palpit|dizzy|chakkar|sweat|swelling|edema|gas|ghabrahat|weak)",
        "Elevates coronary/heart-failure surveillance — minor dyspnea, swelling, or 'gas' triggers urgent cardiac review.",
        12,
        0.22,
    ),
    (
        "COND_ASTHMA_COPD_RISK",
        "Asthma / COPD",
        r"\b(asthma|copd|wheez|bronchitis|emphysema|inhaler)\b",
        r"(cough|khansi|breath|saans|wheez|tight|fever|bukhar|sputum|phlegm)",
        "Routes airway complaints to Pulmonology/Emergency priority even before SpO2 drops below 92%.",
        10,
        0.20,
    ),
    (
        "COND_CKD_RISK",
        "Kidney / CKD",
        r"\b(ckd|kidney|renal|dialysis|nephro|creatinine)\b",
        r"(swell|edema|breath|saans|vomit|ulti|nausea|urine|peshab|fever|bukhar|weak|drowsy)",
        "Flags fluid-overload, uremia, and NSAID nephrotoxicity risk when presenting with edema, vomiting, or fever.",
        11,
        0.22,
    ),
    (
        "COND_LIVER_RISK",
        "Liver Disease / CLD",
        r"\b(liver|cirrhosis|hepatit|jaundice|fatty liver|cld|ascites)\b",
        r"(jaundice|yellow|peeliya|dark urine|bleed|khoon|vomit|swell|ascites|confus|drowsy|abdom|pet)",
        "Activates SpO2-blind hepatic screening (bilirubin/LFT, GI bleed, and encephalopathy monitoring).",
        11,
        0.22,
    ),
    (
        "COND_ONCOLOGY_RISK",
        "Oncology / Chemo",
        r"\b(cancer|carcinoma|tumor|malignan|chemo|immunosuppress|leukemia|lymphoma)\b",
        r"(fever|bukhar|chill|rigor|cough|sore|weak|bleed|vomit|infect)",
        "Treats any fever during chemotherapy/immunosuppression as potential neutropenic sepsis (high alert).",
        14,
        0.26,
    ),
    (
        "COND_STROKE_NEURO_RISK",
        "Stroke / TIA Hx",
        r"\b(stroke|tia|paralysis|hemiplegia|cva|brain clot|cerebral)\b",
        r"(headache|dizzy|chakkar|weak|numb|slur|speech|vision|blur|fall|confus|unsteady)",
        "Elevates neurological vigilance for recurrent stroke/TIA on dizziness, weakness, visual blur, or BP spikes.",
        14,
        0.24,
    ),
    (
        "COND_EPILEPSY_RISK",
        "Epilepsy / Seizure Hx",
        r"\b(epilepsy|seizure|fit|fits|convulsion|mirgi)\b",
        r"(fit|jerk|seizure|convuls|confus|drowsy|headache|fever|bukhar|miss|dizzy|tongue)",
        "Monitors post-ictal / breakthrough seizure risk on fever, sleep deprivation, or missed anti-epileptics.",
        10,
        0.18,
    ),
    (
        "COND_TB_RISK",
        "Tuberculosis (TB) Hx",
        r"\b(tb|tuberculosis|koch)\b",
        r"(cough|khansi|blood|khoon|hemoptysis|fever|bukhar|night|weight|breath|saans|chest)",
        "Screens chronic cough, hemoptysis, or night sweats for TB reactivation & droplet triage isolation.",
        10,
        0.18,
    ),
    (
        "COND_THYROID_RISK",
        "Thyroid Disorder",
        r"\b(thyroid|hypothyroid|hyperthyroid|graves|hashimoto|goitre)\b",
        r"(palpit|heart racing|sweat|tremor|shak|letharg|cold|drowsy|swell|fever|anxi)",
        "Cross-checks palpitations, tremors, or severe lethargy for thyroid storm vs myxedema decompensation.",
        8,
        0.12,
    ),
    (
        "COND_ULCER_GI_RISK",
        "Gastric / Ulcer Hx",
        r"\b(ulcer|peptic|gerd|gastritis|acid|melena|gi bleed|varices)\b",
        r"(stomach|pet|epigastric|burn|vomit|ulti|black stool|blood|khoon|pain|dizzy)",
        "Differentiates benign acidity from upper-GI bleed or perforation (especially if taking NSAIDs/aspirin).",
        9,
        0.14,
    ),
    (
        "COND_ANEMIA_RISK",
        "Anemia / Blood Disorder",
        r"\b(anemia|anaemia|hb low|hemoglobin|thalassemia|sickle)\b",
        r"(dizzy|chakkar|faint|breath|saans|chest|palpit|fatigue|weak|bleed|pale|pain)",
        "Factors reduced oxygen-carrying reserve into breathlessness, dizziness, or sickle-crisis pain scoring.",
        9,
        0.15,
    ),
)


def evaluate_previous_condition_intelligence(
    conds_raw: str,
    meds_raw: str,
    uploaded_doc: Optional[Mapping[str, Any]],
    cc_raw: str,
    cv: Mapping[str, Any],
    age: float,
) -> Dict[str, Any]:
    """Analyze every entered previous health condition against live symptoms & vitals."""
    u_conds = [str(c) for c in (uploaded_doc.get("conditions") or [])] if uploaded_doc else []
    u_meds = [str(m) for m in (uploaded_doc.get("medications") or [])] if uploaded_doc else []
    cond_blob = f"{conds_raw or ''} {' '.join(u_conds)}".strip()
    med_blob = f"{meds_raw or ''} {' '.join(u_meds)}".lower()
    cc_low = (cc_raw or "").lower()
    sbp = cv.get("sbp")
    dbp = cv.get("dbp")
    spo2 = cv.get("spo2")
    temp_c = cv.get("temp_c")

    cond_clean = cond_blob.lower()
    if not cond_clean or cond_clean in {"nil", "none", "na", "n/a", "-", "nothing"}:
        return {
            "has_conditions": False,
            "active_rules": [],
            "triggered_count": 0,
            "prob_boost": 0.0,
            "acuity_bump": 0,
            "context_notes": [],
            "summary": "No chronic previous conditions entered — using acute vitals + symptom model.",
        }

    rules: List[Dict[str, Any]] = []
    prob_boost = 0.0
    acuity_bump = 0
    notes: List[str] = []

    for code, label, c_rx, s_rx, baseline_desc, bump_pts, p_boost in _CONDITION_RULES:
        if not re.search(c_rx, cond_clean, re.I):
            continue
        sym_hit = bool(re.search(s_rx, cc_low, re.I))
        vital_hit = False
        vital_detail = ""
        if code == "COND_HTN_RISK" and ((sbp is not None and sbp >= 140) or (dbp is not None and dbp >= 90)):
            vital_hit = True
            vital_detail = f"measured BP {int(sbp or 0)}/{int(dbp or 0)} mmHg"
        elif code == "COND_ASTHMA_COPD_RISK" and spo2 is not None and spo2 <= 95:
            vital_hit = True
            vital_detail = f"SpO2 {int(spo2)}%"
        elif code == "COND_ONCOLOGY_RISK" and temp_c is not None and temp_c >= 37.6:
            vital_hit = True
            vital_detail = f"Temp {temp_c}°C"
        elif code == "COND_STROKE_NEURO_RISK" and sbp is not None and sbp >= 155:
            vital_hit = True
            vital_detail = f"SBP {int(sbp)} mmHg"

        triggered = sym_hit or vital_hit
        if triggered:
            prob_boost += p_boost
            acuity_bump += bump_pts
            why = f"Matched {label} with active {'symptom & vital' if (sym_hit and vital_hit) else ('vital (' + vital_detail + ')' if vital_hit else 'symptom')} cues: {baseline_desc}"
            sev = "critical" if code in ("COND_ONCOLOGY_RISK", "COND_STROKE_NEURO_RISK", "COND_CARDIAC_RISK") else "warning"
            notes.append(f"{label} cross-check triggered (+{bump_pts} acuity): {baseline_desc}")
        else:
            acuity_bump += 2
            why = f"Baseline screen active ({label}): {baseline_desc}"
            sev = "info"

        rules.append({
            "code": code,
            "condition": label,
            "severity": sev,
            "interaction_triggered": triggered,
            "acuity_bump": bump_pts if triggered else 2,
            "summary": why,
        })

    # Poly-comorbidity multiplier (3+ chronic illnesses / elderly vulnerability)
    if len(rules) >= 3 or (len(rules) >= 2 and age >= 65):
        prob_boost += 0.08
        acuity_bump += 5
        rules.append({
            "code": "COND_MULTIMORBIDITY",
            "condition": f"Multimorbidity ({len(rules)} Chronic Conditions)",
            "severity": "warning",
            "interaction_triggered": True,
            "acuity_bump": 5,
            "summary": "Multiple overlapping chronic conditions increase physiological decompensation risk even with moderate complaints.",
        })
        notes.append("Multimorbidity risk modifier applied across chronic conditions.")

    if not rules:
        # Unrecognized custom free-text condition: still acknowledge and apply baseline clinical caution
        acuity_bump = 3
        rules.append({
            "code": "COND_CUSTOM_HISTORY",
            "condition": cond_blob[:50],
            "severity": "info",
            "interaction_triggered": bool(cc_low and re.search(r"severe|pain|fever|breath|bleed|vomit|dizzy", cc_low)),
            "acuity_bump": 3,
            "summary": f"Recorded condition '{cond_blob[:60]}' forwarded to Doctor Brief & monitored against current symptoms.",
        })

    trig_cnt = sum(1 for r in rules if r["interaction_triggered"])
    if trig_cnt:
        summary = f"{len(rules)} condition screen(s) active — {trig_cnt} direct symptom/vital cross-check(s) triggered (+{min(22, acuity_bump)} acuity)."
    else:
        summary = f"{len(rules)} previous condition(s) actively monitored against current vitals & complaint."

    return {
        "has_conditions": True,
        "active_rules": rules,
        "triggered_count": trig_cnt,
        "prob_boost": min(0.32, prob_boost),
        "acuity_bump": min(22, acuity_bump),
        "context_notes": notes,
        "summary": summary,
    }


def _parse_vitals_str(vstr: str) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {"sbp": None, "dbp": None, "hr": None, "temp_c": None, "spo2": None}
    s = vstr or ""
    m_bp = re.search(r"BP\s+(\d{2,3})/(\d{2,3})", s)
    if m_bp:
        out["sbp"] = float(m_bp.group(1))
        out["dbp"] = float(m_bp.group(2))
    m_hr = re.search(r"HR\s+(\d{2,3})", s)
    if m_hr:
        out["hr"] = float(m_hr.group(1))
    m_t = re.search(r"T\s+(\d{2}(?:\.\d+)?)", s)
    if m_t:
        out["temp_c"] = float(m_t.group(1))
    m_o2 = re.search(r"SpO2\s+(\d{2,3})%", s)
    if m_o2:
        out["spo2"] = float(m_o2.group(1))
    return out


def compute_prior_history_delta(
    prior_visits: Sequence[Mapping[str, Any]],
    cv: Mapping[str, Any],
    cc_raw: str,
) -> Dict[str, Any]:
    """Compare current vitals/symptoms with previous visit records to drive dynamic clinical change."""
    if not prior_visits:
        return {
            "has_prior": False,
            "visit_number": 1,
            "trend_status": "FIRST_VISIT",
            "deltas": [],
            "prob_boost": 0.0,
            "acuity_boost": 0,
            "summary": "First recorded encounter — baseline established.",
        }
    last = prior_visits[0]
    prev_v = _parse_vitals_str(str(last.get("vitals_summary") or ""))
    deltas: List[Dict[str, str]] = []
    prob_boost = 0.0
    acuity_boost = 0
    worsened_reasons: List[str] = []

    cur_spo2 = cv.get("spo2")
    if cur_spo2 is not None and prev_v["spo2"] is not None:
        diff_o2 = float(cur_spo2) - float(prev_v["spo2"])
        if abs(diff_o2) >= 1:
            direction = "worsened" if diff_o2 <= -3 else ("improved" if diff_o2 >= 2 else "stable")
            deltas.append({
                "metric": "SpO2",
                "previous": f"{int(prev_v['spo2'])}%",
                "current": f"{int(cur_spo2)}%",
                "delta_text": f"{diff_o2:+.0f}%",
                "direction": direction,
            })
            if diff_o2 <= -3:
                prob_boost += 0.22
                acuity_boost += 12
                worsened_reasons.append(f"SpO2 dropped {abs(diff_o2):.0f}% since last visit ({int(prev_v['spo2'])}%->{int(cur_spo2)}%)")

    cur_sbp = cv.get("sbp")
    if cur_sbp is not None and prev_v["sbp"] is not None:
        diff_bp = float(cur_sbp) - float(prev_v["sbp"])
        if abs(diff_bp) >= 10:
            bad = (diff_bp >= 25 and cur_sbp >= 145) or (diff_bp <= -20 and cur_sbp <= 100)
            direction = "worsened" if bad else "stable"
            deltas.append({
                "metric": "Systolic BP",
                "previous": f"{int(prev_v['sbp'])} mmHg",
                "current": f"{int(cur_sbp)} mmHg",
                "delta_text": f"{diff_bp:+.0f}",
                "direction": direction,
            })
            if bad:
                prob_boost += 0.16
                acuity_boost += 10
                worsened_reasons.append(f"BP shifted {diff_bp:+.0f} mmHg vs prior visit")

    cur_hr = cv.get("hr")
    if cur_hr is not None and prev_v["hr"] is not None:
        diff_hr = float(cur_hr) - float(prev_v["hr"])
        if abs(diff_hr) >= 12:
            bad = diff_hr >= 22 and cur_hr >= 105
            deltas.append({
                "metric": "Pulse",
                "previous": f"{int(prev_v['hr'])}/m",
                "current": f"{int(cur_hr)}/m",
                "delta_text": f"{diff_hr:+.0f}",
                "direction": "worsened" if bad else "stable",
            })
            if bad:
                prob_boost += 0.12
                acuity_boost += 8
                worsened_reasons.append(f"HR increased +{diff_hr:.0f}/min")

    cur_t = cv.get("temp_c")
    if cur_t is not None and prev_v["temp_c"] is not None:
        diff_t = round(float(cur_t) - float(prev_v["temp_c"]), 1)
        if abs(diff_t) >= 0.5:
            bad = diff_t >= 1.0 and cur_t >= 38.0
            deltas.append({
                "metric": "Temp",
                "previous": f"{prev_v['temp_c']}°C",
                "current": f"{cur_t}°C",
                "delta_text": f"{diff_t:+.1f}°C",
                "direction": "worsened" if bad else ("improved" if diff_t <= -0.8 and cur_t < 37.6 else "stable"),
            })
            if bad:
                prob_boost += 0.10
                acuity_boost += 6

    prior_em = any(str(pv.get("triage_level", "")) in ("1", "2") for pv in prior_visits[:3])
    if prior_em:
        prob_boost += 0.10
        acuity_boost += 6
        worsened_reasons.append("Prior Emergency (L1/L2) history on file")

    if len(prior_visits) >= 2 and re.search(r"again|still|worsen|not better|severe|persistent|fever|pain", (cc_raw or "").lower()):
        prob_boost += 0.12
        acuity_boost += 8
        worsened_reasons.append(f"Repeat return visit (#{len(prior_visits) + 1}) with persistent/worsening symptoms")

    trend_status = "WORSENING" if worsened_reasons else ("IMPROVING" if any(d["direction"] == "improved" for d in deltas) else "RETURNING_TRACKED")
    summary = (
        "; ".join(worsened_reasons)
        if worsened_reasons
        else f"Visit #{len(prior_visits) + 1} compared against last recorded visit ({last.get('triage_level', '?')} | {last.get('vitals_summary', 'vitals N/A')})."
    )
    return {
        "has_prior": True,
        "visit_number": len(prior_visits) + 1,
        "last_visit": {
            "visit_id": str(last.get("visit_id") or ""),
            "triage_level": str(last.get("triage_level") or ""),
            "acuity_score": last.get("acuity_score"),
            "chief_complaint": str(last.get("chief_complaint") or ""),
            "vitals_summary": str(last.get("vitals_summary") or ""),
        },
        "trend_status": trend_status,
        "deltas": deltas,
        "prob_boost": min(0.32, prob_boost),
        "acuity_boost": min(22, acuity_boost),
        "summary": summary,
    }


def analyze_clinical_context(
    rec: Mapping[str, Any],
    struct_row: Mapping[str, float],
    esc_dict: Dict[str, Any],
    triage_probs: np.ndarray,
    unassess_prob: float,
    rf_probs: np.ndarray,
    rf_codes: Sequence[str],
    rf_thresholds: np.ndarray,
) -> Dict[str, Any]:
    """Calibrate live probabilities, evaluate severity/history/discordance, and score 0-100 risk."""
    cc_raw = str(rec.get("chief_complaint") or "").strip()
    cc_low = cc_raw.lower()
    cv = esc_dict.get("cleaned_vitals") or {}
    age = float(cv.get("age_years_exact") or 0.0)
    forced_level = esc_dict.get("forced_level")
    amber_level = esc_dict.get("amber_floor_level")

    history = parse_history_summary(rec, struct_row)
    all_normal, has_borderline, vital_notes = _vitals_normality(cv, age)

    # Dynamic text signal matching
    has_anxiety_text = bool(_ANXIETY_NONCRISIS_RE.search(cc_raw))
    has_mild_chronic = bool(_MILD_CHRONIC_RE.search(cc_raw))
    has_severe_mod = bool(_SEVERE_MODIFIER_RE.search(cc_raw))
    has_moderate_mod = bool(_MODERATE_MODIFIER_RE.search(cc_raw))
    claims_high_fever = bool(_HIGH_FEVER_CLAIM_RE.search(cc_raw))
    claims_any_fever = bool(_ANY_FEVER_CLAIM_RE.search(cc_raw))
    has_past_episode = bool(_PAST_EPISODE_RE.search(cc_raw))
    has_palpitation = bool(_PALPITATION_RE.search(cc_raw))
    has_non_fatal_sym = bool(_NON_FATAL_URGENT_RE.search(cc_raw))
    has_crisis_text = bool(_TRUE_CRISIS_TEXT_RE.search(cc_raw)) or (
        bool(_ACTIVE_BREATH_CRISIS_RE.search(cc_raw)) and (not has_past_episode)
    )
    is_cert_request = bool(_ADMIN_CERT_RE.search(cc_raw)) and (not has_crisis_text) and (not has_severe_mod)
    is_refill_request = bool(_ADMIN_REFILL_RE.search(cc_raw)) and (not has_crisis_text) and (not has_severe_mod)
    has_liver_signal = bool(
        _LIVER_TEXT_RE.search(cc_raw)
        or _LIVER_TEXT_RE.search(str(rec.get("known_conditions") or ""))
        or _LIVER_TEXT_RE.search(str(rec.get("current_medications") or ""))
    )
    has_liver_decomp = has_liver_signal and bool(_LIVER_DECOMP_RE.search(cc_raw))

    # Critical interaction flags from features.py
    ix_cardiac_mask = struct_row.get("ix_elderly_or_dm_gas_ghabrahat", 0.0) > 0.5
    ix_beta_mask = struct_row.get("ix_beta_blocker_masked_hr", 0.0) > 0.5
    ix_dm_emerg = struct_row.get("ix_dm_meds_sweat_drowsy", 0.0) > 0.5
    ix_chemo_fev = struct_row.get("ix_chemo_any_fever", 0.0) > 0.5
    ix_preg_alert = struct_row.get("ix_preg_eclampsia_or_bleed", 0.0) > 0.5
    ix_dengue = struct_row.get("ix_fever_2_7d_dengue_warn", 0.0) > 0.5
    ix_fetal = struct_row.get("ix_reduced_fetal_movement", 0.0) > 0.5
    ix_preg_bld = struct_row.get("ix_preg_bleeding_cue", 0.0) > 0.5
    has_critical_ix = any(
        (ix_cardiac_mask, ix_beta_mask, ix_dm_emerg, ix_chemo_fev, ix_preg_alert, ix_dengue, ix_fetal, ix_preg_bld)
    )

    temp_c = cv.get("temp_c")
    sbp = cv.get("sbp")
    dbp = cv.get("dbp")

    # Discordance: subjective high fever despite measured normal temp (<38.0°C)
    fever_discordance = bool(claims_high_fever and (temp_c is not None) and (temp_c < 38.0))
    # Subjective mild fever with normal temp
    mild_fever_discordance = bool(
        (not claims_high_fever) and claims_any_fever and (temp_c is not None) and (temp_c < 37.6)
    )

    # Check if this is an unassessable case (Section 7): don't touch unassessable ABSTAIN
    is_unassessable_candidate = (unassess_prob >= 0.35) and (
        struct_row.get("unassess_rule_strict", 0.0) > 0.5 or struct_row.get("unassess_rule_broad", 0.0) > 0.5
    )

    # 1. Calibrate red flags & triage probabilities for live dynamic safety + precision
    adj_probs = np.array(triage_probs[0], dtype=np.float64)
    adj_rf_probs = np.array(rf_probs[0], dtype=np.float64)
    context_notes: List[str] = []
    dept_override: Optional[str] = None
    severity_band = "Baseline"

    # Suppress false hypertension mentions when neither BP nor history indicates HTN
    bp_elevated = (sbp is not None and sbp >= 140) or (dbp is not None and dbp >= 90)
    has_htn_hx = bool(struct_row.get("cond_htn", 0.0) > 0.5 or struct_row.get("med_anti_htn", 0.0) > 0.5)
    htn_verified = bp_elevated or has_htn_hx

    # Detect non-crisis anxiety/stress/tension presentation
    non_crisis_anxiety = (
        has_anxiety_text
        and (forced_level is None)
        and (not has_crisis_text)
        and (not has_critical_ix)
        and (not has_severe_mod)
        and (struct_row.get("kw_suicidal", 0.0) < 0.5)
        and (struct_row.get("kw_psychosis", 0.0) < 0.5)
    )

    prior_visits = list(rec.get("prior_visits") or [])
    uploaded_doc = rec.get("uploaded_doc") if isinstance(rec.get("uploaded_doc"), Mapping) else None
    med_validations, med_prob_boost, med_val_notes = evaluate_medicine_validations(
        meds_raw=str(rec.get("current_medications") or ""),
        conds_raw=str(rec.get("known_conditions") or ""),
        uploaded_doc=uploaded_doc,
        cc_raw=cc_raw,
        cv=cv,
        age=age,
    )
    history_impact = compute_prior_history_delta(prior_visits, cv, cc_raw)
    cond_intel = evaluate_previous_condition_intelligence(
        conds_raw=str(rec.get("known_conditions") or ""),
        meds_raw=str(rec.get("current_medications") or ""),
        uploaded_doc=uploaded_doc,
        cc_raw=cc_raw,
        cv=cv,
        age=age,
    )

    cap_level3_max = False
    if (not is_unassessable_candidate) and (forced_level is None):
        # Strictly reserve Level 1/2 for true critical acute threats (Section 8 danger vitals, major trauma/bleed,
        # stroke, unconsciousness/mental collapse, seizure, chest pain, poisoning, OBG danger, active airway failure).
        # Past resolved episodes (e.g. 'previously had a choke'), palpitations, severe fever, or severe nausea
        # without critical vitals stay capped at Level 3 max.
        if (not has_crisis_text) and (not has_critical_ix) and (not has_liver_decomp) and (
            has_past_episode or has_palpitation or has_non_fatal_sym or all_normal or int(cv.get("n_usable_vitals") or 0) <= 1
        ):
            cap_level3_max = True

        if (is_cert_request or is_refill_request) and (not has_critical_ix) and (all_normal or int(cv.get("n_usable_vitals") or 0) <= 1):
            severity_band = "Administrative / Zero-Resource Request"
            adj_probs = np.array([0.001, 0.004, 0.025, 0.14, 0.83], dtype=np.float64)
            context_notes.append(
                "Medical/fitness certificate or routine refill request with stable/unconcerning presentation — 0 acute resources needed."
            )
        elif non_crisis_anxiety and (all_normal or int(cv.get("n_usable_vitals") or 0) <= 1):
            # Non-crisis situational anxiety / frequent tension with stable vitals -> Level 4/5 Psychiatry
            severity_band = "Mild / Recurrent Non-Crisis"
            adj_probs = np.array([0.002, 0.012, 0.11, 0.58, 0.296], dtype=np.float64) if not has_mild_chronic else np.array([0.001, 0.008, 0.061, 0.55, 0.38], dtype=np.float64)
            # Zero out spurious cardiac/agitation RF probability spillover on benign anxiety
            for rf_name in ("RF_CHEST_PAIN_CARDIAC", "RF_ACUTE_PSYCHOSIS_AGITATION", "RF_SUICIDAL"):
                if rf_name in rf_codes:
                    idx = rf_codes.index(rf_name)
                    adj_rf_probs[idx] = min(adj_rf_probs[idx], 0.08)
            dept_override = "Psychiatry"
            context_notes.append(
                "Non-crisis recurrent anxiety/tension with stable vitals & no suicidal/cardiac red flags — prevented Level-2 over-triage."
            )
            if not htn_verified:
                context_notes.append("Blood pressure & HTN history normal — anxiety not misclassified as hypertension.")

        elif cap_level3_max:
            # Cap non-life-threatening conditions (palpitations, severe fever, severe nausea, resolved prior choke)
            # at Level 3 max so Level 1/2 stay strictly reserved for true life/organ-threatening emergencies.
            p_emerg_raw = float(adj_probs[0] + adj_probs[1])
            if p_emerg_raw > 0.02:
                excess = p_emerg_raw - 0.02
                adj_probs[0] = 0.003
                adj_probs[1] = 0.017
                adj_probs[2] += excess
            for j in range(len(adj_rf_probs)):
                adj_rf_probs[j] = min(float(adj_rf_probs[j]), max(0.05, float(rf_thresholds[j]) * 0.45))
            if has_palpitation and not dept_override:
                dept_override = "Cardiology"
            if has_past_episode:
                severity_band = "Prior / Resolved Episode (Capped <= Level 3)"
                context_notes.append(
                    "Past/resolved episode reported without current hypoxia or Section 8 instability — prioritized at Level 3 max (not L1/L2)."
                )
            elif has_palpitation or has_severe_mod or claims_high_fever:
                if severity_band == "Baseline":
                    severity_band = "Urgent Non-Fatal Priority (Capped <= Level 3)"
                context_notes.append(
                    "No acute Section 8 collapse, stroke, major physical trauma, or altered mental status — reserved L1/L2 for critical threats and capped urgency at Level 3."
                )

        # Dynamic upward calibration for severity modifiers, fever discordance, & comorbidities
        upward_shift = 0.0
        if fever_discordance:
            severity_band = "Subjective High-Fever Discordance"
            upward_shift += 0.38
            context_notes.append(
                f"Symptom–vital discordance: patient reports high fever while measured Temp is {temp_c}°C (possible antipyretic masking/early spike) — urgency raised."
            )
        elif claims_high_fever and (temp_c is None):
            severity_band = "Reported High Fever (Temp Pending)"
            upward_shift += 0.28
            context_notes.append("Patient reports high fever with temperature not yet recorded — elevated priority pending thermometer check.")
        elif mild_fever_discordance:
            upward_shift += 0.14
            context_notes.append(
                f"Patient reports fever with normal measured Temp ({temp_c}°C) — raised modestly for clinical review."
            )

        if has_severe_mod and (struct_row.get("kw_over_dramatic", 0.0) < 0.5 or not has_mild_chronic):
            severity_band = "High Subjective Severity ('severe')"
            upward_shift += 0.30
            context_notes.append("Critical severity phrasing ('severe/intense/worsening') elevated acuity score.")
        elif has_moderate_mod or has_palpitation or has_past_episode:
            if severity_band == "Baseline":
                severity_band = "Moderate / Urgent OPD Symptom"
            upward_shift += 0.16

        # History interactions on non-critical baseline (powered by Previous Condition Intelligence)
        hx_boost = 0.0
        if has_liver_signal:
            if has_liver_decomp:
                hx_boost += 0.35
                severity_band = "Hepatic Decompensation Risk"
                context_notes.append("Liver/CLD with decompensation cues (GI bleed/confusion/ascites) — SpO2 normal does NOT rule out emergency.")
            else:
                hx_boost += 0.20
                if severity_band == "Baseline":
                    severity_band = "Hepatic / Jaundice Workup (SpO2-Blind)"
                context_notes.append("Liver/jaundice pathology cannot be detected by SpO2/Temp alone — requires LFT blood work, USG, and visual scleral/ascites check.")

        if not (is_cert_request or is_refill_request or non_crisis_anxiety):
            if cond_intel["prob_boost"] > 0.0:
                hx_boost += float(cond_intel["prob_boost"])
                for n in cond_intel["context_notes"][:3]:
                    if n not in context_notes:
                        context_notes.append(n)
            if med_prob_boost > 0.0:
                hx_boost += med_prob_boost
                context_notes.extend(med_val_notes[:2])
            if history_impact["prob_boost"] > 0.0:
                hx_boost += float(history_impact["prob_boost"])
                context_notes.append(f"Longitudinal Trend: {history_impact['summary']}")

        total_up = min(0.68, upward_shift + hx_boost)
        if total_up > 0.05:
            # Shift probability mass smoothly from Level 5 -> Level 4 -> Level 3 (and a small share to L2 only if severe + comorbidities)
            shift_5_to_4 = adj_probs[4] * min(0.85, total_up * 1.4)
            adj_probs[4] -= shift_5_to_4
            adj_probs[3] += shift_5_to_4

            shift_4_to_3 = adj_probs[3] * min(0.82, total_up * 1.25)
            adj_probs[3] -= shift_4_to_3
            adj_probs[2] += shift_4_to_3

            if (not cap_level3_max) and ((has_severe_mod and hx_boost > 0.15) or (sbp is not None and sbp >= 180) or has_liver_decomp):
                shift_3_to_2 = adj_probs[2] * 0.28
                adj_probs[2] -= shift_3_to_2
                adj_probs[1] += shift_3_to_2
            elif cap_level3_max:
                # Ensure upward boost lands cleanly in Level 3 (not Level 1/2)
                if adj_probs[2] < 0.62 and (has_severe_mod or claims_high_fever or has_palpitation or has_past_episode):
                    need = 0.62 - adj_probs[2]
                    take4 = min(adj_probs[3] * 0.75, need * 0.7)
                    take5 = min(adj_probs[4] * 0.75, need - take4)
                    adj_probs[3] -= take4
                    adj_probs[4] -= take5
                    adj_probs[2] += (take4 + take5)
                adj_probs[0] = min(adj_probs[0], 0.003)
                adj_probs[1] = min(adj_probs[1], 0.017)

        # Mild / chronic damping when no severe cues, no fever discordance, and normal vitals
        elif has_mild_chronic and all_normal and (not has_critical_ix) and (hx_boost == 0.0):
            if severity_band == "Baseline":
                severity_band = "Mild / Routine"
            shift_3_to_4 = adj_probs[2] * 0.65
            adj_probs[2] -= shift_3_to_4
            adj_probs[3] += shift_3_to_4
            shift_4_to_5 = adj_probs[3] * 0.30
            adj_probs[3] -= shift_4_to_5
            adj_probs[4] += shift_4_to_5
            context_notes.append("Mild/chronic presentation with normal vitals — calibrated down from high urgency.")

        # Explicit measured moderate BP / vital border elevation
        if (sbp is not None and sbp >= 160) or (dbp is not None and dbp >= 100):
            move_to_3 = (adj_probs[3] + adj_probs[4]) * 0.65
            adj_probs[3] *= 0.35
            adj_probs[4] *= 0.35
            adj_probs[2] += move_to_3
            context_notes.append(f"Recorded BP {int(sbp or 0)}/{int(dbp or 0)} mmHg in hypertensive urgency range — prioritized.")

        adj_probs = np.clip(adj_probs, 1e-6, 1.0)
        adj_probs /= adj_probs.sum()

    # 2. Compute transparent 0-100 Acuity Risk Score with factor breakdown
    base_risk = float(
        adj_probs[0] * 96.0
        + adj_probs[1] * 78.0
        + adj_probs[2] * 54.0
        + adj_probs[3] * 32.0
        + adj_probs[4] * 14.0
    )
    vital_pts = 0
    if forced_level == 1:
        vital_pts = 45
        acuity_score = int(round(max(90.0, min(99.0, 92.0 + 6.0 * adj_probs[0]))))
    elif forced_level == 2:
        vital_pts = 35
        acuity_score = int(round(max(72.0, min(89.0, 76.0 + 10.0 * (adj_probs[0] + adj_probs[1])))))
    elif is_unassessable_candidate:
        acuity_score = 50  # Uncertain / Needs nurse capture
    else:
        if has_borderline:
            vital_pts = 14
        elif not all_normal:
            vital_pts = 4
        if is_cert_request or is_refill_request:
            base_risk = min(base_risk, 14.0)
        if cap_level3_max:
            base_risk = min(base_risk, 66.0)
        max_non_crit = 66.0 if cap_level3_max else 84.0
        acuity_score = int(round(max(8.0, min(max_non_crit, base_risk))))

    intent_pts = 0
    if is_cert_request or is_refill_request:
        intent_pts = -12
    elif non_crisis_anxiety or (has_mild_chronic and not has_severe_mod):
        intent_pts = -6
    elif fever_discordance or has_severe_mod:
        intent_pts = 18
    elif has_liver_signal:
        intent_pts = 14

    prior_visits = list(rec.get("prior_visits") or [])
    uploaded_doc = rec.get("uploaded_doc") if isinstance(rec.get("uploaded_doc"), Mapping) else None
    rx_analysis: Optional[Dict[str, Any]] = None
    if uploaded_doc:
        u_conds = list(uploaded_doc.get("conditions") or [])
        u_meds = list(uploaded_doc.get("medications") or [])
        u_labs = list(uploaded_doc.get("lab_notes") or [])
        u_map = list(uploaded_doc.get("column_mapping") or [])
        if not u_map and (u_conds or u_meds or u_labs):
            u_map, u_suit = build_prescription_column_mapping(u_conds, u_meds, u_labs)
        else:
            u_suit = str(uploaded_doc.get("suitability_summary") or "")
        rx_analysis = {
            "filename": str(uploaded_doc.get("filename") or "Uploaded Rx"),
            "ocr_engine": str(uploaded_doc.get("ocr_engine") or "text_parser"),
            "raw_ocr_text": str(uploaded_doc.get("raw_ocr_text") or "")[:400],
            "conditions": u_conds,
            "medications": u_meds,
            "lab_notes": u_labs,
            "column_mapping": u_map,
            "suitability_summary": u_suit,
        }
        if u_map:
            cols_used = sorted({m.get("mapped_column", "") for m in u_map if m.get("mapped_column")})
            context_notes.append(
                f"Prescription '{rx_analysis['filename']}' ({rx_analysis['ocr_engine']}) mapped {len(u_map)} item(s) into {', '.join(cols_used[:3])}."
            )

    history_pts = 12 if history.get("has_history") and (has_liver_signal or has_severe_mod or claims_any_fever or has_critical_ix) else (4 if history.get("has_history") else 0)
    if prior_visits:
        history_pts += 6 + min(10, int(history_impact.get("acuity_boost") or 0) // 2)
    cond_bump = min(14, int(cond_intel.get("acuity_bump") or 0))
    if cond_bump and forced_level is None and not is_unassessable_candidate and not (is_cert_request or is_refill_request or non_crisis_anxiety):
        cap_ceiling = 66 if cap_level3_max else 84
        acuity_score = int(min(cap_ceiling, acuity_score + cond_bump))
        history_pts = max(history_pts, cond_bump)
    med_acuity_bump = min(14, sum(int(mv.get("acuity_bump") or 0) for mv in med_validations))
    if med_acuity_bump and forced_level is None and not is_unassessable_candidate and not (is_cert_request or is_refill_request):
        cap_ceiling = 66 if cap_level3_max else 84
        acuity_score = int(min(cap_ceiling, acuity_score + med_acuity_bump))
        history_pts = max(history_pts, med_acuity_bump)
    if history_impact.get("acuity_boost") and forced_level is None and not is_unassessable_candidate and not (is_cert_request or is_refill_request):
        cap_ceiling = 66 if cap_level3_max else 86
        acuity_score = int(min(cap_ceiling, acuity_score + int(history_impact["acuity_boost"])))
    if rx_analysis and (rx_analysis.get("lab_notes") or rx_analysis.get("conditions") or rx_analysis.get("medications")):
        history_pts = max(history_pts, 6)
    score_breakdown = {
        "final_score": acuity_score,
        "vital_pts": vital_pts,
        "intent_pts": intent_pts,
        "history_pts": history_pts,
        "is_cert_request": is_cert_request,
        "is_refill_request": is_refill_request,
        "has_liver_signal": has_liver_signal,
        "has_liver_decomp": has_liver_decomp,
    }

    return {
        "adjusted_triage_probs": adj_probs.reshape(1, 5),
        "adjusted_rf_probs": adj_rf_probs.reshape(1, -1),
        "acuity_score": acuity_score,
        "score_breakdown": score_breakdown,
        "severity_band": severity_band,
        "context_notes": context_notes,
        "history": history,
        "history_impact": history_impact,
        "condition_intelligence": cond_intel,
        "medicine_validations": med_validations,
        "vital_notes": vital_notes,
        "all_vitals_normal": all_normal,
        "htn_verified": htn_verified,
        "fever_discordance": fever_discordance,
        "dept_override": dept_override,
        "cap_level3_max": cap_level3_max,
        "prescription_analysis": rx_analysis,
    }


def build_doctor_brief(
    rec: Mapping[str, Any],
    esc_dict: Dict[str, Any],
    triage_action: Any,
    department: str,
    detected_flags: Sequence[str],
    clinical_ctx: Dict[str, Any],
) -> Dict[str, Any]:
    """Generate a concise, doctor-ready present-condition report based on symptoms, history & vitals."""
    cv = esc_dict.get("cleaned_vitals") or {}
    age_y = rec.get("age_years")
    age_m = rec.get("age_months")
    age_str = f"{int(age_m)}m" if age_m is not None else f"{int(age_y or 0)}y"
    sex = str(rec.get("sex") or "Other")
    arr = str(rec.get("arrival_mode") or "walk-in")
    preg = str(cv.get("pregnant") or "").strip().upper()
    cc = str(rec.get("chief_complaint") or "").strip() or "No verbal complaint documented"

    hx = clinical_ctx["history"]
    conds = hx["conditions"]
    meds = hx["medications"]
    hx_str = (
        f"Known history: {', '.join(conds) if conds else 'none reported'}"
        + (f"; medications: {', '.join(meds)}" if meds else "")
        + "."
    )

    # Vitals summary line
    bp_s = f"{int(cv['sbp'])}/{int(cv['dbp'])} mmHg" if cv.get("sbp") is not None and cv.get("dbp") is not None else "BP unrecorded"
    hr_s = f"HR {int(cv['hr'])}/min" if cv.get("hr") is not None else "HR unrecorded"
    temp_s = f"Temp {cv['temp_c']}°C" if cv.get("temp_c") is not None else "Temp unrecorded"
    spo2_s = f"SpO2 {int(cv['spo2'])}%" if cv.get("spo2") is not None else "SpO2 unrecorded"
    vitals_line = f"{bp_s}, {hr_s}, {temp_s}, {spo2_s}."

    lvl_str = str(triage_action).upper()
    acuity = clinical_ctx["acuity_score"]
    vnotes = clinical_ctx["vital_notes"]
    cnotes = clinical_ctx["context_notes"]
    crit_rules = esc_dict.get("triggered_rules") or []

    if lvl_str == "ABSTAIN":
        headline = f"{age_str} {sex} ({arr}) — Unassessable intake; immediate nurse vitals & clarification required."
    elif crit_rules:
        rule_txt = "; ".join(r.get("rule_id", "") for r in crit_rules)
        headline = f"{age_str} {sex} ({arr}) — Critical vital escalation ({rule_txt}); route to {department}."
    elif detected_flags:
        headline = f"{age_str} {sex} ({arr}) — Red-flag presentation ({', '.join(detected_flags)}); Priority Level {lvl_str} ({department})."
    elif clinical_ctx["fever_discordance"]:
        headline = f"{age_str} {sex} ({arr}) — Subjective high fever with normal measured temp ({cv.get('temp_c')}°C); Level {lvl_str} ({department})."
    elif clinical_ctx["dept_override"] == "Psychiatry":
        headline = f"{age_str} {sex} ({arr}) — Non-crisis anxiety/tension with stable vitals; Level {lvl_str} (Psychiatry)."
    else:
        v_desc = "stable vitals" if clinical_ctx["all_vitals_normal"] else (", ".join(vnotes) if vnotes else "partial vitals")
        headline = f"{age_str} {sex} ({arr}) — Priority Level {lvl_str} ({department}); {v_desc}."

    condition_parts = [
        f"Presenting with: \"{cc}\" ({clinical_ctx['severity_band']}; Acuity {acuity}/100).",
        f"Vitals: {vitals_line}",
        hx_str,
    ]
    if vnotes:
        condition_parts.append("Vital observations: " + "; ".join(vnotes) + ".")
    rx_ana = clinical_ctx.get("prescription_analysis")
    if rx_ana and rx_ana.get("column_mapping"):
        mapped_desc = "; ".join(
            f"{m['extracted_item']} -> {m['mapped_column']}" for m in rx_ana["column_mapping"][:4]
        )
        condition_parts.append(f"Scanned Prescription ('{rx_ana['filename']}'): {mapped_desc}.")
    if cnotes:
        condition_parts.append("Assessment notes: " + " ".join(cnotes[:2]))

    # Next-step clinical guidance for receiving physician
    steps: List[str] = []
    if lvl_str in ("1", "2"):
        steps.append(f"Immediate physician evaluation in {department} (target <= {'0 min' if lvl_str == '1' else '10-15 min'}).")
    elif lvl_str == "ABSTAIN":
        steps.append("Nurse desk: obtain full vital set (BP, HR, Temp, SpO2) and clarify primary symptom before queue assignment.")
    else:
        steps.append(f"Standard {department} evaluation (Acuity {acuity}/100, Level {lvl_str}).")

    if clinical_ctx["fever_discordance"]:
        steps.append("Re-check temperature, ask about recent paracetamol/antipyretic intake, and evaluate fever focus.")
    if clinical_ctx["dept_override"] == "Psychiatry":
        steps.append("Screen stressors/anxiety triggers (e.g., GAD-7); confirm absence of chest pain or self-harm ideation.")
    if "Diabetes Mellitus" in conds:
        steps.append("Check point-of-care capillary blood glucose.")
    if clinical_ctx["htn_verified"] and (cv.get("sbp") is not None and cv["sbp"] >= 140):
        steps.append("Repeat resting BP after 5 minutes; review antihypertensive adherence.")
    if preg == "Y":
        steps.append("Verify gestational age, fetal movements, and pregnancy-specific BP thresholds.")

    return {
        "headline": headline,
        "present_condition": " ".join(condition_parts),
        "history_conditions": conds,
        "history_medications": meds,
        "acuity_score": acuity,
        "severity_band": clinical_ctx["severity_band"],
        "context_notes": cnotes,
        "recommended_next_steps": steps[:4],
    }


def filter_tailored_checks(
    rec: Mapping[str, Any],
    esc_dict: Dict[str, Any],
    raw_checks: Sequence[Dict[str, Any]],
    history: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Return ONLY age-, sex-, and symptom-applicable checks (never e.g. pregnancy on a male)."""
    cv = esc_dict.get("cleaned_vitals") or {}
    age = float(cv.get("age_years_exact") or rec.get("age_years") or 0.0)
    sex = str(rec.get("sex") or "").strip().upper()
    preg_y = str(cv.get("pregnant") or rec.get("pregnant") or "").strip().upper() == "Y"
    cc_low = str(rec.get("chief_complaint") or "").lower()
    cond_low = str(rec.get("known_conditions") or "").lower()
    med_low = str(rec.get("current_medications") or "").lower()

    is_repro_female = (sex == "F") and (12.0 <= age <= 55.0)
    has_belly_preg_cue = any(
        w in cc_low for w in ("pregnan", "garbh", "karpam", "missed period", "belly", "long belly", "pet phool", "swollen abdomen", "vaginal", "delivery")
    )

    tailored: List[Dict[str, Any]] = []
    for chk in raw_checks:
        cid = chk.get("id")
        # Never show Adult >=16y hypertension to children
        if cid == 3 and age < 16.0:
            continue
        # Never show Infant <3m fever to older children/adults
        if cid == 6 and age >= 0.25:
            continue
        # Never show Pregnancy BP to males or outside reproductive age (unless explicitly pregnant=Y)
        if cid == 7 and (sex == "M" or (not preg_y and not (is_repro_female and has_belly_preg_cue))):
            continue
        # Only show Amber check if triggered OR relevant vital border
        if cid == 8 and chk.get("status") == "pass":
            continue
        tailored.append(dict(chk))

    # Add dynamic patient-specific clinical checks
    has_bloating = any(w in cc_low for w in ("bloat", "gas", "distend", "pet phool", "fat", "weight", "belly", "abdom", "acidity"))
    if (sex != "F" or age > 45.0) and (has_bloating or any(w in cond_low + " " + med_low for w in ("cholesterol", "lipid", "statin", "atorva", "diab", "htn", "fatty"))):
        tailored.append({
            "id": 9,
            "name": "Metabolic / Lipid & Cardiac-Equiv",
            "threshold": "Cholesterol / fatty-liver / atypical MI check",
            "observed": "Bloating/metabolic profile — consider lipid panel & ECG if >45y/DM",
            "status": "amber" if any(w in cond_low for w in ("dm", "diab", "heart", "cad")) else "pass",
            "badge": "Check ECG/Lipid" if any(w in cond_low for w in ("dm", "diab", "heart", "cad")) else "Tailored",
        })

    if is_repro_female and (has_belly_preg_cue or preg_y):
        tailored.append({
            "id": 10,
            "name": "Obstetric / Pregnancy Screening",
            "threshold": "Reproductive age F + abdominal/OBG cue",
            "observed": "Confirm pregnancy status / LMP; apply OBG BP & eclampsia rules",
            "status": "amber" if preg_y else "pass",
            "badge": "OBG Active" if preg_y else "Screen LMP",
        })

    if history and history.get("has_history"):
        hx_list = ", ".join((history.get("conditions") or [])[:2] + (history.get("medications") or [])[:2])
        tailored.append({
            "id": 11,
            "name": "Prior Health History & Meds",
            "threshold": "Cross-checked with active symptoms",
            "observed": hx_list[:72],
            "status": "pass",
            "badge": "History Linked",
        })

    if _LIVER_TEXT_RE.search(cc_low + " " + cond_low + " " + med_low):
        tailored.append({
            "id": 12,
            "name": "Hepatic / Jaundice Screen (Beyond SpO2)",
            "threshold": "SpO2/Temp normal in CLD — check sclera, ascites, LFT/USG",
            "observed": "Needs clinical sclera/abdomen exam + LFT bloods (not detectable via pulse-ox)",
            "status": "amber" if _LIVER_DECOMP_RE.search(cc_low) else "pass",
            "badge": "Decomp Watch" if _LIVER_DECOMP_RE.search(cc_low) else "Visual + LFT",
        })

    return tailored


_RAPID_OCR_ENGINE: Any = None


def _run_windows_media_ocr(img_path: str) -> str:
    """Offline Windows 10/11 built-in WinRT OCR via PowerShell (zero external installs)."""
    ps_script = (
        "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
        "$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | "
        "Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and "
        "$_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]; "
        "function Await($WinRtTask, $ResultType) { "
        "$asTask = $asTaskGeneric.MakeGenericMethod($ResultType); "
        "$netTask = $asTask.Invoke($null, @($WinRtTask)); "
        "$netTask.Wait(-1) | Out-Null; $netTask.Result }; "
        "[Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime] | Out-Null; "
        "[Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime] | Out-Null; "
        "[Windows.Graphics.Imaging.SoftwareBitmap,Windows.Graphics.Imaging,ContentType=WindowsRuntime] | Out-Null; "
        "[Windows.Media.Ocr.OcrEngine,Windows.Media.Ocr,ContentType=WindowsRuntime] | Out-Null; "
        "$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($env:TG_OCR_IMG)) ([Windows.Storage.StorageFile]); "
        "$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream]); "
        "$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder]); "
        "$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap]); "
        "$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages(); "
        "if ($null -eq $engine) { "
        "[Windows.Globalization.Language,Windows.Globalization,ContentType=WindowsRuntime] | Out-Null; "
        "$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage((New-Object Windows.Globalization.Language('en-US'))) }; "
        "if ($null -ne $engine) { "
        "$res = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult]); "
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; Write-Output $res.Text }"
    )
    env = dict(os.environ)
    env["TG_OCR_IMG"] = os.path.abspath(img_path)
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
        capture_output=True,
        text=True,
        timeout=12,
        env=env,
    )
    if proc.returncode == 0:
        return (proc.stdout or "").strip()
    return ""


def _ocr_gemini_vision(img_bytes: bytes, mime_type: str = "image/jpeg") -> str:
    """Optional Tier-0 VLM handwriting OCR when GEMINI_API_KEY is configured in .env."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or len(img_bytes) < 64:
        return ""
    try:
        b64 = base64.b64encode(img_bytes).decode("ascii")
        payload = json.dumps({
            "contents": [{
                "parts": [
                    {
                        "text": (
                            "Transcribe EVERY visible medication/tablet name, dose, diagnosis, and vital sign "
                            "in this prescription or handwritten medical note verbatim (one item per line). "
                            "Do not invent words; output plain text only."
                        )
                    },
                    {"inline_data": {"mime_type": mime_type, "data": b64}},
                ]
            }]
        }).encode("utf-8")
        req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        cands = data.get("candidates") or []
        if cands:
            parts = ((cands[0].get("content") or {}).get("parts")) or []
            return "\n".join(str(p.get("text") or "") for p in parts).strip()
    except Exception:  # noqa: BLE001
        pass
    return ""


def _preprocess_rx_variants(tmp_path: str, img_bytes: bytes) -> List[str]:
    """Produce contrast-enhanced & center-cropped image paths for better handwriting OCR."""
    extra_paths: List[str] = []
    try:
        import cv2  # type: ignore[import-not-found]

        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is not None and frame.size > 0:
            h, w = frame.shape[:2]
            # 1) CLAHE local contrast on grayscale (fixes lined-notebook shadow & faint ink)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
            enh = clahe.apply(gray)
            p_enh = tmp_path + "_enh.png"
            cv2.imwrite(p_enh, enh)
            extra_paths.append(p_enh)

            # 2) Upscaled center-left crop (where paper is usually held up to webcam)
            y0, y1 = int(h * 0.08), int(h * 0.92)
            x0, x1 = int(w * 0.04), int(w * 0.78)
            crop = enh[y0:y1, x0:x1]
            if crop.size > 0:
                crop_up = cv2.resize(crop, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
                p_crop = tmp_path + "_crop.png"
                cv2.imwrite(p_crop, crop_up)
                extra_paths.append(p_crop)
            return extra_paths
    except Exception:  # noqa: BLE001
        pass

    try:
        from PIL import Image, ImageEnhance, ImageOps  # type: ignore[import-not-found]

        with Image.open(tmp_path) as im:
            g = ImageOps.autocontrast(im.convert("L"), cutoff=2)
            g = ImageEnhance.Contrast(g).enhance(2.0)
            g = ImageEnhance.Sharpness(g).enhance(1.8)
            p_enh = tmp_path + "_pil.png"
            g.save(p_enh)
            extra_paths.append(p_enh)
    except Exception:  # noqa: BLE001
        pass
    return extra_paths


def ocr_image_base64(image_base64: str) -> Tuple[str, str]:
    """Run multi-pass handwriting/printed OCR (optional Gemini Vision -> Enhanced RapidOCR + WinRT OCR)."""
    global _RAPID_OCR_ENGINE
    raw_b64 = (image_base64 or "").strip()
    if not raw_b64:
        return "", "none"
    suffix = ".jpg"
    mime = "image/jpeg"
    if raw_b64.startswith("data:"):
        hdr, _, body = raw_b64.partition(",")
        if "png" in hdr.lower():
            suffix = ".png"
            mime = "image/png"
        raw_b64 = body
    try:
        img_bytes = base64.b64decode(raw_b64, validate=False)
    except Exception:  # noqa: BLE001
        return "", "none"
    if len(img_bytes) < 64:
        return "", "none"

    # Tier 0: Optional Gemini Vision VLM when GEMINI_API_KEY is configured (best for doctors' cursive handwriting)
    vlm_txt = _ocr_gemini_vision(img_bytes, mime_type=mime)
    if vlm_txt:
        return vlm_txt, "gemini_vision"

    tmp_path = ""
    extra_paths: List[str] = []
    collected_lines: List[str] = []
    seen_low: set[str] = set()
    engines_used: List[str] = []

    def _add_lines(text_block: str) -> None:
        for ln in (text_block or "").splitlines():
            clean = ln.strip()
            low_k = clean.lower()
            if clean and low_k not in seen_low:
                seen_low.add(low_k)
                collected_lines.append(clean)

    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(img_bytes)
            tmp_path = tf.name

        extra_paths = _preprocess_rx_variants(tmp_path, img_bytes)
        scan_paths = [tmp_path, *extra_paths]

        # 1. RapidOCR ONNX across original + contrast-enhanced/cropped frames
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

            if _RAPID_OCR_ENGINE is None:
                _RAPID_OCR_ENGINE = RapidOCR()
            rapid_hits = 0
            for sp in scan_paths:
                res, _ = _RAPID_OCR_ENGINE(sp)
                if res:
                    txt = "\n".join(str(row[1]) for row in res if len(row) >= 2 and row[1]).strip()
                    if txt:
                        _add_lines(txt)
                        rapid_hits += 1
            if rapid_hits:
                engines_used.append("rapidocr_onnxruntime")
        except Exception:  # noqa: BLE001
            pass

        # 2. Native Windows 10/11 Offline Neural OCR (often reads cursive English better on enhanced crop!)
        if os.name == "nt":
            try:
                best_win_path = extra_paths[0] if extra_paths else tmp_path
                win_txt = _run_windows_media_ocr(best_win_path)
                if not win_txt and best_win_path != tmp_path:
                    win_txt = _run_windows_media_ocr(tmp_path)
                if win_txt:
                    _add_lines(win_txt)
                    engines_used.append("windows_media_ocr")
            except Exception:  # noqa: BLE001
                pass

        # 3. PyTesseract fallback if installed and still empty
        if not collected_lines:
            try:
                import pytesseract  # type: ignore[import-not-found]
                from PIL import Image  # type: ignore[import-not-found]

                best_t_path = extra_paths[0] if extra_paths else tmp_path
                txt = pytesseract.image_to_string(Image.open(best_t_path)).strip()
                if txt:
                    _add_lines(txt)
                    engines_used.append("pytesseract")
            except Exception:  # noqa: BLE001
                pass
    finally:
        for fp in (tmp_path, *extra_paths):
            if fp and os.path.exists(fp):
                try:
                    os.unlink(fp)
                except OSError:
                    pass

    if collected_lines:
        return "\n".join(collected_lines), "+".join(engines_used)
    return "", "none"


_RX_COLUMN_RATIONALE: Dict[str, Tuple[str, str]] = {
    "T2DM": (
        "known_conditions -> cond_diabetes (hx_is_diabetic)",
        "Activates diabetic atypical cardiac ('gas'/'ghabrahat') screening, DKA/hypoglycaemia vigilance & point-of-care glucose check.",
    ),
    "HTN": (
        "known_conditions -> cond_htn (hx_is_htn)",
        "Tracks baseline hypertension so elevated BP spikes or masked angina risks are weighed accurately without false positives.",
    ),
    "High Cholesterol / Dyslipidemia": (
        "known_conditions -> metabolic_lipid_risk",
        "Appropriate for cardiovascular/fatty-liver risk assessment — elevates ECG/lipid check when epigastric/bloating symptoms appear.",
    ),
    "Cardiac / IHD": (
        "known_conditions -> cond_heart (hx_is_heart)",
        "Raises ischemic priority immediately when paired with chest discomfort, dizziness, palpitations, or sweating.",
    ),
    "Asthma / COPD": (
        "known_conditions -> cond_asthma_copd",
        "Couples airway history directly with SpO2 and cough/wheezing complaints for earlier respiratory escalation.",
    ),
    "CKD": (
        "known_conditions -> cond_ckd",
        "Flags renal vulnerability to dehydration, sepsis, or acute drug/fluid shifts during triage scoring.",
    ),
    "Thyroid Disorder": (
        "known_conditions -> cond_thyroid",
        "Explains baseline heart-rate/fatigue variations (brady/tachycardia) to avoid misclassifying chronic thyroid symptoms.",
    ),
    "Pregnancy / ANC": (
        "pregnant='Y' & OBG safety gates",
        "Unlocks obstetric BP (>=140/90 amber, >=160/110 danger), eclampsia vision/swelling, and fetal-movement red-flag rules.",
    ),
    "Anxiety / Psychiatric Hx": (
        "known_conditions -> psychiatry_context",
        "Helps distinguish recurrent non-crisis anxiety (normal vitals) from acute medical emergencies to prevent false Level-2 crowding.",
    ),
    "Liver Disease / CLD": (
        "known_conditions -> hepatic_risk (SpO2-Blind Screen)",
        "Pulse-ox (SpO2) and Temp look normal in liver disease — forces bilirubin/LFT, sclera, and GI-bleed decompensation vigilance.",
    ),
    "Oncology / Chemo": (
        "known_conditions -> cond_cancer_chemo (hx_is_chemo)",
        "Triggers mandatory febrile-neutropenia / sepsis watch whenever any fever is reported alongside chemotherapy history.",
    ),
    "atenolol": (
        "current_medications -> med_beta_blocker",
        "CRITICAL MASKING COLUMN: Beta-blockers blunt heart rate response — prevents normal HR (70–90) from hiding shock or MI.",
    ),
    "metoprolol": (
        "current_medications -> med_beta_blocker",
        "CRITICAL MASKING COLUMN: Masks tachycardia during distress — ensures chest pain/dyspnea isn't downgraded by calm pulse.",
    ),
    "metformin": (
        "current_medications -> med_oral_dm (hx_is_diabetic)",
        "Confirms active T2DM therapy; raises metabolic/cardiac-equivalent & lactic/hypoglycaemia vigilance.",
    ),
    "glimepiride": (
        "current_medications -> med_oral_dm (hx_is_diabetic)",
        "Sulfonylurea risk: triggers hypoglycaemia watch if patient reports sweating, giddiness, drowsiness, or skipped meals.",
    ),
    "insulin": (
        "current_medications -> med_insulin (hx_is_diabetic)",
        "High-alert DM therapy: flags urgent capillary glucose check for altered mental status, vomiting, or diaphoresis.",
    ),
    "atorvastatin": (
        "current_medications -> med_antiplatelet (Lipid/CV)",
        "Signals established cardiovascular/dyslipidemia risk; strengthens chest/epigastric cardiac-equivalent weighting.",
    ),
    "rosuvastatin": (
        "current_medications -> med_antiplatelet (Lipid/CV)",
        "Signals cardiovascular/lipid disease baseline during symptom-history cross-checking.",
    ),
    "aspirin": (
        "current_medications -> med_antiplatelet (hx_is_heart)",
        "Indicates prior coronary/vascular history; warns of both ischemic baseline and higher GI bleeding risk.",
    ),
    "clopidogrel": (
        "current_medications -> med_antiplatelet (hx_is_heart)",
        "Antiplatelet therapy: flags bleeding escalation risk alongside coronary stent/IHD history.",
    ),
    "amlodipine": (
        "current_medications -> med_anti_htn (hx_is_htn)",
        "Confirms treated hypertension; helps interpret current BP control vs hypertensive urgency.",
    ),
    "telmisartan": (
        "current_medications -> med_anti_htn (hx_is_htn)",
        "Confirms antihypertensive therapy and helps validate chronic BP/renal baseline.",
    ),
    "salbutamol inhaler": (
        "current_medications -> med_inhaler",
        "Confirms reactive airway disease; pairs directly with SpO2 and wheeze checks for faster nebulisation routing.",
    ),
    "lactulose / liver therapy": (
        "current_medications -> hepatic_therapy",
        "Confirms chronic liver/encephalopathy management — triggers decompensation & ammonia/LFT vigilance beyond vitals.",
    ),
    "thyroxine": (
        "current_medications -> med_thyroid",
        "Confirms thyroid maintenance therapy in structured history features.",
    ),
    "paracetamol": (
        "current_medications -> antipyretic_masking",
        "Antipyretic & Analgesic Tablet (Fever & Mild Pain) — explains fever-temperature discordance (patient feels hot while temp reads ~37°C).",
    ),
    "Dolo 650": (
        "current_medications -> antipyretic_masking (Paracetamol 650mg)",
        "Antipyretic & Analgesic Tablet (Paracetamol 650mg brand) — accounts for masked/suppressed fever temperature at intake.",
    ),
    "crocin / calpol": (
        "current_medications -> antipyretic_masking",
        "Antipyretic & Analgesic Tablet (Paracetamol brand) — prevents masking true fever severity.",
    ),
    "cetirizine": (
        "current_medications -> antihistamine_non_sedating",
        "2nd-Gen Antihistamine Tablet (Allergy / Sneezing / Urticaria — non-sedating) — notes allergic/URI baseline without severe CNS depression.",
    ),
    "diphenhydramine": (
        "current_medications -> antihistamine_sedating (Benadryl)",
        "1st-Gen Sedating Antihistamine Tablet/Syrup (Allergy / Cough / Sleep — causes drowsiness) — critical so medication-induced drowsiness isn't confused with acute stroke/delirium.",
    ),
    "levocetirizine / fexofenadine": (
        "current_medications -> antihistamine_non_sedating",
        "2nd-Gen Antihistamine Tablet (Allergy / Rhinitis — non-sedating).",
    ),
    "azithromycin": (
        "current_medications -> antibiotic_active",
        "Macrolide Antibiotic Tablet (Bacterial URI / Throat / Chest Infection) — informs persistent infection triage.",
    ),
    "amoxicillin-clavulanate": (
        "current_medications -> antibiotic_active",
        "Broad-Spectrum Penicillin Antibiotic Tablet — flags ongoing bacterial infection or drug allergy check.",
    ),
    "fluoroquinolone / cephalosporin antibiotic": (
        "current_medications -> antibiotic_active",
        "Oral Antibiotic Tablet (UTI / GI / Respiratory Bacterial Infection).",
    ),
    "metronidazole": (
        "current_medications -> antibiotic_gi_anaerobic",
        "Antiprotozoal / Anaerobic Antibiotic Tablet (GI Diarrhoea / Dental Infection).",
    ),
    "ibuprofen / NSAID": (
        "current_medications -> nsaid_gastritis_masking",
        "NSAID Anti-Inflammatory & Pain Tablet — masks fever/pain and raises GI bleed/renal caution in elderly or dehydrated patients.",
    ),
    "diclofenac / NSAID": (
        "current_medications -> nsaid_gastritis_masking",
        "Potent NSAID Pain Tablet — flags gastritis/GI-bleed & renal caution alongside pain masking.",
    ),
    "montelukast": (
        "current_medications -> leukotriene_respiratory",
        "Leukotriene Receptor Antagonist Tablet (Allergic Rhinitis / Asthma Control).",
    ),
    "ondansetron": (
        "current_medications -> antiemetic_active",
        "Antiemetic Tablet (Nausea & Vomiting Relief) — confirms recent vomiting episode during hydration check.",
    ),
    "domperidone": (
        "current_medications -> prokinetic_antiemetic",
        "Prokinetic / Antiemetic Tablet (Nausea, Reflux & Bloating).",
    ),
    "ORS hydration": (
        "current_medications -> oral_rehydration",
        "Oral Rehydration Salts (Electrolyte Fluid Replacement) — flags dehydration/diarrhoea monitoring.",
    ),
    "antacid / PPI": (
        "current_medications -> gi_therapy",
        "Proton-Pump Inhibitor / Antacid Tablet (Acidity & Gastritis) — cross-checked against diabetic cardiac equivalents before assuming simple gas.",
    ),
    "vitamin / supplement": (
        "current_medications -> nutritional_support",
        "Vitamin / Calcium / Micronutrient Tablet — supportive maintenance therapy (non-acute).",
    ),
}

_TABLET_TYPE_CATALOG: Dict[str, str] = {
    "metformin": "Oral Antidiabetic Tablet (Biguanide — Type 2 Diabetes)",
    "glimepiride": "Oral Antidiabetic Tablet (Sulfonylurea — Hypoglycaemia Watch)",
    "insulin": "Injectable Insulin Hormone (Diabetes Glycaemic Control)",
    "atorvastatin": "Statin Lipid-Lowering Tablet (Cholesterol / CV Risk)",
    "rosuvastatin": "Statin Lipid-Lowering Tablet (Cholesterol / CV Risk)",
    "atenolol": "Beta-Blocker Cardiac / BP Tablet (Masks Tachycardia)",
    "metoprolol": "Beta-Blocker Cardiac / BP Tablet (Masks Tachycardia)",
    "amlodipine": "Calcium-Channel Blocker Tablet (Blood Pressure)",
    "telmisartan": "ARB Antihypertensive Tablet (Blood Pressure / Renal)",
    "aspirin": "Antiplatelet Blood-Thinner Tablet (Cardiac / Stroke)",
    "clopidogrel": "Antiplatelet Blood-Thinner Tablet (Stent / CAD)",
    "salbutamol inhaler": "Bronchodilator Inhaler / Tablet (Asthma / Wheezing)",
    "thyroxine": "Thyroid Hormone Replacement Tablet (Hypothyroidism)",
    "lactulose / liver therapy": "Hepatic Encephalopathy / Liver Support Medication",
    "Dolo 650": "Antipyretic & Analgesic Tablet (Paracetamol 650mg — Fever/Pain)",
    "crocin / calpol": "Antipyretic & Analgesic Tablet (Paracetamol Brand)",
    "paracetamol": "Antipyretic & Analgesic Tablet (Fever & Mild Pain)",
    "cetirizine": "2nd-Gen Antihistamine Tablet (Allergy / Cold — Non-Sedating)",
    "diphenhydramine": "1st-Gen Antihistamine Tablet/Syrup (Allergy / Cough — Sedating)",
    "levocetirizine / fexofenadine": "2nd-Gen Antihistamine Tablet (Allergy — Non-Sedating)",
    "azithromycin": "Macrolide Antibiotic Tablet (Respiratory / Throat Infection)",
    "amoxicillin-clavulanate": "Broad-Spectrum Penicillin Antibiotic Tablet",
    "fluoroquinolone / cephalosporin antibiotic": "Oral Bacterial Antibiotic Tablet",
    "metronidazole": "Anaerobic / Antiprotozoal Antibiotic Tablet",
    "ibuprofen / NSAID": "NSAID Anti-Inflammatory & Pain Tablet",
    "diclofenac / NSAID": "NSAID Analgesic Tablet (Pain & Inflammation)",
    "montelukast": "Leukotriene Antagonist Tablet (Asthma / Allergic Rhinitis)",
    "ondansetron": "5-HT3 Antiemetic Tablet (Nausea & Vomiting)",
    "domperidone": "Prokinetic / Antiemetic Tablet (Reflux & Nausea)",
    "ORS hydration": "Oral Rehydration Electrolytes (Dehydration Support)",
    "antacid / PPI": "Proton-Pump Inhibitor / Antacid Tablet (Acidity / Ulcer)",
    "vitamin / supplement": "Vitamin / Mineral Supplement Tablet",
}

_FUZZY_DRUG_ALIASES: Tuple[Tuple[str, str], ...] = (
    ("cetirizine", "cetirizine"),
    ("cetrizine", "cetirizine"),
    ("cetzine", "cetirizine"),
    ("diphenhydramine", "diphenhydramine"),
    ("benadryl", "diphenhydramine"),
    ("levocetirizine", "levocetirizine / fexofenadine"),
    ("fexofenadine", "levocetirizine / fexofenadine"),
    ("paracetamol", "paracetamol"),
    ("acetaminophen", "paracetamol"),
    ("azithromycin", "azithromycin"),
    ("amoxicillin", "amoxicillin-clavulanate"),
    ("augmentin", "amoxicillin-clavulanate"),
    ("metformin", "metformin"),
    ("glimepiride", "glimepiride"),
    ("atorvastatin", "atorvastatin"),
    ("rosuvastatin", "rosuvastatin"),
    ("amlodipine", "amlodipine"),
    ("telmisartan", "telmisartan"),
    ("atenolol", "atenolol"),
    ("metoprolol", "metoprolol"),
    ("clopidogrel", "clopidogrel"),
    ("salbutamol", "salbutamol inhaler"),
    ("montelukast", "montelukast"),
    ("ondansetron", "ondansetron"),
    ("domperidone", "domperidone"),
    ("pantoprazole", "antacid / PPI"),
    ("omeprazole", "antacid / PPI"),
    ("rabeprazole", "antacid / PPI"),
    ("ibuprofen", "ibuprofen / NSAID"),
    ("diclofenac", "diclofenac / NSAID"),
    ("aceclofenac", "diclofenac / NSAID"),
    ("ciprofloxacin", "fluoroquinolone / cephalosporin antibiotic"),
    ("metronidazole", "metronidazole"),
    ("levothyroxine", "thyroxine"),
)


def _fuzzy_match_handwritten_drugs(raw_text: str, already_found: List[str]) -> List[str]:
    """Catch near-miss OCR handwriting (e.g. 'Diphenhy drgmine' -> 'diphenhydramine', 'cetrizine' -> 'cetirizine')."""
    if not raw_text:
        return []
    ocr_norm = raw_text.lower().translate(str.maketrans({"4": "t", "0": "o", "1": "i", "5": "s", "8": "b"}))
    # Build candidate strings: individual lines, space-collapsed lines (fixes split words), and tokens
    cands: List[str] = []
    for ln in ocr_norm.splitlines():
        alpha_ln = re.sub(r"[^a-z]", "", ln)
        if len(alpha_ln) >= 5:
            cands.append(alpha_ln)
        words = [re.sub(r"[^a-z]", "", w) for w in ln.split()]
        words = [w for w in words if len(w) >= 3]
        cands.extend(w for w in words if len(w) >= 5)
        for i in range(len(words) - 1):
            joined = words[i] + words[i + 1]
            if len(joined) >= 6:
                cands.append(joined)

    # Also test concatenated pairs of adjacent short noisy lines (e.g. "e4ris" + "iAe")
    line_alphas = [re.sub(r"[^a-z]", "", ln) for ln in ocr_norm.splitlines()]
    line_alphas = [la for la in line_alphas if la]
    for i in range(len(line_alphas) - 1):
        merged_ln = line_alphas[i] + line_alphas[i + 1]
        if 6 <= len(merged_ln) <= 22:
            cands.append(merged_ln)

    matched_extra: List[str] = []
    for cand in cands:
        best_canon = ""
        best_score = 0.0
        for alias, canon in _FUZZY_DRUG_ALIASES:
            if canon in already_found or canon in matched_extra:
                continue
            # Length sanity filter so short noise never matches long drug names
            if abs(len(cand) - len(alias)) > max(4, len(alias) // 2):
                continue
            ratio = difflib.SequenceMatcher(None, cand, alias).ratio()
            # Boost slightly if first or last 2 characters align well
            if ratio >= 0.72 and (cand[0] == alias[0] or ratio >= 0.80):
                if ratio > best_score:
                    best_score = ratio
                    best_canon = canon
        if best_canon and best_score >= 0.74:
            matched_extra.append(best_canon)
    return matched_extra


def build_prescription_column_mapping(
    conditions: Sequence[str],
    medications: Sequence[str],
    lab_notes: Sequence[str],
    rx_vitals: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, str]], str]:
    """Explain exactly which model columns were populated from an Rx and why each is suitable."""
    mappings: List[Dict[str, str]] = []
    for cond in conditions:
        col, why = _RX_COLUMN_RATIONALE.get(
            cond,
            ("known_conditions (text & comorbidity features)", "Included in clinician brief and medical history risk weighting."),
        )
        mappings.append({
            "extracted_item": cond,
            "category": "Condition",
            "mapped_column": col,
            "suitability_rationale": why,
        })
    for med in medications:
        col, why = _RX_COLUMN_RATIONALE.get(
            med,
            ("current_medications (pharmacology & masking)", "Cross-checked for drug-vital masking and chronic therapy baseline."),
        )
        tab_type = _TABLET_TYPE_CATALOG.get(med, "Prescription Tablet / Medication")
        mappings.append({
            "extracted_item": med,
            "category": "Medication",
            "tablet_type": tab_type,
            "mapped_column": col,
            "suitability_rationale": f"{tab_type} — {why}",
        })
    for lab in lab_notes:
        lbl = lab.split(":", 1)[0].strip()
        if "Lipid" in lbl:
            col, why = "known_conditions (Dyslipidemia / Lipid Panel)", "Elevated lipids raise cardiovascular risk during chest/gas/bloating assessment."
        elif "HbA1c" in lbl:
            col, why = "known_conditions (Glycaemic Control / DM)", "Quantifies chronic diabetes control for metabolic & cardiac risk."
        elif "LFT" in lbl:
            col, why = "known_conditions (Hepatic / Bilirubin)", "Captures liver/jaundice pathology that SpO2 sensors cannot detect."
        elif "Hb" == lbl:
            col, why = "lab_biomarker (Anaemia / Oxygen Delivery)", "Low haemoglobin compounds hypoxia/fatigue risk even when SpO2% reads normal."
        else:
            col, why = "baseline_vitals (Historical BP Reference)", "Provides prior outpatient BP reference to judge acute change."
        mappings.append({
            "extracted_item": lab,
            "category": "Lab / Value",
            "mapped_column": col,
            "suitability_rationale": why,
        })
    if rx_vitals:
        for k, val in rx_vitals.items():
            mappings.append({
                "extracted_item": f"{k}: {val}",
                "category": "Rx Reading",
                "mapped_column": f"{k} (intake vitals)",
                "suitability_rationale": "Extracted prior/recorded physiological reading from prescription document.",
            })

    cols_distinct = sorted({m["mapped_column"].split("->")[0].strip() for m in mappings})
    if mappings:
        suit_summary = (
            f"Mapped {len(mappings)} extracted prescription item(s) across {len(cols_distinct)} input column group(s) "
            f"({', '.join(cols_distinct)}) so the model & doctor see exact clinical justification instead of a blank box."
        )
    else:
        suit_summary = "No structured clinical columns matched automatically; image/document remains attached to the patient profile."
    return mappings, suit_summary


def parse_document_text(text: str, filename: str = "", image_base64: str = "") -> Dict[str, Any]:
    """Extract conditions, medications, labs, OCR text, and column-suitability mapping from Rx/reports."""
    ocr_text = ""
    ocr_engine = "text_stream" if (text or "").strip() else "none"
    if image_base64:
        ocr_text, ocr_engine = ocr_image_base64(image_base64)

    combined_text = "\n".join(part for part in ((text or "").strip(), ocr_text) if part).strip()
    raw = f"{filename} \n {combined_text}".strip()
    low = raw.lower()

    cond_rules: Tuple[Tuple[str, str], ...] = (
        (r"\b(t2dm|t1dm|diabetes|diabetic|dm\b|hba1c|sugar|hyperglyc)", "T2DM"),
        (r"\b(hypertension|htn|high bp|high blood pressure|amlodipine|telmisartan)\b", "HTN"),
        (r"\b(cholesterol|hyperlipidemia|dyslipidemia|ldl|triglyceride|fatty liver|atorvastatin|rosuvastatin|statin)\b", "High Cholesterol / Dyslipidemia"),
        (r"\b(cad|ihd|angina|ischemic|coronary|stent|bypass|heart failure|cardiac)\b", "Cardiac / IHD"),
        (r"\b(asthma|copd|bronchitis|wheez|salbutamol|budesonide)\b", "Asthma / COPD"),
        (r"\b(ckd|chronic kidney|renal|creatinine|dialysis)\b", "CKD"),
        (r"\b(hypothyroid|hyperthyroid|thyroid|tsh|thyroxine|eltroxin)\b", "Thyroid Disorder"),
        (r"\b(pregnan|anc|gestation|obstetric|trimester|gravid)\b", "Pregnancy / ANC"),
        (r"\b(anxiety|depression|gad|panic|ssri|escitalopram|sertraline|alprazolam)\b", "Anxiety / Psychiatric Hx"),
        (r"\b(liver|cirrhosis|hepatitis|fatty liver|cld|jaundice|ascites|sgpt|sgot|bilirubin|lactulose|rifaximin)\b", "Liver Disease / CLD"),
        (r"\b(cancer|chemo|oncology|carcinoma|methotrexate)\b", "Oncology / Chemo"),
    )
    med_rules: Tuple[Tuple[str, str], ...] = (
        (r"\b(metformin|glucochand|glycomet)\b", "metformin"),
        (r"\b(glimepiride|gliclazide|sitagliptin|amaryl|galvus)\b", "glimepiride"),
        (r"\b(insulin|lantus|mixtard|novorapid)\b", "insulin"),
        (r"\b(atorvastatin|atorva)\b", "atorvastatin"),
        (r"\b(rosuvastatin|rosuvas)\b", "rosuvastatin"),
        (r"\b(atenolol)\b", "atenolol"),
        (r"\b(metoprolol|betaloc)\b", "metoprolol"),
        (r"\b(amlodipine|amlochand|stamlo|amlokind)\b", "amlodipine"),
        (r"\b(telmisartan|telmichand|telma|losartan|ramipril)\b", "telmisartan"),
        (r"\b(aspirin|ecosprin)\b", "aspirin"),
        (r"\b(clopidogrel|clopichand|clopitab)\b", "clopidogrel"),
        (r"\b(salbutamol|asthalin|budesonide|foracort|deriphyllin|inhaler)\b", "salbutamol inhaler"),
        (r"\b(levothyroxine|thyroxine|eltroxin)\b", "thyroxine"),
        (r"\b(lactulose|rifaximin|ursodeoxycholic|udca)\b", "lactulose / liver therapy"),
        (r"\b(dolo\s*-?\s*650|dolo\s*-?\s*500|dolo)\b", "Dolo 650"),
        (r"\b(crocin|calpol)\b", "crocin / calpol"),
        (r"\b(paracetamol|pcm|acetaminophen)\b", "paracetamol"),
        (r"\b(azithromycin|azithral|azee)\b", "azithromycin"),
        (r"\b(amoxicillin|augmentin|mox|clavum)\b", "amoxicillin-clavulanate"),
        (r"\b(ciprofloxacin|ofloxacin|levofloxacin|norflox|cefixime|cefpodoxime)\b", "fluoroquinolone / cephalosporin antibiotic"),
        (r"\b(metronidazole|flagyl)\b", "metronidazole"),
        (r"\b(ibuprofen|brufen|combiflam)\b", "ibuprofen / NSAID"),
        (r"\b(diclofenac|voveran|aceclofenac|zerodol)\b", "diclofenac / NSAID"),
        (r"\b(cetirizine|cetrizine|cetzine)\b", "cetirizine"),
        (r"\b(diphenhydramine|benadryl)\b", "diphenhydramine"),
        (r"\b(levocetirizine|allegra|fexofenadine)\b", "levocetirizine / fexofenadine"),
        (r"\b(montelukast|montair)\b", "montelukast"),
        (r"\b(ondansetron|ondem|emeset)\b", "ondansetron"),
        (r"\b(domperidone|domstal)\b", "domperidone"),
        (r"\b(ors|electral)\b", "ORS hydration"),
        (r"\b(pantoprazole|pan\s*-?\s*40|pan\s*-?\s*d|omeprazole|rabeprazole|esomeprazole|ranitidine|rantac|antacid)\b", "antacid / PPI"),
        (r"\b(shelcal|calcium|vitamin\s*d3|becosules|multivitamin|folic\s*acid)\b", "vitamin / supplement"),
    )

    found_conds: List[str] = []
    for pat, label in cond_rules:
        if re.search(pat, low) and label not in found_conds:
            found_conds.append(label)

    found_meds: List[str] = []
    for pat, label in med_rules:
        m_med = re.search(pat, low)
        if m_med:
            out_label = label
            if label == "Dolo 650":
                matched_raw = m_med.group(0).strip()
                out_label = "Dolo 650" if "650" in matched_raw or matched_raw == "dolo" else matched_raw.title()
            if out_label not in found_meds:
                found_meds.append(out_label)

    # Fuzzy handwritten drug matcher (recovers OCR splits/typos like 'Diphenhy drgmine' -> 'diphenhydramine')
    for f_med in _fuzzy_match_handwritten_drugs(combined_text, found_meds):
        if f_med not in found_meds:
            found_meds.append(f_med)

    # Also capture explicit Tab./Cap./Syp./Inj. drug entries not yet listed
    known_low_tokens = {m.lower() for m in found_meds}
    for rx_m in re.finditer(r"\b(?:tab|cap|syp|syrup|inj|drop)\.?\s+([a-z][a-z0-9\-]{2,22}(?:\s+\d+\s*(?:mg|ml|mcg))?)", low):
        cand = rx_m.group(1).strip()
        cand_word = cand.split()[0]
        if cand_word in ("the", "for", "with", "daily", "twice", "once", "after", "before"):
            continue
        if not any(cand_word in tok or tok in cand_word for tok in known_low_tokens):
            found_meds.append(cand.title())
            known_low_tokens.add(cand_word)
            if len(found_meds) >= 12:
                break

    lab_notes: List[str] = []
    for lab_pat, lab_lbl in (
        (r"(?:hba1c)\s*[:=\-]?\s*(\d+(?:\.\d+)?)\s*%?", "HbA1c"),
        (r"(?:ldl|cholesterol)\s*[:=\-]?\s*(\d+(?:\.\d+)?)", "Lipid/Cholesterol"),
        (r"(?:bilirubin|sgpt|sgot|alt|ast)\s*[:=\-]?\s*(\d+(?:\.\d+)?)", "LFT/Bilirubin"),
        (r"(?:bp|blood pressure)\s*[:=\-]?\s*(\d{2,3}\s*/\s*\d{2,3})", "Recorded BP"),
        (r"(?:hb|haemoglobin|hemoglobin)\s*[:=\-]?\s*(\d+(?:\.\d+)?)", "Hb"),
    ):
        m = re.search(lab_pat, low)
        if m:
            lab_notes.append(f"{lab_lbl}: {m.group(1)}")

    rx_vitals: Dict[str, Any] = {}
    m_bp = re.search(r"\b(?:bp|blood pressure)\s*[:=\-]?\s*(\d{2,3})\s*/\s*(\d{2,3})\b", low)
    if m_bp:
        rx_vitals["bp_systolic"] = int(m_bp.group(1))
        rx_vitals["bp_diastolic"] = int(m_bp.group(2))
    m_o2 = re.search(r"\b(?:spo2|oxygen|o2)\s*[:=\-]?\s*(\d{2,3})\s*%?", low)
    if m_o2:
        rx_vitals["spo2_pct"] = int(m_o2.group(1))

    column_mapping, suit_summary = build_prescription_column_mapping(found_conds, found_meds, lab_notes, rx_vitals)

    src_lbl = f" ({ocr_engine})" if ocr_engine not in ("none", "text_stream") else ""
    summary = (
        f"Extracted {len(found_conds)} condition(s), {len(found_meds)} medication(s)"
        + (f", labs ({', '.join(lab_notes)})" if lab_notes else "")
        + (f" from '{filename}'{src_lbl}." if filename else f"{src_lbl}.")
    )
    if not found_conds and not found_meds and not lab_notes:
        if ocr_text:
            summary = f"OCR ({ocr_engine}) read text from '{filename or 'webcam'}' but found no standard drug/diagnosis keywords — review OCR preview or tap chips below."
        else:
            summary = (
                "No OCR text detected automatically (handwritten image or OCR package missing — "
                "run 'pip install rapidocr-onnxruntime' or tap the Rx chips below)."
            )

    medication_details = [
        {
            "name": m,
            "tablet_type": _TABLET_TYPE_CATALOG.get(m, "Prescription Tablet / Medication"),
        }
        for m in found_meds
    ]

    return {
        "conditions": found_conds,
        "medications": found_meds,
        "medication_details": medication_details,
        "conditions_str": "; ".join(found_conds),
        "medications_str": "; ".join(found_meds),
        "lab_notes": lab_notes,
        "rx_vitals": rx_vitals,
        "raw_ocr_text": (ocr_text or (text or "").strip())[:1000],
        "ocr_engine": ocr_engine,
        "column_mapping": column_mapping,
        "suitability_summary": suit_summary,
        "summary": summary,
    }


def _describe_request_intent(cc_raw: str, department: str) -> Tuple[str, str]:
    """Identify the specific patient request dynamically (never a canned generic string)."""
    cc = (cc_raw or "").strip()
    low = cc.lower()
    snippet = (cc[:85] + "...") if len(cc) > 85 else (cc or "no verbal text")

    if _ADMIN_CERT_RE.search(cc):
        return (
            "Medical / Fitness Certificate Request",
            f"The patient is requesting a medical or fitness certificate (\"{snippet}\") rather than presenting with an acute medical emergency — 0 diagnostic or emergency resources are required.",
        )
    if _ADMIN_REFILL_RE.search(cc):
        return (
            "Routine Medication / Glasses Refill",
            f"The patient came for a scheduled refill or optical check (\"{snippet}\") for ongoing maintenance — 0 acute emergency interventions are needed.",
        )
    if _LIVER_TEXT_RE.search(cc):
        return (
            "Hepatic / Liver Evaluation (Non-Vital Organ Risk)",
            f"The patient reports liver/jaundice-related concerns (\"{snippet}\"). Pulse oximetry (SpO2) and temperature cannot detect liver injury — clinical sclera/ascites inspection, LFT blood tests, and ultrasound drive priority.",
        )
    if re.search(r"\b(tooth|daant|daadh|gum|wisdom|dental)\b", low):
        return (
            "Dental / Oral Complaint",
            f"Localized dental symptom (\"{snippet}\") with stable systemic vitals — routed to {department} with no systemic emergency markers.",
        )
    if re.search(r"\b(rash|itch|khujli|ringworm|daad|skin|pimple|eczema|acne|scabies)\b", low):
        return (
            "Dermatological / Skin Complaint",
            f"Superficial skin complaint (\"{snippet}\") without airway/anaphylactic swelling — requires outpatient {department} topical evaluation (0–1 resource).",
        )
    if re.search(r"\b(sprain|moch|knee|back pain|kamar|joint|ankle|wrist|shoulder|fracture)\b", low):
        return (
            "Musculoskeletal / Orthopaedic Complaint",
            f"Localized limb/joint complaint (\"{snippet}\") — priority depends on whether imaging/reduction resources (>=1–2 resources) are needed in {department}.",
        )
    if re.search(r"\b(acidity|gas|constipation|kabz|indigestion|pet mein jalan)\b", low):
        return (
            "Mild GI / Epigastric Discomfort",
            f"Upper-GI complaint (\"{snippet}\") evaluated against cardiac-equivalent risk factors (age, diabetes, sweating) before assigning routine {department} care.",
        )
    if re.search(r"\b(cold|zukaam|sardi|sneezing|sore throat|cough|khansi)\b", low):
        return (
            "Upper Respiratory / Cough Symptom",
            f"Respiratory symptom (\"{snippet}\") cross-checked against SpO2 and breathing-distress cues to rule out hypoxia before routing to {department}.",
        )
    if re.search(r"\b(follow[- ]?up|report|check ?up|jaanch|routine)\b", low):
        return (
            "Routine Follow-Up / Report Review",
            f"Follow-up or report review (\"{snippet}\") requiring minimal/zero acute interventions with reassuring vitals.",
        )
    return (
        f"{department} Clinical Presentation",
        f"Evaluated exact complaint (\"{snippet}\") alongside objective vitals, red-flag probabilities, and medical history.",
    )


def build_level_reasoning(
    rec: Mapping[str, Any],
    esc_dict: Dict[str, Any],
    triage_action: Any,
    department: str,
    detected_flags: Sequence[str],
    clinical_ctx: Dict[str, Any],
    adj_triage_probs: np.ndarray,
    vitals_summary: str,
) -> Dict[str, Any]:
    """Explain dynamically WHY this exact score & level were chosen for THIS patient's request."""
    lvl_str = str(triage_action).upper()
    acuity = int(clinical_ctx.get("acuity_score") or 30)
    sb = clinical_ctx.get("score_breakdown") or {}
    em_pct = round(float(adj_triage_probs[0, 0] + adj_triage_probs[0, 1]) * 100.0, 1)
    cv = esc_dict.get("cleaned_vitals") or {}
    crit = esc_dict.get("triggered_rules") or []
    amb = esc_dict.get("amber_rules") or []
    hx = clinical_ctx.get("history") or {}
    cnotes = clinical_ctx.get("context_notes") or []
    cc_raw = str(rec.get("chief_complaint") or "").strip()

    req_label, req_explain = _describe_request_intent(cc_raw, department)

    band_desc = (
        "90–100 = Level 1 Resuscitation" if acuity >= 90 else
        "70–89 = Level 2 Emergent" if acuity >= 70 else
        "45–69 = Level 3 Priority OPD" if acuity >= 45 else
        "26–44 = Level 4 Less Urgent" if acuity >= 26 else
        "0–25 = Level 5 Routine / 0 Resources"
    )
    score_explain = (
        f"Score {acuity}/100 ({band_desc}): Vitals contribution {sb.get('vital_pts', 0):+d} pts, "
        f"Request/Severity modifier {sb.get('intent_pts', 0):+d} pts, "
        f"History risk {sb.get('history_pts', 0):+d} pts; Emergency probability P(L1+L2) = {em_pct}%."
    )

    factors: List[str] = [
        f"Intent: {req_label}",
        f"Acuity Score: {acuity}/100",
        f"Vitals: {vitals_summary}",
        f"P(Emergency): {em_pct}%",
    ]
    if hx.get("has_history"):
        hx_txt = ", ".join((hx.get("conditions") or []) + (hx.get("medications") or []))
        factors.append(f"History: {hx_txt}")

    if lvl_str == "ABSTAIN":
        title = "Why ABSTAIN — Insufficient Signal to Safely Rule Out Emergency"
        why_important = (
            f"{req_explain} Because the complaint lacks actionable symptom details and only {cv.get('n_usable_vitals', 0)}/4 vitals are usable, "
            "guessing a routine queue carries a 20x missed-emergency penalty. Keeping the patient at the nurse desk ensures safe vital capture first."
        )
        summary = score_explain
    elif crit:
        rule_txt = "; ".join(r.get("explanation", r.get("rule_id", "")) for r in crit)
        title = f"Why Level {lvl_str} (Critical Override) — {req_label}"
        why_important = (
            f"Hard-coded Section 8 rule fired BEFORE ML: {rule_txt} Even though the request states \"{cc_raw or 'minimal symptoms'}\", "
            f"crossing this physiological cutoff signals acute collapse risk requiring immediate {department} care."
        )
        summary = score_explain
    elif detected_flags:
        rf_str = ", ".join(detected_flags)
        title = f"Why Level {lvl_str} (Red-Flag Alert: {rf_str}) — {req_label}"
        why_important = (
            f"{req_explain} Active red flag(s) [{rf_str}] trigger mandatory Level 2 priority even if vitals ({vitals_summary}) look borderline or masked "
            f"(e.g., beta-blockers blunting tachycardia). Under ESI rules, missing this carries 20x risk."
        )
        summary = score_explain
    elif sb.get("has_liver_signal"):
        title = f"Why Level {lvl_str} (Hepatic / Organ Risk Beyond SpO2) — {req_label}"
        why_important = (
            f"{req_explain} Even with reassuring pulse-oximetry ({vitals_summary}), liver conditions cannot be screened by SpO2 alone; "
            f"Acuity {acuity}/100 reflects diagnostic blood/imaging need and decompensation vigilance in {department}."
        )
        summary = score_explain
    elif clinical_ctx.get("cap_level3_max") and lvl_str == "3":
        title = f"Why Level 3 ({department}) — Urgent Non-Fatal Border (L1/L2 Reserved)"
        why_important = (
            f"{req_explain} No immediate Section 8 vital collapse, major physical trauma, stroke, severe active bleeding, "
            f"or complete altered mental status was found ({vitals_summary}). Level 3 places this patient ahead of routine L4/L5 "
            "while reserving Level 1/2 strictly for immediately life-threatening emergencies."
        )
        summary = score_explain
    elif clinical_ctx.get("fever_discordance") or any("severe" in n.lower() or "comorbidity" in n.lower() for n in cnotes):
        title = f"Why Level {lvl_str} (Elevated Priority) — {req_label}"
        why_important = (
            f"{req_explain} Despite calm measured vitals ({vitals_summary}), severity/discordance or history notes ({' '.join(cnotes[:2])}) "
            "show potential symptom–vital lag (such as antipyretic-masked fever), justifying priority ahead of Level 5."
        )
        summary = score_explain
    elif amb:
        amb_txt = "; ".join(r.get("explanation", r.get("rule_id", "")) for r in amb)
        title = f"Why Level {lvl_str} (Amber Vital Caution) — {req_label}"
        why_important = f"{req_explain} Vitals fall in the Section 3 Amber zone ({amb_txt}), raising risk above routine waiting-hall queues."
        summary = score_explain
    elif clinical_ctx.get("dept_override") == "Psychiatry":
        title = f"Why Level {lvl_str} ({department}) — Non-Crisis Calibration"
        why_important = (
            f"{req_explain} With stable vitals ({vitals_summary}), zero Section 8/red-flag triggers, and no HTN history, FirstPulse OPD prevents "
            "false-positive Level-2 crowding while ensuring supportive Psychiatry follow-up."
        )
        summary = score_explain
    else:
        title = f"Why Level {lvl_str} ({department}) — {req_label}"
        why_important = (
            f"{req_explain} Objective vitals ({vitals_summary}) show no acute distress, so Acuity {acuity}/100 accurately places this case at Level {lvl_str} "
            "to keep emergency doctors free for true emergencies."
        )
        summary = score_explain

    return {
        "title": title,
        "request_intent": req_label,
        "why_important": why_important,
        "summary": summary,
        "factors": factors,
    }


def parse_voice_command(transcript: str) -> Dict[str, Any]:
    """Parse natural voice/text intake into demographics, symptoms, history, and estimated vitals.

    Explicitly spoken vitals (e.g., 'BP 150 by 92', 'temp 102', 'SpO2 88', 'pulse 118') override
    approximations. When numeric vitals are omitted, symptoms drive physiologically realistic
    baseline estimates (e.g., 'fever' raises Temp/HR; 'breathless' lowers SpO2) tagged clearly
    as voice-estimated so nurses verify with hardware sensors.
    """
    raw = (transcript or "").strip()
    low = raw.lower()

    # Demographics
    age_years: Optional[int] = None
    m_age = re.search(
        r"\b(?:age|aged|yrs?|years?|saal)\s*(?:is|of|:)?\s*(\d{1,3})\b|^(\d{1,3})\s*(?:yr|yrs|year|years|yo|y\b|male|female|man|woman|boy|girl)",
        low,
    )
    if m_age:
        val = int(m_age.group(1) or m_age.group(2))
        if 0 <= val <= 115:
            age_years = val

    sex: Optional[str] = None
    pregnant: str = ""
    if re.search(r"\b(female|woman|lady|girl|pregnant|garbh\w*|pregnancy)\b", low):
        sex = "F"
        if re.search(r"\b(pregnant|garbh\w*|pregnancy|trimester|anc)\b", low):
            pregnant = "Y"
    elif re.search(r"\b(male|man|boy|gentleman)\b", low):
        sex = "M"

    # Explicit spoken vitals
    sbp: Optional[int] = None
    dbp: Optional[int] = None
    hr: Optional[int] = None
    temp_c: Optional[float] = None
    spo2: Optional[int] = None
    vital_notes: Dict[str, str] = {}
    estimated_flags: Dict[str, bool] = {}

    m_bp = re.search(r"\b(?:bp|blood pressure)\s*(?:is|of|:)?\s*(\d{2,3})\s*(?:/|by|over)\s*(\d{2,3})\b", low)
    if m_bp:
        sbp, dbp = int(m_bp.group(1)), int(m_bp.group(2))
        vital_notes["bp"] = f"Voice spoken BP {sbp}/{dbp}"

    m_temp = re.search(
        r"\b(?:temp|temperature|fever)\s*(?:is|of|at|:)?\s*(9\d(?:\.\d)?|10\d(?:\.\d)?|11[0-3](?:\.\d)?|3\d(?:\.\d)?|4[0-4](?:\.\d)?)\b",
        low,
    )
    if m_temp:
        tv = float(m_temp.group(1))
        if 86.0 <= tv <= 113.0:
            temp_c = round((tv - 32.0) * 5.0 / 9.0, 1)
            vital_notes["temp_c"] = f"Voice spoken {tv}°F → {temp_c}°C"
        elif 33.0 <= tv <= 44.0:
            temp_c = round(tv, 1)
            vital_notes["temp_c"] = f"Voice spoken {temp_c}°C"

    m_hr = re.search(r"\b(?:pulse|heart rate|hr)\s*(?:is|of|at|:)?\s*(\d{2,3})\b", low)
    if m_hr:
        hr = int(m_hr.group(1))
        vital_notes["pulse_bpm"] = f"Voice spoken HR {hr}"

    m_o2 = re.search(r"\b(?:spo2|oxygen|o2|saturation)\s*(?:is|of|at|:)?\s*(\d{2,3})\b", low)
    if m_o2:
        spo2 = int(m_o2.group(1))
        vital_notes["spo2_pct"] = f"Voice spoken SpO2 {spo2}%"

    # Physiological approximations when numbers were not explicitly spoken
    est_sbp, est_dbp, est_hr, est_temp, est_spo2 = 120, 78, 78, 36.8, 98
    temp_tag = "Baseline"
    bp_tag = "Baseline"
    hr_tag = "Baseline"
    o2_tag = "Baseline"

    if _HIGH_FEVER_CLAIM_RE.search(low) or re.search(r"\b(severe fever|very hot|burning)\b", low):
        est_temp = max(est_temp, 39.2)
        est_hr = max(est_hr, 108)
        est_sbp, est_dbp = 114, 74
        est_spo2 = min(est_spo2, 97)
        temp_tag = "Raised ~39.2°C (high fever — verify)"
        hr_tag = "Febrile HR ~108 (est.)"
    elif _ANY_FEVER_CLAIM_RE.search(low) or re.search(r"\b(chills|shivering|rigors)\b", low):
        est_temp = max(est_temp, 38.4)
        est_hr = max(est_hr, 98)
        est_sbp, est_dbp = 118, 76
        temp_tag = "Raised ~38.4°C (fever — verify)"
        hr_tag = "Febrile HR ~98 (est.)"

    if _ACTIVE_BREATH_CRISIS_RE.search(low) and not _PAST_EPISODE_RE.search(low):
        est_spo2 = min(est_spo2, 86)
        est_hr = max(est_hr, 122)
        est_sbp, est_dbp = 132, 84
        o2_tag = "Dropped ~86% (severe distress — verify)"
        hr_tag = "Distress HR ~122 (est.)"
    elif re.search(r"\b(breathless|shortness of breath|asthma|wheez|saans phool|difficulty breathing)\b", low) and not _PAST_EPISODE_RE.search(low):
        est_spo2 = min(est_spo2, 91)
        est_hr = max(est_hr, 110)
        est_sbp, est_dbp = 126, 80
        o2_tag = "Lowered ~91% (breathless — verify)"
        hr_tag = "Elevated HR ~110 (est.)"

    if re.search(r"\b(stroke|face droop|paralysis|lakwa|slurred)\b", low):
        est_sbp, est_dbp = max(est_sbp, 174), max(est_dbp, 96)
        est_hr = max(est_hr, 94)
        est_spo2 = min(est_spo2, 95)
        bp_tag = "Elevated ~174/96 (neuro alert)"
    elif re.search(r"\b(chest pain|chest tightness|seene mein dard|ghabrahat|sweating|paseena)\b", low):
        est_sbp, est_dbp = max(est_sbp, 148), max(est_dbp, 92)
        est_hr = max(est_hr, 106)
        est_spo2 = min(est_spo2, 95)
        bp_tag = "Elevated ~148/92 (chest/stress)"
        hr_tag = "Elevated HR ~106 (est.)"
    elif re.search(r"\b(unconscious|behosh|faint|bleeding|vomiting blood|khoon|shock)\b", low):
        est_sbp, est_dbp = 88, 56
        est_hr = max(est_hr, 120)
        est_temp = min(est_temp, 36.3)
        est_spo2 = min(est_spo2, 93)
        bp_tag = "Dropped ~88/56 (bleed/collapse — verify)"
        hr_tag = "Compensatory HR ~120 (est.)"
    elif re.search(r"\b(dizzy|dizziness|chakkar|nausea|vomiting|ulti|diarrhoea|dast|weakness)\b", low):
        est_sbp, est_dbp = min(est_sbp, 104), min(est_dbp, 68)
        est_hr = max(est_hr, 102)
        bp_tag = "Soft BP ~104/68 (nausea/dizzy)"
        hr_tag = "HR ~102 (est.)"

    if _PALPITATION_RE.search(low):
        est_hr = max(est_hr, 118)
        hr_tag = "Elevated HR ~118 (palpitation — verify)"
    if _HYPERTENSION_TEXT_RE.search(low):
        est_sbp, est_dbp = max(est_sbp, 162), max(est_dbp, 96)
        est_hr = max(est_hr, 90)
        bp_tag = "Elevated ~162/96 (high BP spoken)"

    if sbp is None or dbp is None:
        sbp, dbp = est_sbp, est_dbp
        estimated_flags["bp"] = True
        vital_notes["bp"] = bp_tag
    if hr is None:
        hr = est_hr
        estimated_flags["pulse_bpm"] = True
        vital_notes["pulse_bpm"] = hr_tag
    if temp_c is None:
        temp_c = est_temp
        estimated_flags["temp_c"] = True
        vital_notes["temp_c"] = temp_tag
    if spo2 is None:
        spo2 = est_spo2
        estimated_flags["spo2_pct"] = True
        vital_notes["spo2_pct"] = o2_tag

    parsed_hx = parse_document_text(raw, "")
    return {
        "chief_complaint": raw,
        "age_years": age_years,
        "sex": sex,
        "pregnant": pregnant,
        "bp_systolic": sbp,
        "bp_diastolic": dbp,
        "pulse_bpm": hr,
        "temp_c": round(float(temp_c), 1),
        "spo2_pct": spo2,
        "known_conditions": parsed_hx.get("conditions_str", ""),
        "current_medications": parsed_hx.get("medications_str", ""),
        "vital_notes": vital_notes,
        "estimated_flags": estimated_flags,
        "summary": (
            f"Voice auto-adjusted vitals → Temp {round(float(temp_c), 1)}°C, "
            f"BP {sbp}/{dbp}, HR {hr}/min, SpO2 {spo2}%."
        ),
    }
