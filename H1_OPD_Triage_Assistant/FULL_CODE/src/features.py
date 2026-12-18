"""Deterministic multilingual & clinical feature engineering for TriageGuard.

Extracts fast (<5ms/patient), leak-free tabular + clinical-interaction +
multilingual lexicon features from raw intake records, sanitized vitals, and
Section 8 deterministic escalation outputs.
"""
from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from .escalation_rules import evaluate_escalation
from .vitals_cleaner import clean_vitals_record, compute_age_years

# Independence Day / Sunday short-session OPD dates in dataset window
HOLIDAY_DATES = {"2026-08-15"}

# ---------------------------------------------------------------------------
# Text normalization helpers
# ---------------------------------------------------------------------------
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
_MULTI_SPACE_RE = re.compile(r"\s+")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_NON_ASCII_RE = re.compile(r"[^\x00-\x7F]")
_WORD_RE = re.compile(r"[a-zA-Z0-9\u0900-\u097F]+")

UNINFORMATIVE_EXACT = {
    "", "-", "--", "---", ".", "..", "...", "....", "?", "??", "???",
    "na", "n/a", "nil", "none", "nan", "null", "opd", "same", "check",
    "checkup", "check up", "xx", "xxx", "ok", "test", "dikhana hai",
    "doctor ko dikhana hai", "dr ko dikhana hai", "bas dikhana hai",
    "appointment", "visit", "general", "problem", "issue", "takleef",
    "bimar", "bimaar", "sick", "ill", "not well", "kuch nahi", "nothing",
}

# Pre-compiled keyword groups for Conditions & Medications
COND_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "cond_diabetes": ("sugar", "dm", "t2dm", "t1dm", "diabet", "madhumeh"),
    "cond_htn": ("htn", "hypertension", "high bp", "bp patient", "bp ki", "blood pressure", "bp"),
    "cond_heart": ("heart", "cad", "ihd", "cardiac", "dil ki", "angina", "bypass", "stent", "mi ", "heart failure"),
    "cond_asthma_copd": ("asthma", "copd", "bronchitis", "dama", "saans ki bimari", "wheez"),
    "cond_ckd": ("kidney", "ckd", "renal", "gurde", "dialysis"),
    "cond_cancer_chemo": ("cancer", "chemo", "chemotherapy", "carcinoma", "leukemia", "lymphoma", "oncology", "tumour", "tumor"),
    "cond_thyroid": ("thyroid", "hypothyroid", "hyperthyroid"),
    "cond_epilepsy": ("epilepsy", "fits", "seizure", "mirgi"),
    "cond_tb": ("tb", "tuberculosis", "tapedik"),
    "cond_arthritis": ("arthritis", "gathiya", "joint"),
    "cond_none": ("nil", "none", "no known", "koi nahi", "koi bimari nahi", "na", "nothing"),
}

MED_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "med_insulin": ("insulin", "mixtard", "lantus", "huminsulin", "novorapid"),
    "med_oral_dm": ("metformin", "glucochand", "glimepiride", "gliclazide", "sitagliptin", "sugar ki goli", "sugar tablet"),
    "med_beta_blocker": ("atenolol", "metoprolol", "propranolol", "bisoprolol", "carvedilol", "nebivolol", "betaloc", "beta blocker"),
    "med_anti_htn": ("amlodipine", "amlochand", "telmisartan", "telmichand", "losartan", "enalapril", "ramipril", "nifedipine", "bp tablet", "bp ki goli", "bp goli"),
    "med_antiplatelet": ("aspirin", "ecosprin", "clopidogrel", "clopichand", "atorvastatin", "rosuvastatin", "blood thinner"),
    "med_inhaler": ("inhaler", "salbutamol", "budesonide", "asthalin", "foracort", "pump", "rotahaler"),
    "med_thyroid": ("thyroxine", "thyrochand", "eltroxin", "levothyroxine"),
    "med_painkiller": ("diclofenac", "ibuprofen", "painkiller", "pain killer", "paracetamol", "combiflam", "aceclofenac"),
    "med_chemo": ("chemo", "methotrexate", "cyclophosphamide", "cisplatin", "tamoxifen"),
    "med_anti_epileptic": ("phenytoin", "valproate", "levetiracetam", "carbamazepine", "fits ki goli"),
    "med_none": ("nil", "none", "no medicine", "koi dawai nahi", "na", "nothing", "don't know"),
}

# Multilingual lexicon cues for all 30 Red Flags + Resource/Dept clues
LEXICON_PATTERNS: Dict[str, Tuple[str, ...]] = {
    # --- Red flag cues ---
    "kw_chest_pain": (
        "chest pain", "chest heaviness", "chest tightness", "chest pressure", "pressure in chest",
        "seene mein dard", "seene me dard", "chhati mein dard", "chhati me dard", "chhati bhari",
        "सीने में दर्द", "छाती में दर्द", "छाती", "buke byatha", "buke chap", "nenju vali",
        "chaati noppi", "chhatit dukh", "left arm", "bayen haath", "kandhe tak",
    ),
    "kw_cardiac_equiv": (
        "ghabrahat", "ghabrah", "uneasiness", "bechaini", "paseena", "cold sweat", "sweating",
        "pet mein gas", "gas ban", "gas problem", "acidity", "seene mein jalan", "chakkar",
    ),
    "kw_stroke": (
        "face droop", "face deviated", "mouth tilted", "muh tedha", "munh tedha", "chehra tedha",
        "मुँह टेढ़ा", "slurred", "zubaan", "awaaz ladkhada", "bol nahi pa", "paralysis", "lakwa",
        "ek side", "ek taraf", "one side", "haath pair sunn", "sunn ho gaya", "ek baju",
    ),
    "kw_resp_distress": (
        "cannot breathe", "can't breathe", "struggling to breathe", "gasping", "cannot speak",
        "saans nahi le", "saans bilkul", "saans ukhad", "saans atak", "saans phool",
        "pasli chal", "chest indrawing", "choking", "gala atak", "साँस नहीं ले", "साँस लेने में दिक्कत",
        "saans lene mein dikkat", "saans chadh", "moochu", "swasa", "shash nite", "shash ",
        "shash koshto", "koshto hochhe", "shnai shnai", "oopiri", "dama lag",
    ),
    "kw_altered_sens": (
        "unconscious", "not responding", "unresponsive", "behosh", "hosh nahi", "hosh mein nahi",
        "confused", "confusion", "behki", "pehchaan nahi", "recognis", "drowsy", "sust",
        "utha nahi", "not waking", "disoriented", "बेहोश", "होश नहीं", "jaan nahi",
        "blackout", "blacked out", "blacked ouut", "gurthu pattatledu",
    ),
    "kw_seizure": (
        "fits", "jhatke", "jhatka", "convuls", "seizure", "mirgi", "daura", "akdan",
        "dant bheench", "jhag", "झटके", "मिर्गी", "दौरा",
    ),
    "kw_severe_bleed": (
        "vomiting blood", "blood in vomit", "khoon ki ulti", "khoon ulti", "black stool",
        "tarry stool", "kaali tatti", "kaala mal", "coughing blood", "khoon ki khansi",
        "khoon band nahi", "bleeding not stopping", "bleeding a lot", "lot of blood",
        "beh raha", "rokto bomi", "nak diye rokto", "khoon beh", "बहुत खून", "खून आया",
        "खाँसी के साथ बहुत खून", "ratham", "raktham", "raktam", "rakto", "rokto",
        "nraya ratham", "irumalla", "खून की उल्टी",
    ),
    "kw_preg_bleed": (
        "bleeding in pregnancy", "pregnancy mein bleeding", "garbh mein khoon", "after delivery",
        "spotting", "vaginal bleeding", "neeche se khoon", "delivery ke baad khoon",
        "प्रसव के बाद", "खून जा रहा", "गर्भ", "khoon jaa raha",
    ),
    "kw_eclampsia": (
        "blurred vision", "dhundhla", "aankhon ke aage andhera", "face swollen", "hand swollen",
        "chehra sooj", "haath sooj", "soojan", "upper abdomen", "pet ke upar", "sar dard", "headache",
    ),
    "kw_fetal_move": (
        "fetal movement", "baby movement", "baby not moving", "baccha hil", "bachcha nahi hil",
        "harkat kam", "movement kam", "movement band", "kick", "baal halat nahi", "halat nahi",
        "bmovement nahi", "kuzhandhai asaiyala", "asaiyala", "karpam", "garbhar",
        "norche na", "kadhaladam", "बच्चा हिल", "हरकत कम",
    ),
    "kw_poisoning": (
        "poison", "pesticide", "insecticide", "rat poison", "chuha maar", "zeher", "jahar",
        "keede maarne", "keetnashak", "kerosene", "mitti ka tel", "overdose", "goliyan kha",
        "sleeping pill", "neend ki goli", "phenyl", "harpic", "spraying", "spray karte",
        "frothing", "jhag", "ज़हर", "कीटनाशक",
    ),
    "kw_snakebite": ("snake", "saanp", "saap", "paamu", "paambu", "shaap", "krait", "viper", "cobra", "साँप"),
    "kw_scorpion": ("scorpion", "bichhu", "bichhoo", "vinchu", "बिच्छू"),
    "kw_dehydration": (
        "sunken eyes", "aankhen andar", "aankhen thodi andar", "unable to drink", "pee nahi pa",
        "paani nahi pi", "skin pinch", "bahut pyaas", "very thirsty", "peshab bahut kam",
        "little urine", "no urine", "peshab band", "dehydrat", "watery stool", "patle dast", "dast",
    ),
    "kw_child_danger": (
        "unable to drink", "not feeding", "doodh nahi pi", "breastfeed", "vomiting everything",
        "sab ulti", "ulti", "vomit", "lethargic", "sust", "behosh", "jhatke", "fits",
    ),
    "kw_sepsis": (
        "cold limb", "thande haath", "haath pair thande", "cold clammy", "clammy",
        "peshab bahut kam", "little urine", "no urine", "confused", "chemo",
    ),
    "kw_meningitis": (
        "neck stiff", "stiff neck", "gardan akad", "gardan nahi mud", "gardan dard",
        "meningit", "photophobia", "roshni se", "gurthu pattatledu",
    ),
    "kw_dengue_warn": (
        "dengue", "platelet", "pet dard", "abdominal pain", "stomach pain", "belly pain",
        "persistent vomit", "bar bar ulti", "bleeding gum", "bleeding from gum", "gums",
        "masoodon se khoon", "nose bleed", "nakseer", "black stool", "restless", "bechain",
        "giddiness", "chakkar", "head spinning", "laal daane", "rash",
    ),
    "kw_suicidal": (
        "suicide", "suicidal", "end life", "ending life", "kill myself", "harm myself",
        "marne ka", "marne ke", "mar jaana", "jeena nahi", "zinda nahi", "not want to live",
        "khudkushi", "aatmahatya", "quarrel", "jhagda", "मरने", "आत्महत्या",
    ),
    "kw_psychosis": (
        "violent", "agitated", "maar peet", "tod phod", "attack", "danger to others",
        "chillana", "shouting", "hallucinat", "baandh", "pagal",
    ),
    "kw_trauma_major": (
        "accident", "rta", "truck", "bus", "thrown off", "fell from roof", "fell from tree",
        "chhat se gir", "ped se gir", "first floor", "height", "head injury", "sar mein chot",
        "sar phat", "blackout", "many places", "cannot get up", "uth nahi pa",
    ),
    "kw_anaphylaxis": (
        "anaphylax", "allerg", "lips swollen", "hont sooj", "hont aur", "tongue swollen",
        "face swollen", "throat closing", "gala band", "bee sting", "madhumakhi", "ptt uchhli",
    ),
    "kw_dka": (
        "high sugar", "sugar bahut", "sugar vadhli", "sugar ekkuva", "ketone", "dka",
        "deep fast", "tez saans", "fruity",
    ),
    "kw_hypoglycaemia": (
        "low sugar", "sugar kam", "hypoglyc", "sweating", "paseena", "shaking", "kaanp",
        "odd behaviour", "ajeeb",
    ),
    "kw_heat_stroke": ("heat stroke", "loo lag", "dhoop", "heat exposure", "garmi mein", "very hot"),
    "kw_acute_abdomen": (
        "hard belly", "pet kadak", "distended", "pet phool", "no stool", "no gas",
        "latrine nahi", "hernia", "stuck", "missed period", "mahina ruka", "one-sided",
        "peshab ruk gaya", "urine retention", "vayiru veengi", "kallu maadhiri",
    ),
    "kw_thunderclap": (
        "worst headache", "worst ever", "sar phat", "head exploding", "thunderclap",
        "achanak bahut tez", "sabse tez sar dard",
    ),
    "kw_testicular": ("testic", "scrot", "andkosh", "gote", "testis"),
    "kw_eye_emerg": (
        "chuna", "lime", "chemical", "acid", "tezaab", "loss of vision", "dikhna band",
        "roshni chali", "sudden blind", "achanak dikhna",
    ),
    "kw_burns_major": (
        "burnt", "burn", "jal gay", "aag", "fire", "acid burn", "boiling", "electrocution",
    ),
    # --- Fever / duration / resource / dept cues ---
    "kw_fever": (
        "fever", "bukhar", "bukhaar", "hararat", "taap", "jwar", "kaichal", "jvaram",
        "body hot", "temperature", "बुखार", "ताप", "shivering", "chills", "thand lag",
        "103", "104", "102", "101",
    ),
    "kw_fever_2_7d": ("2 din", "3 din", "4 din", "5 din", "6 din", "7 din", "2 day", "3 day", "4 day", "5 day", "6 day", "7 day", "x3d", "x4d", "x5d"),
    "kw_chronic_2w": ("2 week", "3 week", "4 week", "2 hafte", "3 hafte", "4 hafte", "month", "mahin", "vaaraala", "15 din", "20 din", "months"),
    "kw_cough_resp": ("cough", "khansi", "khaansi", "balgam", "sputum", "खाँसी", "wheez", "asthma", "inhaler", "tb"),
    "kw_urine": ("urine", "peshab", "micturition", "burning", "jalan", "laghavila", "uti"),
    "kw_gi_mild": ("acidity", "gas", "constipation", "kabz", "ulcer", "indigestion"),
    "kw_surgery": (
        "cut", "kat gaya", "कट गया", "wound", "ghaav", "boil", "phoda", "phunsi", "phora",
        "mawaad", "pus", "dog", "kutta", "kutte", "kukka", "piles", "bawaseer", "hernia",
        "stone", "pathri", "appendi", "gall", "lump", "gath", "cellulitis", "diabetic foot",
    ),
    "kw_ortho": (
        "back pain", "kamar", "knee", "ghutn", "घुटनों", "sprain", "moch", "fracture",
        "haddi", "ankle", "takhne", "wrist", "kalai", "kalaai", "shoulder", "kandha",
        "neck", "gardan", "fall", "gir gay", "girne", "swollen", "sooj",
    ),
    "kw_ent": ("ear", "kaan", "throat", "gala", "gale", "tonsil", "nose", "naak", "nak ", "sore throat", "wax"),
    "kw_eye": ("eye", "aankh", "आँख", "vision", "chashma", "glasses", "spectacles", "cataract", "motiyabind", "dikh", "keechad", "red eye"),
    "kw_derm": ("itch", "khujli", "ringworm", "daad", "rash", "pimple", "daag", "दाग", "skin", "scabies", "eczema", "ptt", "safed"),
    "kw_dental": ("tooth", "daant", "daadh", "gum", "masood", "pannu", "pal vali", "wisdom", "daat"),
    "kw_psych": ("sleep", "neend", "tension", "udaas", "sad", "anxiety", "ghabrahat", "alcohol", "daru", "sharab"),
    "kw_obgyn": ("pregnan", "pet se", "garbh", "period", "mahina", "mahwari", "white discharge", "safed paani", "anc", "pedu", "vaginal"),
    "kw_refill_nonurg": (
        "refill", "dawai lene", "dawai khatam", "tablets over", "certificate", "fitness",
        "report", "checkup", "check up", "jaanch", "chashma", "glasses", "cold", "zukaam",
        "sardi", "sneezing", "chheenk", "routine", "follow up", "follow-up",
    ),
    "kw_over_dramatic": ("jaan nikal", "unbearable", "emergency", "serious", "jaldi dekh", "please see fast", "mar raha"),
    "kw_under_report": ("thoda sa", "halka", "bas ", "koi badi baat nahi", "mamuli", "minor", "sirf", "chhota"),
}


def normalize_clinical_text(text: Any) -> str:
    """Normalize noisy multilingual/SMS clinical text without erasing signal."""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    s = str(text).strip()
    if not s or s.lower() == "nan":
        return ""
    # Collapse extreme character repetitions like 'kooo' -> 'koo', 'meinnn' -> 'meinn'
    s = _REPEAT_CHAR_RE.sub(r"\1\1", s)
    s = _MULTI_SPACE_RE.sub(" ", s)
    return s


def _has_any(text_low: str, patterns: Sequence[str]) -> int:
    return int(any(p in text_low for p in patterns))


def _parse_arrival_features(arrival_ts: str) -> Tuple[float, float, int, int]:
    """Extract (hour_float, day_of_week, is_sunday_or_holiday, is_monday) safely."""
    if not arrival_ts:
        return 10.0, 2.0, 0, 0
    try:
        dt = datetime.fromisoformat(arrival_ts[:19])
        hour_f = dt.hour + dt.minute / 60.0
        dow = float(dt.weekday())  # 0=Mon, 6=Sun
        date_str = dt.strftime("%Y-%m-%d")
        is_sun_hol = int(dt.weekday() == 6 or date_str in HOLIDAY_DATES)
        is_mon = int(dt.weekday() == 0)
        return hour_f, dow, is_sun_hol, is_mon
    except ValueError:
        return 10.0, 2.0, 0, 0


def _pals_hypotension_limit(age: float) -> float:
    if age >= 10.0:
        return 80.0
    if age < (1.0 / 12.0):
        return 60.0
    if age < 1.0:
        return 70.0
    return 70.0 + 2.0 * int(math.floor(age))


def _age_danger_hr_limit(age: float) -> float:
    if age < 0.25:
        return 180.0
    if age < 3.0:
        return 160.0
    if age < 8.0:
        return 140.0
    if age < 16.0:
        return 120.0
    return 131.0


def extract_structured_row(rec: Mapping[str, Any]) -> Dict[str, float]:
    """Extract deterministic numeric, clinical ratio, history, and lexicon features for 1 visit."""
    esc = evaluate_escalation(rec)
    cv = esc.cleaned_vitals
    assert cv is not None

    age = cv.age_years_exact
    sex = str(rec.get("sex") or "").strip().upper()
    preg = cv.pregnant.strip().upper()
    arr = str(rec.get("arrival_mode") or "").strip().lower()
    arr_ts = str(rec.get("arrival_ts") or "").strip()

    cc_raw = str(rec.get("chief_complaint") or "") if rec.get("chief_complaint") is not None else ""
    if cc_raw.lower() == "nan":
        cc_raw = ""
    cc_norm = normalize_clinical_text(cc_raw)
    cc_low = cc_norm.lower()

    cond_low = normalize_clinical_text(rec.get("known_conditions")).lower()
    med_low = normalize_clinical_text(rec.get("current_medications")).lower()
    combined_hx = f"{cond_low} ; {med_low}".strip()

    feats: Dict[str, float] = {}

    # 1. Cleaned vitals + missingness / corruption flags
    sbp = cv.sbp
    dbp = cv.dbp
    hr = cv.hr
    temp = cv.temp_c
    spo2 = cv.spo2

    feats["sbp"] = sbp if sbp is not None else -1.0
    feats["dbp"] = dbp if dbp is not None else -1.0
    feats["hr"] = hr if hr is not None else -1.0
    feats["temp_c"] = temp if temp is not None else -1.0
    feats["spo2"] = spo2 if spo2 is not None else -1.0

    feats["n_usable_vitals"] = float(cv.n_usable_vitals)
    feats["n_usable_vitals_sbp"] = float(cv.n_usable_vitals_sbp)
    feats["bp_missing"] = float(cv.bp_pair_missing)
    feats["sbp_missing"] = float(cv.sbp_missing)
    feats["hr_missing"] = float(cv.hr_missing)
    feats["temp_missing"] = float(cv.temp_missing)
    feats["spo2_missing"] = float(cv.spo2_missing)
    feats["pediatric_bp_expected_missing"] = float(cv.pediatric_bp_expected_missing)

    feats["was_bp_swapped"] = float(cv.bp_swapped)
    feats["was_bp_zero_or_invalid"] = float(cv.bp_zero_or_invalid)
    feats["was_hr_invalid"] = float(cv.hr_out_of_range)
    feats["was_temp_f"] = float(cv.temp_converted_from_f)
    feats["was_temp_invalid"] = float(cv.temp_out_of_range)
    feats["was_spo2_invalid"] = float(cv.spo2_out_of_range)

    # Clinical ratios & danger margins (NaN-safe sentinel -1 or 0 when missing)
    feats["shock_index"] = (hr / sbp) if (hr is not None and sbp is not None and sbp > 0) else -1.0
    feats["pulse_pressure"] = (sbp - dbp) if (sbp is not None and dbp is not None) else -1.0
    feats["map_mmhg"] = (dbp + (sbp - dbp) / 3.0) if (sbp is not None and dbp is not None) else -1.0
    hr_limit = _age_danger_hr_limit(age)
    feats["age_hr_ratio"] = (hr / hr_limit) if hr is not None else -1.0
    pals_limit = _pals_hypotension_limit(age)
    feats["age_sbp_margin"] = (sbp - pals_limit) if sbp is not None else 999.0
    feats["temp_delta"] = (temp - 37.0) if temp is not None else 0.0
    feats["temp_ge_38"] = float(temp is not None and temp >= 38.0)
    feats["temp_ge_39_1"] = float(temp is not None and temp >= 39.1)
    feats["temp_ge_40"] = float(temp is not None and temp >= 40.0)
    feats["spo2_deficit"] = (100.0 - spo2) if spo2 is not None else -1.0

    # Section 8 escalation features
    feats["esc_forced_l1"] = float(esc.forced_level == 1)
    feats["esc_forced_l2"] = float(esc.forced_level == 2)
    feats["esc_forced_any"] = float(esc.forced_level is not None)
    feats["esc_amber"] = float(esc.amber_floor_level == 3)
    feats["esc_n_crit_rules"] = float(len(esc.triggered_rules))
    feats["esc_n_amber_rules"] = float(len(esc.amber_rules))

    # 2. Demographics, arrival & temporal
    feats["age_exact_years"] = age
    feats["is_infant_under_3m"] = float(age < 0.25)
    feats["is_child_under_2"] = float(age < 2.0)
    feats["is_child_under_5"] = float(age < 5.0)
    feats["is_child_under_12"] = float(age < 12.0)
    feats["is_teen_12_15"] = float(12.0 <= age < 16.0)
    feats["is_elderly_60plus"] = float(age >= 60.0)

    feats["sex_M"] = float(sex == "M")
    feats["sex_F"] = float(sex == "F")
    feats["sex_Other"] = float(sex not in {"M", "F"})
    feats["preg_Y"] = float(preg == "Y")
    feats["preg_N"] = float(preg == "N")
    feats["preg_unknown"] = float(preg == "UNKNOWN")

    feats["arr_walkin"] = float(arr == "walk-in")
    feats["arr_family"] = float("family" in arr)
    feats["arr_ambulance"] = float("ambulance" in arr)

    hour_f, dow, is_sun_hol, is_mon = _parse_arrival_features(arr_ts)
    feats["hour_of_day"] = hour_f
    feats["day_of_week"] = dow
    feats["is_sunday_or_holiday"] = float(is_sun_hol)
    feats["is_monday"] = float(is_mon)

    # 3. Known conditions & medications
    for k, pats in COND_PATTERNS.items():
        feats[k] = float(_has_any(cond_low, pats))
    for k, pats in MED_PATTERNS.items():
        feats[k] = float(_has_any(med_low, pats))

    is_diabetic = bool(feats["cond_diabetes"] or feats["med_insulin"] or feats["med_oral_dm"])
    is_htn = bool(feats["cond_htn"] or feats["med_anti_htn"] or feats["med_beta_blocker"])
    is_heart = bool(feats["cond_heart"] or feats["med_antiplatelet"])
    is_chemo = bool(feats["cond_cancer_chemo"] or feats["med_chemo"])
    on_beta_blocker = bool(feats["med_beta_blocker"])
    feats["hx_is_diabetic"] = float(is_diabetic)
    feats["hx_is_htn"] = float(is_htn)
    feats["hx_is_heart"] = float(is_heart)
    feats["hx_is_chemo"] = float(is_chemo)

    # 4. Text shape & unassessable features
    n_chars = len(cc_raw.strip())
    words = _WORD_RE.findall(cc_low)
    n_words = len(words)
    n_alpha = sum(c.isalpha() for c in cc_raw)
    n_upper = sum(c.isupper() for c in cc_raw)
    n_excl = cc_raw.count("!")
    has_dev = 1.0 if _DEVANAGARI_RE.search(cc_raw) else 0.0
    n_non_ascii = len(_NON_ASCII_RE.findall(cc_raw))

    feats["cc_len"] = float(n_chars)
    feats["cc_words"] = float(n_words)
    feats["cc_upper_ratio"] = (n_upper / max(1, n_alpha))
    feats["cc_exclamations"] = float(n_excl)
    feats["cc_has_devanagari"] = has_dev
    feats["cc_non_ascii_count"] = float(n_non_ascii)
    feats["cc_is_empty"] = float(n_chars == 0)
    feats["cc_is_uninformative_exact"] = float(cc_low in UNINFORMATIVE_EXACT)
    feats["cc_very_short_no_alpha"] = float(n_alpha <= 2)
    feats["cond_is_blank"] = float(cond_low in {"", "nil", "none", "na", "n/a", "0", "-", "no", "no known illness", "koi nahi", "nothing"})
    feats["med_is_blank"] = float(med_low in {"", "nil", "none", "na", "n/a", "0", "-", "no", "no medicine", "koi dawai nahi", "nothing", "don't know name"})

    # 5. Multilingual lexicon features
    lex_hits: Dict[str, int] = {}
    any_rf_lex = 0
    for k, pats in LEXICON_PATTERNS.items():
        hit = _has_any(cc_low, pats)
        lex_hits[k] = hit
        feats[k] = float(hit)
        if k.startswith("kw_") and k not in {
            "kw_fever", "kw_fever_2_7d", "kw_chronic_2w", "kw_cough_resp",
            "kw_urine", "kw_gi_mild", "kw_surgery", "kw_ortho", "kw_ent",
            "kw_eye", "kw_derm", "kw_dental", "kw_psych", "kw_obgyn",
            "kw_refill_nonurg", "kw_over_dramatic", "kw_under_report",
            "kw_cardiac_equiv",
        }:
            any_rf_lex += hit

    feats["lex_n_rf_groups"] = float(any_rf_lex)

    # Likely clinical content presence (for Section 7 unassessable detection)
    has_clinical_lex = any(v == 1 for k, v in lex_hits.items() if k != "kw_under_report")
    feats["cc_has_clinical_lex"] = float(has_clinical_lex)
    feats["unassess_rule_strict"] = float(
        (feats["cc_is_uninformative_exact"] > 0 or feats["cc_very_short_no_alpha"] > 0)
        and cv.n_usable_vitals <= 1
    )
    feats["unassess_rule_broad"] = float(
        (not has_clinical_lex) and (n_words <= 4) and (cv.n_usable_vitals <= 1)
    )

    # 6. High-value clinical & medication-vital masking interaction features
    has_fever_signal = bool((temp is not None and temp >= 38.0) or lex_hits["kw_fever"])
    has_chest_or_sob = bool(lex_hits["kw_chest_pain"] or lex_hits["kw_resp_distress"] or ("saans" in cc_low) or ("breath" in cc_low))

    feats["ix_elderly_or_dm_gas_ghabrahat"] = float(
        (age >= 55.0 or is_diabetic or is_heart) and bool(lex_hits["kw_cardiac_equiv"])
    )
    feats["ix_dm_meds_sweat_drowsy"] = float(
        is_diabetic and (bool(lex_hits["kw_hypoglycaemia"]) or bool(lex_hits["kw_altered_sens"]) or bool(lex_hits["kw_dka"]))
    )
    feats["ix_chemo_any_fever"] = float(is_chemo and has_fever_signal)
    feats["ix_beta_blocker_masked_hr"] = float(
        on_beta_blocker and (hr is not None and 50.0 <= hr <= 105.0) and (has_chest_or_sob or lex_hits["kw_cardiac_equiv"])
    )
    feats["ix_preg_eclampsia_or_bleed"] = float(
        (preg == "Y") and bool(lex_hits["kw_preg_bleed"] or lex_hits["kw_eclampsia"] or lex_hits["kw_fetal_move"])
    )
    dengue_excluding_source = (
        bool(lex_hits["kw_urine"])
        or ("loose motion" in cc_low or "dast" in cc_low or "diarrh" in cc_low or "patle" in cc_low)
        or ("white discharge" in cc_low or "safed paani" in cc_low or "vaginal" in cc_low)
        or ("jaundice" in cc_low or "peeliya" in cc_low or "piliya" in cc_low)
        or ("right lower" in cc_low or "appendi" in cc_low)
    )
    feats["ix_fever_2_7d_dengue_warn"] = float(
        has_fever_signal
        and bool(lex_hits["kw_fever_2_7d"] or "dengue" in cc_low or (temp is not None and temp >= 38.0))
        and bool(lex_hits["kw_dengue_warn"])
        and not dengue_excluding_source
    )
    feats["ix_reduced_fetal_movement"] = float(
        bool(lex_hits["kw_fetal_move"])
        and (preg == "Y" or any(t in cc_low for t in ("garbh", "karpam", "pregnan", "mahin", "maasam", "गर्भ")))
    )
    feats["ix_preg_bleeding_cue"] = float(
        (preg == "Y" or any(t in cc_low for t in ("pregnan", "garbh", "प्रसव", "गर्भ", "delivery", "mahine ki")))
        and any(t in cc_low for t in ("bleed", "khoon", "खून", "ratham", "rokto", "spotting"))
    )
    feats["ix_vague_vulnerable_vitals"] = float(
        (feats["cc_is_uninformative_exact"] > 0 or n_words <= 3)
        and (cv.n_usable_vitals >= 2)
        and (age >= 60.0 or age < 0.25 or is_chemo or is_diabetic)
        and ((temp is not None and temp >= 38.0) or (hr is not None and hr >= 110.0) or (spo2 is not None and spo2 <= 94.0))
    )
    feats["ix_child_lt5_danger"] = float((age < 5.0) and bool(lex_hits["kw_child_danger"]))
    feats["ix_infant_lt3m_fever"] = float((age < 0.25) and has_fever_signal)
    feats["ix_child_lt12_medical"] = float(
        (age < 12.0)
        and not bool(
            lex_hits["kw_eye"] or lex_hits["kw_ent"] or lex_hits["kw_dental"]
            or lex_hits["kw_derm"] or lex_hits["kw_ortho"] or lex_hits["kw_surgery"]
        )
    )
    feats["ix_poison_with_suicidal_intent"] = float(bool(lex_hits["kw_poisoning"]) and bool(lex_hits["kw_suicidal"]))

    return feats


def extract_structured_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized extraction of structured features across an intake DataFrame."""
    rows = [extract_structured_row(rec) for rec in df.to_dict(orient="records")]
    return pd.DataFrame(rows, index=df.index).astype(np.float32)


def build_text_series(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Return normalized text Series for (chief_complaint, known_conditions, current_medications)."""
    cc = df["chief_complaint"].fillna("").map(normalize_clinical_text)
    cond = df["known_conditions"].fillna("").map(normalize_clinical_text)
    med = df["current_medications"].fillna("").map(normalize_clinical_text)
    return cc, cond, med
