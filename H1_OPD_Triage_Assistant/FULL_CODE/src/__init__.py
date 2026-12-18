"""TriageGuard core package for ZENITH '26 Track HC-01 (H1 OPD Triage Assistant)."""

from .escalation_rules import (
    EscalationResult,
    TriggeredRule,
    check_critical_escalation,
    evaluate_escalation,
)
from .io_adapters import (
    BatchCSVAdapter,
    HardwareSensorAdapter,
    PatientIntakeSource,
    SimulatedStreamAdapter,
    normalize_intake_record,
)
from .vitals_cleaner import (
    CleanedVitals,
    clean_vitals_df,
    clean_vitals_record,
    compute_age_years,
)

__all__ = [
    "BatchCSVAdapter",
    "CleanedVitals",
    "EscalationResult",
    "HardwareSensorAdapter",
    "PatientIntakeSource",
    "SimulatedStreamAdapter",
    "TriggeredRule",
    "check_critical_escalation",
    "clean_vitals_df",
    "clean_vitals_record",
    "compute_age_years",
    "evaluate_escalation",
    "normalize_intake_record",
]
