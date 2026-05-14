# explainability/explanation_engine.py
#
# Generates plain-English explanations for treatment decisions.
#
# Why this matters: clinical AI requires transparency.
# A physician cannot accept "the model said so" as justification.
# Every recommendation needs to be traceable to specific vital signs.
# This is emphasized in SAI-DQN (Wang et al. 2024) and in
# FDA guidance on AI/ML-based software as medical device (2021).

from utils.config import (
    NO_TREATMENT, LOW_DOSE, MEDIUM_DOSE, HIGH_DOSE, EMERGENCY,
    BP_LOW, BP_HIGH, HR_LOW, HR_HIGH,
    SUGAR_LOW, SUGAR_HIGH, SUGAR_TARGET,
    OXYGEN_WARN, OXYGEN_CRIT,
    IDX_BP, IDX_HR, IDX_SUGAR, IDX_OXYGEN
)
from safety.triage_module import triage_patient, count_normal_vitals

ACTION_NAMES = {
    NO_TREATMENT: "No Treatment",
    LOW_DOSE    : "Low Dose",
    MEDIUM_DOSE : "Medium Dose",
    HIGH_DOSE   : "High Dose",
    EMERGENCY   : "Emergency Intervention",
}


def _list_abnormal_vitals(state) -> list:
    """
    Returns a human-readable list of which vitals are out of range
    and by how much. Thresholds from AHA/ADA guidelines (see config.py).
    """
    problems = []

    bp = float(state[IDX_BP])
    if bp < BP_LOW:
        problems.append(
            f"low blood pressure ({bp:.0f} mmHg — below safe minimum {BP_LOW})"
        )
    elif bp > BP_HIGH:
        problems.append(
            f"high blood pressure ({bp:.0f} mmHg — above {BP_HIGH})"
        )

    hr = float(state[IDX_HR])
    if hr < HR_LOW:
        problems.append(f"low heart rate ({hr:.0f} bpm — bradycardia)")
    elif hr > HR_HIGH:
        problems.append(f"elevated heart rate ({hr:.0f} bpm — tachycardia)")

    sugar = float(state[IDX_SUGAR])
    if sugar < SUGAR_LOW:
        problems.append(
            f"low blood sugar ({sugar:.0f} mg/dL — hypoglycemia risk)"
        )
    elif sugar > SUGAR_HIGH:
        problems.append(
            f"high blood sugar ({sugar:.0f} mg/dL — target is below {SUGAR_TARGET})"
        )

    oxygen = float(state[IDX_OXYGEN])
    if oxygen < OXYGEN_CRIT:
        problems.append(
            f"critically low oxygen ({oxygen:.0f}% — emergency threshold is {OXYGEN_CRIT}%)"
        )
    elif oxygen < OXYGEN_WARN:
        problems.append(
            f"low oxygen ({oxygen:.0f}% — normal is above {OXYGEN_WARN}%)"
        )

    return problems


def generate_explanation(state, action: int) -> str:
    """
    Explains why a treatment was chosen based on the patient's vitals.
    Pure rule-based — no neural network needed.
    Works as a clinical decision audit trail.
    """
    problems    = _list_abnormal_vitals(state)
    triage      = triage_patient(state)
    normals     = count_normal_vitals(state)
    triage_name = ["NORMAL", "WARNING", "CRITICAL"][triage]

    lines = [
        f"Treatment Decision : {ACTION_NAMES.get(action, 'Unknown')}",
        f"Triage Level       : {triage_name}",
        f"Normal Vitals      : {normals}/4",
        "",
    ]

    if problems:
        lines.append("Abnormal vitals:")
        for p in problems:
            lines.append(f"  • {p}")
    else:
        lines.append("All vitals are within normal clinical range.")
    lines.append("")

    # Action-specific clinical reasoning
    if action == EMERGENCY:
        cause = ", ".join(problems) if problems else "multiple critical vitals"
        lines.append(f"Emergency chosen because: {cause}.")
        lines.append(
            "Emergency protocol: IV fluids (raise BP), "
            "supplemental oxygen (raise SpO2), rate control (lower HR)."
        )

    elif action == HIGH_DOSE:
        lines.append(
            "High dose chosen: glucose is severely elevated or "
            "disease severity is high. Aggressive reduction needed "
            "to prevent further organ stress."
        )

    elif action == MEDIUM_DOSE:
        lines.append(
            "Medium dose chosen: glucose is moderately elevated. "
            f"Target is below {SUGAR_TARGET} mg/dL. "
            "Balanced reduction avoids hypoglycemia risk."
        )

    elif action == LOW_DOSE:
        lines.append(
            "Low dose chosen: mild abnormality only. "
            "Conservative approach to avoid over-correction."
        )

    elif action == NO_TREATMENT:
        lines.append(
            "No treatment: all key vitals are stable. "
            "Patient is under observation."
        )

    return "\n".join(lines)


if __name__ == "__main__":
    print("=== Stable patient ===")
    print(generate_explanation([45, 120, 75, 130, 97, 1], LOW_DOSE))

    print("\n=== Critical patient ===")
    print(generate_explanation([70, 75, 130, 300, 82, 3], EMERGENCY))

    print("\n=== Moderate patient ===")
    print(generate_explanation([55, 110, 95, 220, 93, 2], MEDIUM_DOSE))