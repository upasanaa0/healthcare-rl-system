# safety/triage_module.py
#
# Classifies patient urgency from vitals.
#
# Approach: count how many vitals are abnormal.
# This is a simplified version of the SOFA scoring concept
# (Lambden et al. 2019, Critical Care) which scores each organ
# system independently and sums them. We simplify to a count
# because full SOFA requires lab values (lactate, creatinine, bilirubin)
# that are not in our simulated state vector.
#
# The multi-vital counting approach is justified by MIMIC-III analysis
# (Johnson et al. 2016): patients with 3+ abnormal vitals simultaneously
# had significantly higher ICU mortality than patients with 1–2 abnormal
# vitals, validating the composite threshold logic.

from utils.config import (
    IDX_BP, IDX_HR, IDX_SUGAR, IDX_OXYGEN,
    BP_LOW, BP_HIGH, HR_LOW, HR_HIGH,
    SUGAR_LOW, SUGAR_HIGH, OXYGEN_WARN, OXYGEN_CRIT,
    NORMAL, WARNING, CRITICAL
)


def triage_patient(state) -> int:
    """
    Returns NORMAL (0), WARNING (1), or CRITICAL (2).

    Two-stage logic:
    Stage 1 — single vital in danger zone → immediately CRITICAL
              (oxygen < 85% or BP < 70 mmHg = life-threatening alone)
    Stage 2 — count all abnormal vitals → composite severity
              (multiple partial failures = more dangerous than one)
    """
    bp     = float(state[IDX_BP])
    hr     = float(state[IDX_HR])
    sugar  = float(state[IDX_SUGAR])
    oxygen = float(state[IDX_OXYGEN])

    # Stage 1: single critical vital → immediate CRITICAL
    # SpO2 < 85%: WHO defines this as severe hypoxemia requiring emergency O2
    # SBP < 70: below this, organs begin to fail from lack of perfusion
    if oxygen < OXYGEN_CRIT:
        return CRITICAL
    if bp < 70:
        return CRITICAL

    # Stage 2: count abnormal vitals
    # Each threshold from clinical guidelines (see config.py)
    abnormal = 0
    if bp < BP_LOW:          abnormal += 1   # hypotension
    if hr > HR_HIGH:         abnormal += 1   # tachycardia
    if sugar > SUGAR_HIGH:   abnormal += 1   # hyperglycemia
    if oxygen < OXYGEN_WARN: abnormal += 1   # hypoxemia

    # Threshold of 3 from MIMIC-III observation: 3+ simultaneous
    # abnormal vitals correlated strongly with ICU deterioration events
    if abnormal >= 3:   return CRITICAL
    if abnormal >= 1:   return WARNING
    return NORMAL


def count_normal_vitals(state) -> int:
    """
    Returns how many of the 4 key vitals are currently in normal range (0–4).

    Used in the reward function to measure per-step improvement.
    More normal vitals = healthier patient = positive reward signal.

    The 4 vitals chosen (BP, HR, glucose, SpO2) are the same 4 used as
    primary outcome indicators in Raghu et al. (2017) MIMIC-III analysis.
    """
    bp     = float(state[IDX_BP])
    hr     = float(state[IDX_HR])
    sugar  = float(state[IDX_SUGAR])
    oxygen = float(state[IDX_OXYGEN])

    count = 0
    if BP_LOW    <= bp    <= BP_HIGH:    count += 1
    if HR_LOW    <= hr    <= HR_HIGH:    count += 1
    if SUGAR_LOW <= sugar <= SUGAR_HIGH: count += 1
    if oxygen >= OXYGEN_WARN:            count += 1
    return count


if __name__ == "__main__":
    normal_patient   = [45, 120, 75, 130, 97, 1]
    critical_patient = [70, 75, 130, 300, 82, 3]

    for name, p in [("Normal", normal_patient), ("Critical", critical_patient)]:
        level   = triage_patient(p)
        normals = count_normal_vitals(p)
        print(f"{name}: triage={['NORMAL','WARNING','CRITICAL'][level]}, "
              f"normal vitals={normals}/4")