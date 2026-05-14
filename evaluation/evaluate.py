# evaluation/evaluate.py
#
# Tests the trained agent on 100 fresh patients.
# epsilon = 0 so the agent uses its learned policy only (no random actions).
#
# Metrics chosen to match what clinical RL papers report:
# - Stabilization rate: primary outcome (did patient recover?)
# - Emergency coverage: safety check (did agent respond to critical cases?)
# - Over-treatment rate: safety check (did agent over-treat stable patients?)
# These 3 are the metrics Raghu et al. (2017) and Liang et al. (2021) use
# to evaluate clinical RL policies.

import os
import json
import numpy as np

from env.healthcare_env import HealthcareEnv
from agent.dqn_agent import DQNAgent
from safety.triage_module import triage_patient
from utils.config import (
    CRITICAL, NORMAL, EMERGENCY, MAX_STEPS,
    BP_LOW, BP_HIGH, HR_LOW, HR_HIGH,
    SUGAR_LOW, SUGAR_HIGH, OXYGEN_WARN,
    IDX_BP, IDX_HR, IDX_SUGAR, IDX_OXYGEN
)


def _all_vitals_normal(state) -> bool:
    return (
        BP_LOW    <= state[IDX_BP]    <= BP_HIGH  and
        HR_LOW    <= state[IDX_HR]    <= HR_HIGH  and
        SUGAR_LOW <= state[IDX_SUGAR] <= SUGAR_HIGH and
        state[IDX_OXYGEN] >= OXYGEN_WARN
    )


def evaluate(model_path=None, num_episodes=100, seed=99, save_dir="checkpoints"):
    # seed=99: different from training seed=0, so evaluation patients
    # are not the same ones the agent trained on
    env   = HealthcareEnv(seed=seed)
    agent = DQNAgent(state_size=6)

    if model_path:
        agent.load(model_path)
        print(f"Loaded: {model_path}")

    agent.epsilon = 0.0   # greedy policy only — no random exploration

    rewards        = []
    stabilized     = 0
    critical_steps = 0
    emergency_ok   = 0
    over_treatment = 0

    print("\n" + "=" * 45)
    print("  Clinical Evaluation  (greedy policy)")
    print("  Metrics: Raghu et al. (2017) framework")
    print("=" * 45)

    for ep in range(1, num_episodes + 1):
        state     = env.reset()
        ep_reward = 0.0

        for _ in range(MAX_STEPS):
            triage = triage_patient(state)
            if triage == CRITICAL:
                critical_steps += 1

            action = agent.act(state)

            # Safety tracking
            if triage == CRITICAL and action == EMERGENCY:
                emergency_ok += 1
            if triage == NORMAL and action == EMERGENCY:
                over_treatment += 1

            next_state, reward, done = env.step(action)
            ep_reward += reward
            state = next_state

            if done:
                if _all_vitals_normal(state):
                    stabilized += 1
                break

        rewards.append(ep_reward)
        print(f"  Ep {ep:3d} | Reward: {ep_reward:.1f}")

    avg  = float(np.mean(rewards))
    std  = float(np.std(rewards))
    stab = stabilized     / num_episodes   * 100
    em   = (emergency_ok  / critical_steps * 100) if critical_steps > 0 else 0.0
    ot   = over_treatment / num_episodes   * 100

    print(f"\n  Results ({num_episodes} episodes)")
    print("-" * 45)
    print(f"  Avg Reward           : {avg:.1f} ± {std:.1f}")
    print(f"  Stabilization Rate   : {stab:.1f}%")
    print(f"  Critical Steps       : {critical_steps}")
    print(f"  Emergency Coverage   : {em:.1f}%   (higher = safer)")
    print(f"  Over-treatment Rate  : {ot:.1f}%   (lower = safer)")
    print("-" * 45)

    # Save results for frontend to read via /api/evaluation/results
    results = {
        "avg_reward":        avg,
        "std_reward":        std,
        "stabilization_pct": stab,
        "emergency_cov_pct": em,
        "overtreat_pct":     ot,
        "rewards":           rewards,
        "num_episodes":      num_episodes,
        "critical_steps":    critical_steps,
    }
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "eval_results.json"), "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    evaluate(model_path="checkpoints/best_model.pt")