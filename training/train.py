# training/train.py
#
# Main training loop.
# Runs 500 episodes, each representing one simulated patient.
# The agent observes vitals, takes actions, and learns from rewards.

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")    # saves plot to file — no Tkinter window (Windows fix)
import matplotlib.pyplot as plt

from env.healthcare_env import HealthcareEnv
from agent.dqn_agent import DQNAgent
from utils.config import MAX_EPISODES, MAX_STEPS, BATCH_SIZE


def moving_average(values, window=20):
    """Smooth noisy reward curve for visualization."""
    if len(values) < window:
        return values
    return np.convolve(values, np.ones(window) / window, mode="valid")


def train(save_dir="checkpoints"):
    os.makedirs(save_dir, exist_ok=True)

    # seed=0: reproducible training patients
    env   = HealthcareEnv(seed=0)
    agent = DQNAgent(state_size=6)

    all_rewards = []
    all_losses  = []
    best_reward = -np.inf

    print("=" * 50)
    print("  Healthcare RL — DQN Training")
    print("  Reward function based on:")
    print("  Raghu et al. (2017) + Huang et al. (2022)")
    print("=" * 50)

    for episode in range(1, MAX_EPISODES + 1):
        state        = env.reset()
        total_reward = 0.0
        ep_losses    = []

        for step in range(MAX_STEPS):
            # Agent picks action (random early on, learned policy later)
            action = agent.act(state)

            # Environment applies treatment and returns new vitals + reward
            next_state, reward, done = env.step(action)

            # Store experience in replay buffer
            agent.remember(state, action, reward, next_state, done)

            # Train from a random batch of past experiences
            loss = agent.replay(BATCH_SIZE)
            if loss is not None:
                ep_losses.append(loss)

            state         = next_state
            total_reward += reward

            if done:
                break

        # Reduce exploration after each episode
        agent.decay_epsilon()

        all_rewards.append(total_reward)
        avg_loss = np.mean(ep_losses) if ep_losses else 0.0
        all_losses.append(avg_loss)

        # Save best model
        if total_reward > best_reward:
            best_reward = total_reward
            agent.save(os.path.join(save_dir, "best_model.pt"))

        if episode % 50 == 0 or episode == 1:
            recent = np.mean(all_rewards[-20:])
            print(
                f"Ep {episode:4d}/{MAX_EPISODES} | "
                f"Reward: {total_reward:7.1f} | "
                f"Avg(20): {recent:7.1f} | "
                f"Loss: {avg_loss:.4f} | "
                f"ε: {agent.epsilon:.3f}"
            )

    agent.save(os.path.join(save_dir, "final_model.pt"))
    print(f"\nTraining complete. Best reward: {best_reward:.1f}")

    # Save log for frontend to read via /api/training/log
    log = {
        "rewards":     all_rewards,
        "losses":      all_losses,
        "best_reward": best_reward,
        "episodes":    MAX_EPISODES,
    }
    with open(os.path.join(save_dir, "training_log.json"), "w") as f:
        json.dump(log, f)

    _plot(all_rewards, all_losses, save_dir)
    return agent, all_rewards


def _plot(rewards, losses, save_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "Healthcare RL — DQN Training\n"
        "Reward: Raghu et al. (2017) ±15 terminal + Huang et al. (2022) vital bonuses",
        fontsize=11, fontweight="bold"
    )

    # Reward plot
    ax1.plot(rewards, alpha=0.2, color="steelblue")
    sm = moving_average(rewards)
    ax1.plot(range(len(rewards) - len(sm), len(rewards)),
             sm, color="steelblue", linewidth=2, label="20-ep average")
    ax1.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax1.set_title("Reward per Episode")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Total Reward")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Loss plot
    ax2.plot(losses, alpha=0.2, color="tomato")
    sl = moving_average(losses)
    ax2.plot(range(len(losses) - len(sl), len(losses)),
             sl, color="tomato", linewidth=2, label="20-ep average")
    ax2.set_title("Training Loss (MSE)")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "training_curve.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Plot saved: {path}")


if __name__ == "__main__":
    train()