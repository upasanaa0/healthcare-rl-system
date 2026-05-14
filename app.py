# app.py
#
# Flask REST API — connects the frontend dashboard to all Python modules.

import os, json, threading
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from utils.config import *
from safety.triage_module import triage_patient, count_normal_vitals
from env.healthcare_env import HealthcareEnv
from agent.dqn_agent import DQNAgent
from explainability.explanation_engine import generate_explanation, ACTION_NAMES

app = Flask(__name__, static_folder="frontend")
CORS(app)

# ── Global state ──────────────────────────────────────────────────────────────
# Use module-level variables, NOT app.config, because app.config is not
# reliable for storing mutable runtime state across requests in Flask.
_agent           = DQNAgent(state_size=6)
_env             = None          # active HealthcareEnv for the current episode
_episode_history = []
_training_log    = {}
_eval_results    = {}

MODEL_PATH = "checkpoints/best_model.pt"
TRAIN_LOG  = "checkpoints/training_log.json"
EVAL_PATH  = "checkpoints/eval_results.json"


def _try_load():
    """Load model weights and cached logs if they exist on disk."""
    global _training_log, _eval_results
    if os.path.exists(MODEL_PATH):
        try:
            _agent.load(MODEL_PATH)
            _agent.epsilon = 0.0   # greedy policy for demo
            print(f"  Model loaded: {MODEL_PATH}")
        except Exception as e:
            print(f"  Could not load model: {e}")
    if os.path.exists(TRAIN_LOG):
        with open(TRAIN_LOG) as f:
            _training_log = json.load(f)
    if os.path.exists(EVAL_PATH):
        with open(EVAL_PATH) as f:
            _eval_results = json.load(f)


_try_load()


# ── Helper ────────────────────────────────────────────────────────────────────
def _state_dict(state, action=None, reward=None, q_vals=None):
    """
    Convert a numpy state array into a JSON-serialisable dict.
    Includes triage label and normal-vital count so the frontend
    does not need to recompute them.
    """
    triage  = triage_patient(state)
    normals = count_normal_vitals(state)
    return {
        "age":          float(state[IDX_AGE]),
        "bp":           float(state[IDX_BP]),
        "hr":           float(state[IDX_HR]),
        "sugar":        float(state[IDX_SUGAR]),
        "oxygen":       float(state[IDX_OXYGEN]),
        "severity":     float(state[IDX_SEVERITY]),
        "triage":       int(triage),
        "triage_label": ["NORMAL", "WARNING", "CRITICAL"][triage],
        "normal_count": normals,
        # Always include these fields so frontend never gets undefined
        "action":       int(action) if action is not None else -1,
        "reward":       float(reward) if reward is not None else 0.0,
        "q_values":     q_vals if q_vals is not None else [],
    }


def _parse_explanation(text, action, state):
    """
    Convert the plain-text explanation string into a structured dict
    so the frontend can render it with colour-coded sections.
    """
    lines       = text.strip().split("\n")
    problems    = []
    reasoning   = ""
    action_name = ACTION_NAMES.get(action, "Unknown")
    triage      = triage_patient(state)
    normals     = count_normal_vitals(state)

    for line in lines:
        line = line.strip()
        if line.startswith("•"):
            problems.append(line[1:].strip())
        elif any(line.startswith(p) for p in [
            "Emergency chosen", "Emergency protocol",
            "High dose", "Medium dose", "Low dose", "No treatment"
        ]):
            reasoning += line + " "

    return {
        "action":       action_name,
        "triage":       ["NORMAL", "WARNING", "CRITICAL"][triage],
        "normal_count": normals,
        "problems":     problems,
        "reasoning":    reasoning.strip() or "Patient state assessed.",
    }


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("frontend", "index.html")


@app.route("/api/status")
def status():
    """Used by the frontend header to show model-ready status."""
    return jsonify({
        "model_ready": os.path.exists(MODEL_PATH),
        "trained":     os.path.exists(TRAIN_LOG),
        "evaluated":   os.path.exists(EVAL_PATH),
        "epsilon":     round(_agent.epsilon, 3),
        "env_ready":   _env is not None,   # tells frontend if a patient is loaded
    })


@app.route("/api/patient/new", methods=["POST"])
def new_patient():
    """Generate a new random patient and initialise a fresh episode."""
    global _env, _episode_history
    seed  = (request.json or {}).get("seed", None)
    _env  = HealthcareEnv(seed=seed)
    state = _env.reset()
    snap  = _state_dict(state)
    _episode_history = [snap]
    print(f"  New patient generated. Triage: {snap['triage_label']}")
    return jsonify({
        "state":   snap,
        "history": _episode_history,
    })


@app.route("/api/patient/custom", methods=["POST"])
def custom_patient():
    """
    Accept user-defined vitals and initialise an episode with them.

    Expected JSON body:
    {
        "age": 55, "bp": 145, "hr": 95,
        "sugar": 220, "oxygen": 88, "severity": 2
    }
    """
    global _env, _episode_history
    data = request.json or {}

    # Physiological bounds — wider than normal ranges
    bounds = {
        "age":      (18,  100),
        "bp":       (40,  250),
        "hr":       (20,  200),
        "sugar":    (30,  400),
        "oxygen":   (50,  100),
        "severity": (0,     3),
    }

    errors = []
    values = {}
    for field, (lo, hi) in bounds.items():
        raw = data.get(field)
        if raw is None:
            errors.append(f"Missing field: {field}")
            continue
        try:
            v = float(raw)
        except (ValueError, TypeError):
            errors.append(f"Invalid value for {field}: {raw}")
            continue
        if v < lo or v > hi:
            errors.append(f"{field} must be between {lo} and {hi}, got {v}")
            continue
        values[field] = v

    if errors:
        return jsonify({"error": "; ".join(errors)}), 400

    # Build state array in the correct index order (matches utils/config.py)
    state = np.array([
        values["age"],
        values["bp"],
        values["hr"],
        values["sugar"],
        values["oxygen"],
        values["severity"],
    ], dtype=np.float32)

    # Inject the custom state into a fresh environment
    _env = HealthcareEnv(seed=None)
    _env.state = state.copy()
    _env.prev_normal_count = count_normal_vitals(state)
    _env.history = [_env._snapshot(None, 0.0)]

    snap = _state_dict(state)
    _episode_history = [snap]
    print(f"  Custom patient loaded. Triage: {snap['triage_label']}")

    return jsonify({
        "state":   snap,
        "history": _episode_history,
        "message": "Custom patient loaded successfully.",
    })


@app.route("/api/patient/step", methods=["POST"])
def step():
    """
    Take one treatment step.
    If 'action' is in the request body → manual override.
    Otherwise the trained agent picks the action.
    Critical patients always receive EMERGENCY (enforced in env.step).
    """
    global _env, _episode_history

    # Guard: if no environment exists, return a clear error
    if _env is None:
        return jsonify({
            "error": "No active patient. Click 'New Patient' first."
        }), 400

    data   = request.json or {}
    manual = data.get("action", None)
    action = int(manual) if manual is not None else _agent.act(_env.state)

    # Get Q-values BEFORE stepping (reflects the decision being made)
    q_vals = _agent.get_q_values(_env.state)

    # Generate plain-text explanation, then parse into structured dict
    expl_text   = generate_explanation(_env.state, action)
    explanation = _parse_explanation(expl_text, action, _env.state)

    next_state, reward, done = _env.step(action)

    snap = _state_dict(next_state, action=action, reward=reward, q_vals=q_vals)
    snap["explanation"] = explanation
    _episode_history.append(snap)

    # If episode ended, clear the environment so the next click
    # gives a clear "load a patient first" message
    if done:
        _env = None

    return jsonify({
        "state":       snap,
        "done":        done,
        "explanation": explanation,
        "history":     _episode_history,
        "action_name": ACTION_NAMES.get(action, "Unknown"),
    })


@app.route("/api/patient/auto", methods=["POST"])
def auto_run():
    """
    Run a complete episode automatically using the trained agent.
    Returns the full trajectory so the frontend can display all steps at once.
    """
    global _env, _episode_history

    data           = request.json or {}
    seed           = data.get("seed", None)
    state_override = data.get("state", None)

    # Always create a fresh environment for auto-run
    _env = HealthcareEnv(seed=seed)
    if state_override:
        _env.state = np.array(state_override, dtype=np.float32)
        _env.prev_normal_count = count_normal_vitals(_env.state)
        _env.history = [_env._snapshot(None, 0.0)]
    else:
        _env.reset()

    state        = _env.state.copy()
    trajectory   = [_state_dict(state)]
    total_reward = 0.0

    for _ in range(MAX_STEPS):
        action    = _agent.act(state)
        q_vals    = _agent.get_q_values(state)
        expl_text = generate_explanation(state, action)
        expl      = _parse_explanation(expl_text, action, state)

        ns, r, done = _env.step(action)
        total_reward += r

        snap = _state_dict(ns, action=action, reward=r, q_vals=q_vals)
        snap["explanation"] = expl
        trajectory.append(snap)
        state = ns
        if done:
            break

    _episode_history = trajectory
    # After auto-run the episode is over; clear env
    _env = None

    final = trajectory[-1]
    return jsonify({
        "trajectory":   trajectory,
        "total_reward": total_reward,
        "steps":        len(trajectory) - 1,
        "outcome":      "stabilized" if final["triage"] == 0 else "critical",
    })


@app.route("/api/training/log")
def training_log():
    if not _training_log:
        return jsonify({"error": "No training log. Run: python -m training.train"}), 404
    return jsonify(_training_log)


@app.route("/api/evaluation/results")
def eval_results():
    """
    Keys returned match EXACTLY what the frontend reads:
      stabilization_pct, emergency_cov_pct, overtreat_pct, rewards
    """
    if not _eval_results:
        return jsonify({"error": "No evaluation results. Run: python -m evaluation.evaluate"}), 404
    return jsonify(_eval_results)


# ── Background training ────────────────────────────────────────────────────────
_training_status = {"running": False, "done": False, "error": None}

@app.route("/api/training/run", methods=["POST"])
def run_training():
    if _training_status["running"]:
        return jsonify({"error": "Training already running."}), 400

    def _train():
        _training_status.update({"running": True, "done": False, "error": None})
        try:
            from training.train import train
            train()
            _try_load()
            _training_status["done"] = True
        except Exception as e:
            _training_status["error"] = str(e)
        finally:
            _training_status["running"] = False

    threading.Thread(target=_train, daemon=True).start()
    return jsonify({"message": "Training started in background."})


@app.route("/api/training/status")
def training_status():
    return jsonify(_training_status)


# ── Background evaluation ──────────────────────────────────────────────────────
_eval_status = {"running": False, "done": False, "error": None}

@app.route("/api/evaluation/run", methods=["POST"])
def run_evaluation():
    if _eval_status["running"]:
        return jsonify({"error": "Evaluation already running."}), 400

    def _eval():
        _eval_status.update({"running": True, "done": False, "error": None})
        try:
            from evaluation.evaluate import evaluate
            evaluate(model_path=MODEL_PATH if os.path.exists(MODEL_PATH) else None)
            _try_load()
            _eval_status["done"] = True
        except Exception as e:
            _eval_status["error"] = str(e)
        finally:
            _eval_status["running"] = False

    threading.Thread(target=_eval, daemon=True).start()
    return jsonify({"message": "Evaluation started in background."})


@app.route("/api/evaluation/status")
def eval_status_route():
    return jsonify(_eval_status)


@app.route("/api/validate/vitals", methods=["POST"])
def validate_vitals():
    """
    Validate user-entered vitals before submitting.
    Returns warnings for dangerous ranges and a triage preview.
    Called by the frontend debounce every 400ms while user adjusts sliders.
    """
    data     = request.json or {}
    warnings = []

    bp     = float(data.get("bp",     120))
    oxygen = float(data.get("oxygen",  98))
    sugar  = float(data.get("sugar",  120))
    hr     = float(data.get("hr",      80))

    if bp < 70:
        warnings.append(f"BP {bp:.0f} mmHg is critically low — emergency override will trigger.")
    elif bp > 180:
        warnings.append(f"BP {bp:.0f} mmHg is severely hypertensive.")

    if oxygen < 85:
        warnings.append(f"SpO2 {oxygen:.0f}% is critically low — emergency will be triggered.")
    elif oxygen < 90:
        warnings.append(f"SpO2 {oxygen:.0f}% is below normal — agent may escalate treatment.")

    if sugar < 50:
        warnings.append(f"Glucose {sugar:.0f} mg/dL is dangerously low — severe hypoglycemia.")
    elif sugar > 300:
        warnings.append(f"Glucose {sugar:.0f} mg/dL is critically high.")

    if hr < 40:
        warnings.append(f"HR {hr:.0f} bpm is severe bradycardia.")
    elif hr > 150:
        warnings.append(f"HR {hr:.0f} bpm is severe tachycardia.")

    triage_preview = triage_patient(np.array([
        float(data.get("age",      50)),
        bp, hr, sugar, oxygen,
        float(data.get("severity",  1)),
    ], dtype=np.float32))

    return jsonify({
        "warnings":       warnings,
        "triage_preview": ["NORMAL", "WARNING", "CRITICAL"][triage_preview],
        "valid":          True,
    })


if __name__ == "__main__":
    os.makedirs("frontend", exist_ok=True)
    print("\n  Healthcare RL Dashboard")
    print("  Open http://localhost:5000 in your browser\n")
    app.run(debug=False, port=5000)