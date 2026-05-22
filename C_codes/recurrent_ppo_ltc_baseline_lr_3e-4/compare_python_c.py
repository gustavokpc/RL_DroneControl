#!/usr/bin/env python3
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

C_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = C_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3.common.save_util import load_from_zip_file
from drone_ppo_sb3 import ClampedLogStdActorCriticPolicy, RecurrentActorCriticCfCPolicy

CHECKPOINT = PROJECT_ROOT / "Quadcopter3DGatesGym-v0/recurrent_ppo_ltc_baseline_lr_3e-4/recurrent_ppo_ltc_baseline_lr_3e-4_89600000_steps.zip"
MODEL_KIND = "ltc"
OBS_SIZE = 20
STEPS = 4


def build_c() -> None:
    subprocess.run(
        [
            "gcc",
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Wno-unused-function",
            str(C_DIR / "run_controller.c"),
            str(C_DIR / "nn_operations.c"),
            str(C_DIR / "nn_parameters.c"),
            "-lm",
            "-o",
            str(C_DIR / "run_controller"),
        ],
        check=True,
    )


def load_policy_state():
    policy_class = (
        ClampedLogStdActorCriticPolicy
        if "ppo_mlp" in str(CHECKPOINT)
        else RecurrentActorCriticCfCPolicy
    )
    data, params, _ = load_from_zip_file(
        CHECKPOINT,
        device="cpu",
        custom_objects={"policy_class": policy_class},
    )
    state = {key: tensor.detach().cpu().numpy().astype(np.float32) for key, tensor in params["policy"].items()}
    timespan = float((data.get("policy_kwargs") or {}).get("cfc_timespan", 1.0))
    return state, timespan


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x, dtype=np.float32))


def softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(x, dtype=np.float32), dtype=np.float32)).astype(np.float32)


def lecun_tanh(x):
    return (np.float32(1.7159) * np.tanh(np.float32(0.666) * x)).astype(np.float32)


def linear(x, weight, bias):
    return (weight @ x + bias).astype(np.float32)


def actor_mlp(state, x):
    layer = 0
    while f"mlp_extractor.policy_net.{layer}.weight" in state:
        x = linear(
            x,
            state[f"mlp_extractor.policy_net.{layer}.weight"],
            state[f"mlp_extractor.policy_net.{layer}.bias"],
        )
        x = np.tanh(x, dtype=np.float32).astype(np.float32)
        layer += 2
    action = linear(x, state["action_net.weight"], state["action_net.bias"])
    return np.clip(action, -1.0, 1.0).astype(np.float32)


def cfc_step(state, obs, hidden, timespan):
    cat = np.concatenate([obs, hidden]).astype(np.float32)
    backbone = linear(
        cat,
        state["lstm_actor.rnn_cell.backbone.0.weight"],
        state["lstm_actor.rnn_cell.backbone.0.bias"],
    )
    backbone = lecun_tanh(backbone)
    ff1 = linear(backbone, state["lstm_actor.rnn_cell.ff1.weight"], state["lstm_actor.rnn_cell.ff1.bias"])
    ff2 = linear(backbone, state["lstm_actor.rnn_cell.ff2.weight"], state["lstm_actor.rnn_cell.ff2.bias"])
    time_a = linear(backbone, state["lstm_actor.rnn_cell.time_a.weight"], state["lstm_actor.rnn_cell.time_a.bias"])
    time_b = linear(backbone, state["lstm_actor.rnn_cell.time_b.weight"], state["lstm_actor.rnn_cell.time_b.bias"])
    h1 = np.tanh(ff1, dtype=np.float32).astype(np.float32)
    h2 = np.tanh(ff2, dtype=np.float32).astype(np.float32)
    gate = sigmoid(time_a * np.float32(timespan) + time_b).astype(np.float32)
    return (h1 * (1.0 - gate) + gate * h2).astype(np.float32)


def ltc_step(state, obs, hidden, timespan):
    mapped = obs * state["lstm_actor.rnn_cell.input_w"] + state["lstm_actor.rnn_cell.input_b"]
    sensory_num = np.zeros(64, dtype=np.float32)
    sensory_den = np.zeros(64, dtype=np.float32)
    for j in range(64):
        for i in range(OBS_SIZE):
            act = softplus(state["lstm_actor.rnn_cell.sensory_w"][i, j])
            act *= sigmoid((mapped[i] - state["lstm_actor.rnn_cell.sensory_mu"][i, j]) * state["lstm_actor.rnn_cell.sensory_sigma"][i, j])
            act *= state["lstm_actor.rnn_cell.sensory_sparsity_mask"][i, j]
            sensory_num[j] += act * state["lstm_actor.rnn_cell.sensory_erev"][i, j]
            sensory_den[j] += act

    v = hidden.astype(np.float32).copy()
    for _ in range(6):
        updated = np.empty_like(v)
        for j in range(64):
            rec_num = np.float32(sensory_num[j])
            rec_den = np.float32(sensory_den[j])
            for i in range(64):
                act = softplus(state["lstm_actor.rnn_cell.w"][i, j])
                act *= sigmoid((v[i] - state["lstm_actor.rnn_cell.mu"][i, j]) * state["lstm_actor.rnn_cell.sigma"][i, j])
                act *= state["lstm_actor.rnn_cell.sparsity_mask"][i, j]
                rec_num += act * state["lstm_actor.rnn_cell.erev"][i, j]
                rec_den += act
            gleak = softplus(state["lstm_actor.rnn_cell.gleak"][j])
            cm_t = softplus(state["lstm_actor.rnn_cell.cm"][j]) / (np.float32(timespan) / np.float32(6.0))
            numerator = cm_t * v[j] + gleak * state["lstm_actor.rnn_cell.vleak"][j] + rec_num
            denominator = cm_t + gleak + rec_den
            updated[j] = numerator / (denominator + np.float32(1.0e-8))
        v = updated

    output = v * state["lstm_actor.rnn_cell.output_w"] + state["lstm_actor.rnn_cell.output_b"]
    return output.astype(np.float32), v.astype(np.float32)


def python_actions(observations):
    state, timespan = load_policy_state()
    actions = []
    hidden = np.zeros(64, dtype=np.float32)
    for obs in observations:
        obs = obs.astype(np.float32)
        if MODEL_KIND == "mlp":
            action = actor_mlp(state, obs)
        elif MODEL_KIND == "cfc":
            hidden = cfc_step(state, obs, hidden, timespan)
            action = actor_mlp(state, hidden)
        elif MODEL_KIND == "ltc":
            ltc_output, hidden = ltc_step(state, obs, hidden, timespan)
            action = actor_mlp(state, ltc_output)
        else:
            raise ValueError(f"Unsupported model kind: {MODEL_KIND}")
        actions.append(action)
    return np.vstack(actions).astype(np.float32)


def c_actions(observations):
    args = [str(C_DIR / "run_controller")]
    args.extend(f"{float(value):.9g}" for value in observations.reshape(-1))
    result = subprocess.run(args, check=True, capture_output=True, text=True)
    return np.loadtxt(result.stdout.splitlines(), dtype=np.float32).reshape(-1, 4)


def make_observations():
    rng = np.random.default_rng(123)
    observations = rng.normal(loc=0.0, scale=0.25, size=(STEPS, OBS_SIZE)).astype(np.float32)
    observations[0] = np.linspace(-0.3, 0.3, OBS_SIZE, dtype=np.float32)
    return observations


if __name__ == "__main__":
    build_c()
    observations = make_observations()
    py = python_actions(observations)
    c = c_actions(observations)
    err = np.abs(py - c)
    print("checkpoint:", CHECKPOINT.relative_to(PROJECT_ROOT))
    print("model kind:", MODEL_KIND)
    print("observations:", observations.shape)
    print("python:")
    print(py)
    print("c:")
    print(c)
    print("abs error:")
    print(err)
    print("max abs error:", float(err.max()))
    if not np.allclose(py, c, atol=2e-5, rtol=2e-5):
        raise SystemExit("C output does not match Python output within tolerance.")
