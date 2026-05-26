from __future__ import annotations

import math
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import torch
from stable_baselines3.common.save_util import load_from_zip_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from drone_ppo_sb3 import ClampedLogStdActorCriticPolicy, RecurrentActorCriticCfCPolicy


CHECKPOINT_ROOT = PROJECT_ROOT / "Quadcopter3DGatesGym-v0"
OUTPUT_ROOT = PROJECT_ROOT / "C_codes"


def c_name(name: str) -> str:
    name = re.sub(r"[^0-9a-zA-Z_]", "_", name)
    if name[0].isdigit():
        name = f"p_{name}"
    return name


def checkpoint_step(path: Path) -> int:
    match = re.search(r"_(\d+)_steps$", path.stem)
    return int(match.group(1)) if match else -1


def select_checkpoint(model_dir: Path) -> Path:
    canonical = model_dir / f"{model_dir.name}.zip"
    if canonical.exists():
        return canonical
    checkpoints = sorted(model_dir.glob("*.zip"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {model_dir}")
    return max(checkpoints, key=checkpoint_step)


def model_kind(state_dict: dict[str, torch.Tensor]) -> str:
    keys = state_dict.keys()
    if any("rnn_cell.gleak" in key for key in keys):
        return "ltc"
    if any("rnn_cell.ff1" in key for key in keys):
        return "cfc"
    return "mlp"


def load_checkpoint(path: Path):
    policy_class = (
        ClampedLogStdActorCriticPolicy
        if path.parent.name.startswith("ppo")
        else RecurrentActorCriticCfCPolicy
    )
    return load_from_zip_file(
        path,
        device="cpu",
        custom_objects={"policy_class": policy_class},
    )


def flatten_floats(tensor: torch.Tensor) -> list[float]:
    array = tensor.detach().cpu().contiguous().numpy().astype(np.float32).reshape(-1)
    return [float(x) for x in array]


def format_float(value: float) -> str:
    if math.isnan(value):
        return "NAN"
    if math.isinf(value):
        return "INFINITY" if value > 0 else "-INFINITY"
    text = f"{value:.9g}"
    if "e" not in text and "E" not in text and "." not in text:
        text += ".0"
    return f"{text}f"


def format_array(values: list[float], indent: str = "    ", per_line: int = 8) -> str:
    lines: list[str] = []
    for start in range(0, len(values), per_line):
        chunk = values[start : start + per_line]
        suffix = "," if start + per_line < len(values) else ""
        lines.append(indent + ", ".join(format_float(value) for value in chunk) + suffix)
    return "\n".join(lines)


def parameter_metadata(state_dict: dict[str, torch.Tensor]) -> list[tuple[str, str, int, tuple[int, ...]]]:
    items = []
    for key, tensor in state_dict.items():
        name = c_name(key)
        size = int(tensor.numel())
        shape = tuple(int(dim) for dim in tensor.shape)
        items.append((key, name, size, shape))
    return items


def inference_state_dict(state_dict: dict[str, torch.Tensor], kind: str) -> dict[str, torch.Tensor]:
    ltc_softplus_keys = {
        "lstm_actor.rnn_cell.sensory_w",
        "lstm_actor.rnn_cell.w",
        "lstm_actor.rnn_cell.gleak",
        "lstm_actor.rnn_cell.cm",
    }
    prefixes = ("mlp_extractor.policy_net.", "action_net.")
    if kind in {"cfc", "ltc"}:
        prefixes += ("lstm_actor.",)

    inference_state: dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        if not key.startswith(prefixes):
            continue
        if kind == "ltc" and key in ltc_softplus_keys:
            inference_state[f"{key}_softplus"] = torch.nn.functional.softplus(tensor)
        else:
            inference_state[key] = tensor
    return inference_state


def write_parameters_h(out_dir: Path, checkpoint: Path, kind: str, obs_size: int, action_size: int, state_dict):
    guard = c_name(f"{out_dir.name}_NN_PARAMETERS_H").upper()
    lines = [
        "/*",
        "File: nn_parameters.h",
        f"Generated from: {checkpoint.relative_to(PROJECT_ROOT)}",
        f"Model kind: {kind}",
        "Input: raw RL observation vector used by the Stable-Baselines3 policy.",
        "*/",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        f"#define OBS_SIZE {obs_size}",
        f"#define NUM_CONTROLS {action_size}",
    ]
    if kind in {"cfc", "ltc"}:
        lines.append("#define HIDDEN_SIZE 64")
    lines += ["", "/* Constants used by deterministic actor inference, flattened in PyTorch row-major order. */"]
    for key, name, size, shape in parameter_metadata(state_dict):
        lines.append(f"/* {key}: {shape} */")
        lines.append(f"extern const float {name}[{size}];")
    lines += ["", f"#endif /* {guard} */", ""]
    (out_dir / "nn_parameters.h").write_text("\n".join(lines))


def write_parameters_c(out_dir: Path, state_dict: dict[str, torch.Tensor]):
    lines = ["/* Generated neural-network parameters. */", '#include "nn_parameters.h"', ""]
    for key, name, size, shape in parameter_metadata(state_dict):
        values = flatten_floats(state_dict[key])
        lines.append(f"/* {key}: {shape} */")
        lines.append(f"const float {name}[{size}] = {{")
        lines.append(format_array(values))
        lines.append("};")
        lines.append("")
    (out_dir / "nn_parameters.c").write_text("\n".join(lines))


def write_operations_h(out_dir: Path):
    guard = c_name(f"{out_dir.name}_NN_OPERATIONS_H").upper()
    lines = [
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <math.h>",
        '#include "nn_parameters.h"',
        "",
        "void nn_reset(void);",
        "void nn_control(const float *obs, float *action);",
        "",
        f"#endif /* {guard} */",
        "",
    ]
    (out_dir / "nn_operations.h").write_text("\n".join(lines))


def common_c_helpers(*, use_sigmoid: bool, use_softplus: bool, use_lecun_tanh: bool) -> str:
    lines = ['#include "nn_operations.h"', ""]

    if use_sigmoid:
        lines.append("""
static float sigmoidf_local(float x) {
    if (x >= 0.0f) {
        float z = expf(-x);
        return 1.0f / (1.0f + z);
    }
    float z = expf(x);
    return z / (1.0f + z);
}
""".strip())
        lines.append("")

    if use_softplus:
        lines.append("""
static float softplusf_local(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}
""".strip())
        lines.append("")

    if use_lecun_tanh:
        lines.append("""
static float lecun_tanhf(float x) {
    return 1.7159f * tanhf(0.666f * x);
}
""".strip())
        lines.append("")

    lines.append("""
static void clip_action(float *action) {
    for (int i = 0; i < NUM_CONTROLS; ++i) {
        if (action[i] < -1.0f) action[i] = -1.0f;
        if (action[i] > 1.0f) action[i] = 1.0f;
    }
}

static void matvec(const float * restrict x, float * restrict y, const float * restrict w, const float * restrict b, int in_dim, int out_dim) {
    for (int o = 0; o < out_dim; ++o) {
        float acc = b[o];
        for (int i = 0; i < in_dim; ++i) {
            acc += w[o * in_dim + i] * x[i];
        }
        y[o] = acc;
    }
}

static void tanh_inplace(float *x, int n) {
    for (int i = 0; i < n; ++i) x[i] = tanhf(x[i]);
}
""".strip())
    lines.append("")
    lines.append("")
    return "\n".join(lines)


def key_name(key: str) -> str:
    return c_name(key)


def actor_mlp_layers(state_dict) -> list[tuple[str, str, int, int]]:
    layers = []
    for key in state_dict:
        match = re.fullmatch(r"mlp_extractor\.policy_net\.(\d+)\.weight", key)
        if not match:
            continue
        idx = int(match.group(1))
        weight = state_dict[key]
        out_dim, in_dim = tuple(int(dim) for dim in weight.shape)
        bias_key = f"mlp_extractor.policy_net.{idx}.bias"
        layers.append((key, bias_key, in_dim, out_dim))
    return sorted(layers, key=lambda item: int(item[0].split(".")[2]))


def write_mlp_operations(out_dir: Path, state_dict):
    layers = actor_mlp_layers(state_dict)
    action_in = int(state_dict["action_net.weight"].shape[1])
    largest = max([out_dim for _, _, _, out_dim in layers] + [action_in])
    lines = [
        common_c_helpers(use_sigmoid=False, use_softplus=False, use_lecun_tanh=False),
        "void nn_reset(void) { }",
        "",
        "void nn_control(const float *obs, float *action) {",
        f"    float buf_a[{largest}];",
        f"    float buf_b[{largest}];",
        "    const float *current = obs;",
        "    float *next = buf_a;",
    ]
    for layer_index, (weight_key, bias_key, in_dim, out_dim) in enumerate(layers):
        lines.append(
            f"    matvec(current, next, {key_name(weight_key)}, {key_name(bias_key)}, {in_dim}, {out_dim});"
        )
        lines.append(f"    tanh_inplace(next, {out_dim});")
        if layer_index < len(layers) - 1:
            lines.append("    current = next;")
            lines.append("    next = (next == buf_a) ? buf_b : buf_a;")
    lines.append(
        f"    matvec(next, action, {key_name('action_net.weight')}, {key_name('action_net.bias')}, {action_in}, NUM_CONTROLS);"
    )
    lines += ["    clip_action(action);", "}", ""]
    (out_dir / "nn_operations.c").write_text("\n".join(lines))


def write_cfc_operations(out_dir: Path, state_dict, timespan: float):
    layers = actor_mlp_layers(state_dict)
    largest = max([64] + [out_dim for _, _, _, out_dim in layers])
    lines = [
        common_c_helpers(use_sigmoid=True, use_softplus=False, use_lecun_tanh=True),
        f"#define RECURRENT_TIMESPAN {format_float(timespan)}",
        "",
        "static float nn_hidden[HIDDEN_SIZE];",
        "",
        "void nn_reset(void) {",
        "    for (int i = 0; i < HIDDEN_SIZE; ++i) nn_hidden[i] = 0.0f;",
        "}",
        "",
        "static void cfc_step(const float *obs) {",
        "    float cat[OBS_SIZE + HIDDEN_SIZE];",
        "    float backbone[128];",
        "    float ff1[HIDDEN_SIZE];",
        "    float ff2[HIDDEN_SIZE];",
        "    float time_a[HIDDEN_SIZE];",
        "    float time_b[HIDDEN_SIZE];",
        "    for (int i = 0; i < OBS_SIZE; ++i) cat[i] = obs[i];",
        "    for (int i = 0; i < HIDDEN_SIZE; ++i) cat[OBS_SIZE + i] = nn_hidden[i];",
        f"    matvec(cat, backbone, {key_name('lstm_actor.rnn_cell.backbone.0.weight')}, {key_name('lstm_actor.rnn_cell.backbone.0.bias')}, OBS_SIZE + HIDDEN_SIZE, 128);",
        "    for (int i = 0; i < 128; ++i) backbone[i] = lecun_tanhf(backbone[i]);",
        f"    matvec(backbone, ff1, {key_name('lstm_actor.rnn_cell.ff1.weight')}, {key_name('lstm_actor.rnn_cell.ff1.bias')}, 128, HIDDEN_SIZE);",
        f"    matvec(backbone, ff2, {key_name('lstm_actor.rnn_cell.ff2.weight')}, {key_name('lstm_actor.rnn_cell.ff2.bias')}, 128, HIDDEN_SIZE);",
        f"    matvec(backbone, time_a, {key_name('lstm_actor.rnn_cell.time_a.weight')}, {key_name('lstm_actor.rnn_cell.time_a.bias')}, 128, HIDDEN_SIZE);",
        f"    matvec(backbone, time_b, {key_name('lstm_actor.rnn_cell.time_b.weight')}, {key_name('lstm_actor.rnn_cell.time_b.bias')}, 128, HIDDEN_SIZE);",
        "    for (int i = 0; i < HIDDEN_SIZE; ++i) {",
        "        float h1 = tanhf(ff1[i]);",
        "        float h2 = tanhf(ff2[i]);",
        "        float gate = sigmoidf_local(time_a[i] * RECURRENT_TIMESPAN + time_b[i]);",
        "        nn_hidden[i] = h1 * (1.0f - gate) + gate * h2;",
        "    }",
        "}",
        "",
        "void nn_control(const float *obs, float *action) {",
        f"    float buf_a[{largest}];",
        f"    float buf_b[{largest}];",
        "    cfc_step(obs);",
        "    const float *current = nn_hidden;",
        "    float *next = buf_a;",
    ]
    for layer_index, (weight_key, bias_key, in_dim, out_dim) in enumerate(layers):
        lines.append(
            f"    matvec(current, next, {key_name(weight_key)}, {key_name(bias_key)}, {in_dim}, {out_dim});"
        )
        lines.append(f"    tanh_inplace(next, {out_dim});")
        if layer_index < len(layers) - 1:
            lines.append("    current = next;")
            lines.append("    next = (next == buf_a) ? buf_b : buf_a;")
    lines.append(
        f"    matvec(next, action, {key_name('action_net.weight')}, {key_name('action_net.bias')}, HIDDEN_SIZE, NUM_CONTROLS);"
    )
    lines += ["    clip_action(action);", "}", ""]
    (out_dir / "nn_operations.c").write_text("\n".join(lines))


def write_ltc_operations(out_dir: Path, state_dict, timespan: float):
    layers = actor_mlp_layers(state_dict)
    largest = max([64] + [out_dim for _, _, _, out_dim in layers])
    lines = [
        common_c_helpers(use_sigmoid=True, use_softplus=False, use_lecun_tanh=False),
        "#define LTC_UNFOLDS 6",
        "#define LTC_EPS 1.0e-8f",
        f"#define RECURRENT_TIMESPAN {format_float(timespan)}",
        "",
        "static float nn_state[HIDDEN_SIZE];",
        "",
        "void nn_reset(void) {",
        "    for (int i = 0; i < HIDDEN_SIZE; ++i) nn_state[i] = 0.0f;",
        "}",
        "",
        "static void ltc_step(const float *obs, float *ltc_output) {",
        "    float mapped[OBS_SIZE];",
        "    float sensory_num[HIDDEN_SIZE];",
        "    float sensory_den[HIDDEN_SIZE];",
        "    float next_state[HIDDEN_SIZE];",
        f"    for (int i = 0; i < OBS_SIZE; ++i) mapped[i] = obs[i] * {key_name('lstm_actor.rnn_cell.input_w')}[i] + {key_name('lstm_actor.rnn_cell.input_b')}[i];",
        "    for (int j = 0; j < HIDDEN_SIZE; ++j) {",
        "        sensory_num[j] = 0.0f;",
        "        sensory_den[j] = 0.0f;",
        "        for (int i = 0; i < OBS_SIZE; ++i) {",
        "            int idx = i * HIDDEN_SIZE + j;",
        f"            float act = {key_name('lstm_actor.rnn_cell.sensory_w_softplus')}[idx] * sigmoidf_local((mapped[i] - {key_name('lstm_actor.rnn_cell.sensory_mu')}[idx]) * {key_name('lstm_actor.rnn_cell.sensory_sigma')}[idx]);",
        f"            act *= {key_name('lstm_actor.rnn_cell.sensory_sparsity_mask')}[idx];",
        f"            sensory_num[j] += act * {key_name('lstm_actor.rnn_cell.sensory_erev')}[idx];",
        "            sensory_den[j] += act;",
        "        }",
        "    }",
        "    for (int i = 0; i < HIDDEN_SIZE; ++i) next_state[i] = nn_state[i];",
        "    for (int unfold = 0; unfold < LTC_UNFOLDS; ++unfold) {",
        "        float updated[HIDDEN_SIZE];",
        "        for (int j = 0; j < HIDDEN_SIZE; ++j) {",
        "            float rec_num = sensory_num[j];",
        "            float rec_den = sensory_den[j];",
        "            for (int i = 0; i < HIDDEN_SIZE; ++i) {",
        "                int idx = i * HIDDEN_SIZE + j;",
        f"                float act = {key_name('lstm_actor.rnn_cell.w_softplus')}[idx] * sigmoidf_local((next_state[i] - {key_name('lstm_actor.rnn_cell.mu')}[idx]) * {key_name('lstm_actor.rnn_cell.sigma')}[idx]);",
        f"                act *= {key_name('lstm_actor.rnn_cell.sparsity_mask')}[idx];",
        f"                rec_num += act * {key_name('lstm_actor.rnn_cell.erev')}[idx];",
        "                rec_den += act;",
        "            }",
        f"            float gleak = {key_name('lstm_actor.rnn_cell.gleak_softplus')}[j];",
        f"            float cm_t = {key_name('lstm_actor.rnn_cell.cm_softplus')}[j] / (RECURRENT_TIMESPAN / (float)LTC_UNFOLDS);",
        f"            float numerator = cm_t * next_state[j] + gleak * {key_name('lstm_actor.rnn_cell.vleak')}[j] + rec_num;",
        "            float denominator = cm_t + gleak + rec_den;",
        "            updated[j] = numerator / (denominator + LTC_EPS);",
        "        }",
        "        for (int j = 0; j < HIDDEN_SIZE; ++j) next_state[j] = updated[j];",
        "    }",
        "    for (int j = 0; j < HIDDEN_SIZE; ++j) {",
        "        nn_state[j] = next_state[j];",
        f"        ltc_output[j] = next_state[j] * {key_name('lstm_actor.rnn_cell.output_w')}[j] + {key_name('lstm_actor.rnn_cell.output_b')}[j];",
        "    }",
        "}",
        "",
        "void nn_control(const float *obs, float *action) {",
        "    float ltc_output[HIDDEN_SIZE];",
        f"    float buf_a[{largest}];",
        f"    float buf_b[{largest}];",
        "    ltc_step(obs, ltc_output);",
        "    const float *current = ltc_output;",
        "    float *next = buf_a;",
    ]
    for layer_index, (weight_key, bias_key, in_dim, out_dim) in enumerate(layers):
        lines.append(
            f"    matvec(current, next, {key_name(weight_key)}, {key_name(bias_key)}, {in_dim}, {out_dim});"
        )
        lines.append(f"    tanh_inplace(next, {out_dim});")
        if layer_index < len(layers) - 1:
            lines.append("    current = next;")
            lines.append("    next = (next == buf_a) ? buf_b : buf_a;")
    lines.append(
        f"    matvec(next, action, {key_name('action_net.weight')}, {key_name('action_net.bias')}, HIDDEN_SIZE, NUM_CONTROLS);"
    )
    lines += ["    clip_action(action);", "}", ""]
    (out_dir / "nn_operations.c").write_text("\n".join(lines))


def write_readme(out_dir: Path, checkpoint: Path, kind: str, obs_size: int, action_size: int, data):
    policy_kwargs = data.get("policy_kwargs") or {}
    lines = [
        f"# {out_dir.name} C Export",
        "",
        f"Checkpoint: `{checkpoint.relative_to(PROJECT_ROOT)}`",
        "",
        f"Model kind: `{kind}`",
        "",
        f"Observation size: `{obs_size}`",
        "",
        f"Action size: `{action_size}`",
        "",
        "This export implements deterministic actor inference:",
        "",
        "```c",
        "void nn_reset(void);",
        "void nn_control(const float *obs, float *action);",
        "```",
        "",
        "Call `nn_reset()` before a new trajectory for recurrent models. The output action is clipped to the SB3 action range `[-1, 1]`.",
        "",
        "Build smoke test:",
        "",
        "```sh",
        "gcc -std=c99 -Wall -Wextra test_controller.c nn_operations.c nn_parameters.c -lm -o test_controller",
        "./test_controller",
        "```",
        "",
        "Compare C against Python:",
        "",
        "```sh",
        f"{PROJECT_ROOT / '.venv' / 'bin' / 'python'} compare_python_c.py",
        "```",
    ]
    if policy_kwargs:
        lines += ["", "Policy kwargs:", "", "```text", repr(policy_kwargs), "```"]
    lines.append("")
    (out_dir / "README.md").write_text("\n".join(lines))


def write_run_controller(out_dir: Path):
    lines = [
        "#include <stdio.h>",
        "#include <stdlib.h>",
        '#include "nn_operations.h"',
        "",
        "int main(int argc, char **argv) {",
        "    if (argc < OBS_SIZE + 1 || (argc - 1) % OBS_SIZE != 0) {",
        '        fprintf(stderr, "Expected one or more observations, each with %d values.\\n", OBS_SIZE);',
        "        return 1;",
        "    }",
        "",
        "    int steps = (argc - 1) / OBS_SIZE;",
        "    float obs[OBS_SIZE];",
        "    float action[NUM_CONTROLS];",
        "    nn_reset();",
        "",
        "    for (int step = 0; step < steps; ++step) {",
        "        for (int i = 0; i < OBS_SIZE; ++i) {",
        "            obs[i] = strtof(argv[1 + step * OBS_SIZE + i], NULL);",
        "        }",
        "        nn_control(obs, action);",
        "        for (int i = 0; i < NUM_CONTROLS; ++i) {",
        '            printf("%.9f%s", action[i], i == NUM_CONTROLS - 1 ? "\\n" : " ");',
        "        }",
        "    }",
        "    return 0;",
        "}",
        "",
    ]
    (out_dir / "run_controller.c").write_text("\n".join(lines))


def compare_python_c_source(checkpoint: Path, kind: str, obs_size: int, steps: int) -> str:
    rel_checkpoint = checkpoint.relative_to(PROJECT_ROOT).as_posix()
    return f'''#!/usr/bin/env python3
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

CHECKPOINT = PROJECT_ROOT / "{rel_checkpoint}"
MODEL_KIND = "{kind}"
OBS_SIZE = {obs_size}
STEPS = {steps}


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
        custom_objects={{"policy_class": policy_class}},
    )
    state = {{key: tensor.detach().cpu().numpy().astype(np.float32) for key, tensor in params["policy"].items()}}
    timespan = float((data.get("policy_kwargs") or {{}}).get("cfc_timespan", 1.0))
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
    while f"mlp_extractor.policy_net.{{layer}}.weight" in state:
        x = linear(
            x,
            state[f"mlp_extractor.policy_net.{{layer}}.weight"],
            state[f"mlp_extractor.policy_net.{{layer}}.bias"],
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
            raise ValueError(f"Unsupported model kind: {{MODEL_KIND}}")
        actions.append(action)
    return np.vstack(actions).astype(np.float32)


def c_actions(observations):
    args = [str(C_DIR / "run_controller")]
    args.extend(f"{{float(value):.9g}}" for value in observations.reshape(-1))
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
'''


def write_compare_python_c(out_dir: Path, checkpoint: Path, kind: str, obs_size: int):
    steps = 4 if kind in {"cfc", "ltc"} else 1
    path = out_dir / "compare_python_c.py"
    path.write_text(compare_python_c_source(checkpoint, kind, obs_size, steps))
    path.chmod(0o755)


def write_test_controller(out_dir: Path):
    lines = [
        '#include <stdio.h>',
        '#include "nn_operations.h"',
        "",
        "int main(void) {",
        "    float obs[OBS_SIZE] = {0};",
        "    float action[NUM_CONTROLS] = {0};",
        "    nn_reset();",
        "    nn_control(obs, action);",
        "    for (int i = 0; i < NUM_CONTROLS; ++i) {",
        '        printf("%s%.9g", i == 0 ? "" : " ", action[i]);',
        "    }",
        '    printf("\\n");',
        "    return 0;",
        "}",
        "",
    ]
    (out_dir / "test_controller.c").write_text("\n".join(lines))


def export_model(model_dir: Path) -> Path:
    checkpoint = select_checkpoint(model_dir)
    data, params, _ = load_checkpoint(checkpoint)
    state_dict = params["policy"]
    kind = model_kind(state_dict)
    inference_state = inference_state_dict(state_dict, kind)
    obs_size = int(data["observation_space"].shape[0])
    action_size = int(data["action_space"].shape[0])
    timespan = float((data.get("policy_kwargs") or {}).get("cfc_timespan", 1.0))

    out_dir = OUTPUT_ROOT / model_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    write_parameters_h(out_dir, checkpoint, kind, obs_size, action_size, inference_state)
    write_parameters_c(out_dir, inference_state)
    write_operations_h(out_dir)
    if kind == "mlp":
        write_mlp_operations(out_dir, state_dict)
    elif kind == "cfc":
        write_cfc_operations(out_dir, state_dict, timespan)
    elif kind == "ltc":
        write_ltc_operations(out_dir, state_dict, timespan)
    else:
        raise ValueError(f"Unsupported model kind: {kind}")
    write_readme(out_dir, checkpoint, kind, obs_size, action_size, data)
    write_run_controller(out_dir)
    write_compare_python_c(out_dir, checkpoint, kind, obs_size)
    write_test_controller(out_dir)
    return out_dir


def write_root_readme(exported: list[tuple[Path, Path]]):
    lines = [
        "# RL C Exports",
        "",
        "Each subfolder contains a deterministic C actor export for one RL experiment.",
        "",
        "Selection rule: if `folder/folder.zip` exists it is used; otherwise the largest `*_steps.zip` checkpoint in that folder is used.",
        "",
        "| Folder | Checkpoint |",
        "| --- | --- |",
    ]
    for out_dir, checkpoint in exported:
        lines.append(f"| `{out_dir.name}` | `{checkpoint.relative_to(PROJECT_ROOT)}` |")
    lines += [
        "",
        "Common interface:",
        "",
        "```c",
        "void nn_reset(void);",
        "void nn_control(const float *obs, float *action);",
        "```",
        "",
        "The generated code exports only the tensors used by deterministic actor inference.",
        "",
        "Each folder also has:",
        "",
        "- `run_controller.c`: command-line wrapper for one or more observations.",
        "- `compare_python_c.py`: compiles `run_controller.c`, runs the C actor, and compares it with a Python implementation loaded from the original checkpoint.",
        "",
    ]
    (OUTPUT_ROOT / "README.md").write_text("\n".join(lines))


def main() -> None:
    OUTPUT_ROOT.mkdir(exist_ok=True)
    exported = []
    for model_dir in sorted(path for path in CHECKPOINT_ROOT.iterdir() if path.is_dir()):
        checkpoint = select_checkpoint(model_dir)
        out_dir = export_model(model_dir)
        exported.append((out_dir, checkpoint))
        print(f"exported {model_dir.name} -> {out_dir.relative_to(PROJECT_ROOT)}")
    write_root_readme(exported)


if __name__ == "__main__":
    main()
