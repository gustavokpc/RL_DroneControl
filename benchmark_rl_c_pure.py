from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

PROJECT_ROOT = Path(__file__).resolve().parent


C_BENCHMARK_SOURCE = r'''
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "nn_operations.h"

static double seconds_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
}

static float *load_observations(const char *path, int steps) {
    size_t count = (size_t)steps * (size_t)OBS_SIZE;
    float *obs = (float *)malloc(count * sizeof(float));
    if (!obs) {
        fprintf(stderr, "Failed to allocate observations.\n");
        exit(2);
    }

    FILE *file = fopen(path, "rb");
    if (!file) {
        perror("fopen");
        exit(2);
    }
    size_t got = fread(obs, sizeof(float), count, file);
    fclose(file);
    if (got != count) {
        fprintf(stderr, "Expected %zu floats, read %zu.\n", count, got);
        exit(2);
    }
    return obs;
}

static double run_loop(const float *observations, int steps, int repeats, double *checksum_out) {
    float action[NUM_CONTROLS];
    volatile double checksum = 0.0;
    double start = seconds_now();
    for (int repeat = 0; repeat < repeats; ++repeat) {
        nn_reset();
        for (int step = 0; step < steps; ++step) {
            const float *obs = observations + (size_t)step * (size_t)OBS_SIZE;
            nn_control(obs, action);
            for (int i = 0; i < NUM_CONTROLS; ++i) {
                checksum += action[i] * (double)(i + 1);
            }
        }
    }
    double elapsed = seconds_now() - start;
    *checksum_out = checksum;
    return elapsed;
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "Usage: %s observations.bin steps repeats warmup_repeats\n", argv[0]);
        return 1;
    }

    const char *obs_path = argv[1];
    int steps = atoi(argv[2]);
    int repeats = atoi(argv[3]);
    int warmup_repeats = atoi(argv[4]);
    if (steps <= 0 || repeats <= 0 || warmup_repeats < 0) {
        fprintf(stderr, "steps/repeats must be positive and warmup non-negative.\n");
        return 1;
    }

    float *observations = load_observations(obs_path, steps);
    double warmup_checksum = 0.0;
    if (warmup_repeats > 0) {
        run_loop(observations, steps, warmup_repeats, &warmup_checksum);
    }

    double checksum = 0.0;
    double elapsed = run_loop(observations, steps, repeats, &checksum);
    long long calls = (long long)steps * (long long)repeats;
    double ns_per_call = elapsed * 1.0e9 / (double)calls;

    printf("elapsed_seconds %.9f\n", elapsed);
    printf("calls %lld\n", calls);
    printf("ns_per_call %.3f\n", ns_per_call);
    printf("calls_per_second %.3f\n", 1.0e9 / ns_per_call);
    printf("checksum %.9f\n", checksum + warmup_checksum * 0.0);

    free(observations);
    return 0;
}
'''


@dataclass
class BenchResult:
    name: str
    kind: str
    obs_size: int
    calls: int
    python_ns: float
    c_ns: float
    speedup: float
    python_checksum: float
    c_checksum: float


def import_compare_module(model_dir: Path):
    compare_path = model_dir / "compare_python_c.py"
    spec = importlib.util.spec_from_file_location(f"compare_{model_dir.name}", compare_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {compare_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_observations(obs_size: int, steps: int) -> np.ndarray:
    rng = np.random.default_rng(123)
    observations = rng.normal(loc=0.0, scale=0.25, size=(steps, obs_size)).astype(np.float32)
    observations[0] = np.linspace(-0.3, 0.3, obs_size, dtype=np.float32)
    return np.ascontiguousarray(observations, dtype=np.float32)


def python_loop(module, observations: np.ndarray, repeats: int) -> tuple[float, float]:
    state, timespan = module.load_policy_state()
    checksum = 0.0
    start = time.perf_counter()
    for _ in range(repeats):
        hidden = np.zeros(64, dtype=np.float32)
        for obs in observations:
            if module.MODEL_KIND == "mlp":
                action = module.actor_mlp(state, obs)
            elif module.MODEL_KIND == "cfc":
                hidden = module.cfc_step(state, obs, hidden, timespan)
                action = module.actor_mlp(state, hidden)
            elif module.MODEL_KIND == "ltc":
                ltc_output, hidden = module.ltc_step(state, obs, hidden, timespan)
                action = module.actor_mlp(state, ltc_output)
            else:
                raise ValueError(f"Unsupported model kind: {module.MODEL_KIND}")
            checksum += float(np.dot(action.astype(np.float64), np.arange(1, 5, dtype=np.float64)))
    elapsed = time.perf_counter() - start
    return elapsed, checksum


def write_c_benchmark(model_dir: Path) -> Path:
    source_path = model_dir / "benchmark_controller.c"
    source_path.write_text(C_BENCHMARK_SOURCE)
    return source_path


def build_c_benchmark(model_dir: Path) -> Path:
    source_path = write_c_benchmark(model_dir)
    exe_path = model_dir / "benchmark_controller"
    subprocess.run(
        [
            "gcc",
            "-std=c99",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Wno-unused-function",
            str(source_path),
            str(model_dir / "nn_operations.c"),
            str(model_dir / "nn_parameters.c"),
            "-lm",
            "-o",
            str(exe_path),
        ],
        check=True,
    )
    return exe_path


def parse_c_output(output: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for line in output.splitlines():
        key, value = line.split(maxsplit=1)
        values[key] = float(value)
    return values


def c_loop(
    model_dir: Path,
    observations: np.ndarray,
    repeats: int,
    warmup_repeats: int,
    keep_artifacts: bool,
) -> tuple[float, int, float]:
    exe_path = build_c_benchmark(model_dir)
    obs_path = model_dir / "benchmark_observations.bin"
    observations.tofile(obs_path)
    try:
        result = subprocess.run(
            [
                str(exe_path),
                str(obs_path),
                str(observations.shape[0]),
                str(repeats),
                str(warmup_repeats),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    finally:
        if not keep_artifacts:
            for path in (exe_path, obs_path, model_dir / "benchmark_controller.c"):
                path.unlink(missing_ok=True)
    values = parse_c_output(result.stdout)
    return values["ns_per_call"], int(values["calls"]), values["checksum"]


def benchmark_model(
    model_dir: Path,
    steps: int | None,
    repeats: int | None,
    warmup_repeats: int,
    keep_artifacts: bool,
) -> BenchResult:
    module = import_compare_module(model_dir)
    if steps is None:
        steps = 20 if module.MODEL_KIND == "ltc" else 2000
    if repeats is None:
        repeats = 1 if module.MODEL_KIND == "ltc" else 50
    observations = make_observations(module.OBS_SIZE, steps)

    # Warm Python once so imports, allocations inside NumPy, and CPU frequency settling do not dominate.
    python_loop(module, observations[: min(8, steps)], 1)
    py_elapsed, py_checksum = python_loop(module, observations, repeats)
    calls = steps * repeats
    python_ns = py_elapsed * 1.0e9 / calls

    c_ns, c_calls, c_checksum = c_loop(
        model_dir,
        observations,
        repeats,
        warmup_repeats,
        keep_artifacts=keep_artifacts,
    )
    return BenchResult(
        name=model_dir.name,
        kind=module.MODEL_KIND,
        obs_size=module.OBS_SIZE,
        calls=c_calls,
        python_ns=python_ns,
        c_ns=c_ns,
        speedup=python_ns / c_ns,
        python_checksum=py_checksum,
        c_checksum=c_checksum,
    )


def model_dirs_from_args(args: argparse.Namespace) -> list[Path]:
    if args.all:
        return sorted(path for path in (PROJECT_ROOT / "C_codes").iterdir() if path.is_dir())
    return [args.model_dir]


def print_results(results: list[BenchResult]) -> None:
    print()
    print("| Model | Kind | Obs | Calls | Python us/call | Pure C us/call | Speedup | Checksum diff |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for result in results:
        checksum_diff = abs(result.python_checksum - result.c_checksum)
        print(
            f"| {result.name} | {result.kind} | {result.obs_size} | {result.calls} | "
            f"{result.python_ns / 1000.0:.3f} | {result.c_ns / 1000.0:.3f} | "
            f"{result.speedup:.1f}x | {checksum_diff:.6g} |"
        )
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Python actor code against pure C nn_control loops.")
    parser.add_argument("--model-dir", type=Path, default=Path("C_codes/recurrent_ppo_cfc_no_vel"))
    parser.add_argument("--all", action="store_true", help="Benchmark every folder under C_codes/.")
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Number of observations per repeat. Defaults: 2000 for MLP/CfC, 20 for LTC.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Measured repeats over the observation sequence. Defaults: 50 for MLP/CfC, 1 for LTC.",
    )
    parser.add_argument("--warmup-repeats", type=int, default=5, help="Warmup repeats for the C executable.")
    parser.add_argument("--keep-artifacts", action="store_true", help="Keep generated benchmark_controller files.")
    return parser.parse_args()


if __name__ == "__main__":
    parsed = parse_args()
    results = []
    for model_dir in model_dirs_from_args(parsed):
        print(f"Benchmarking {model_dir} ...", flush=True)
        results.append(
            benchmark_model(
                model_dir.resolve(),
                steps=parsed.steps,
                repeats=parsed.repeats,
                warmup_repeats=parsed.warmup_repeats,
                keep_artifacts=parsed.keep_artifacts,
            )
        )
    print_results(results)
