# recurrent_ppo_ltc_baseline_lr_3e-4 C Export

Checkpoint: `Quadcopter3DGatesGym-v0/recurrent_ppo_ltc_baseline_lr_3e-4/recurrent_ppo_ltc_baseline_lr_3e-4_89600000_steps.zip`

Model kind: `ltc`

Observation size: `20`

Action size: `4`

This export implements deterministic actor inference:

```c
void nn_reset(void);
void nn_control(const float *obs, float *action);
```

Call `nn_reset()` before a new trajectory for recurrent models. The output action is clipped to the SB3 action range `[-1, 1]`.

Build smoke test:

```sh
gcc -std=c99 -Wall -Wextra test_controller.c nn_operations.c nn_parameters.c -lm -o test_controller
./test_controller
```

Compare C against Python:

```sh
/home/gustavokpc/Documents/ESTAG/RL_DroneControl/.venv/bin/python compare_python_c.py
```

Policy kwargs:

```text
{'features_extractor_class': <class 'stable_baselines3.common.torch_layers.FlattenExtractor'>, 'share_features_extractor': True, 'normalize_images': False, 'shared_lstm': False, 'enable_critic_lstm': False, 'lstm_hidden_size': 64, 'cfc_timespan': 0.01, 'cfc_kwargs': {'mixed_memory': False}, 'max_log_std': 1000.0}
```
