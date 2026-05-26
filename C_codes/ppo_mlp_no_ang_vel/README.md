# ppo_mlp_no_ang_vel C Export

Checkpoint: `Quadcopter3DGatesGym-v0/ppo_mlp_no_ang_vel/ppo_mlp_no_ang_vel_400000000_steps.zip`

Model kind: `mlp`

Observation size: `17`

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
{'net_arch': {'activation_fn': <class 'torch.nn.modules.activation.ReLU'>, 'pi': [64, 64, 64], 'vf': [64, 64, 64], 'log_std_init': 0.0}, 'max_log_std': 1000.0}
```
