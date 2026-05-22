# RL C Exports

Each subfolder contains a deterministic C actor export for one RL experiment.

Selection rule: if `folder/folder.zip` exists it is used; otherwise the largest `*_steps.zip` checkpoint in that folder is used.

| Folder | Checkpoint |
| --- | --- |
| `ppo_mlp_baseline` | `Quadcopter3DGatesGym-v0/ppo_mlp_baseline/ppo_mlp_baseline.zip` |
| `ppo_mlp_no_ang_vel` | `Quadcopter3DGatesGym-v0/ppo_mlp_no_ang_vel/ppo_mlp_no_ang_vel_400000000_steps.zip` |
| `ppo_mlp_no_vel` | `Quadcopter3DGatesGym-v0/ppo_mlp_no_vel/ppo_mlp_baseline_400000000_steps.zip` |
| `recurrent_ppo_cfc_baseline` | `Quadcopter3DGatesGym-v0/recurrent_ppo_cfc_baseline/recurrent_ppo_cfc_baseline.zip` |
| `recurrent_ppo_cfc_no_ang_vel` | `Quadcopter3DGatesGym-v0/recurrent_ppo_cfc_no_ang_vel/recurrent_ppo_cfc_no_ang_vel.zip` |
| `recurrent_ppo_cfc_no_vel` | `Quadcopter3DGatesGym-v0/recurrent_ppo_cfc_no_vel/recurrent_ppo_cfc_no_vel.zip` |
| `recurrent_ppo_ltc_baseline_lr_3e-4` | `Quadcopter3DGatesGym-v0/recurrent_ppo_ltc_baseline_lr_3e-4/recurrent_ppo_ltc_baseline_lr_3e-4_89600000_steps.zip` |
| `recurrent_ppo_ltc_no_ang_vel` | `Quadcopter3DGatesGym-v0/recurrent_ppo_ltc_no_ang_vel/recurrent_ppo_ltc_no_ang_vel.zip` |
| `recurrent_ppo_ltc_no_vel` | `Quadcopter3DGatesGym-v0/recurrent_ppo_ltc_no_vel/recurrent_ppo_ltc_no_vel.zip` |

Common interface:

```c
void nn_reset(void);
void nn_control(const float *obs, float *action);
```

The generated code exports all tensors from `policy.pth`, but `nn_control` uses only the deterministic actor path.

Each folder also has:

- `run_controller.c`: command-line wrapper for one or more observations.
- `compare_python_c.py`: compiles `run_controller.c`, runs the C actor, and compares it with a Python implementation loaded from the original checkpoint.
