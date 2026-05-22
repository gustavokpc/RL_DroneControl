/*
File: nn_parameters.h
Generated from: Quadcopter3DGatesGym-v0/ppo_mlp_no_ang_vel/ppo_mlp_no_ang_vel_400000000_steps.zip
Model kind: mlp
Input: raw RL observation vector used by the Stable-Baselines3 policy.
*/
#ifndef PPO_MLP_NO_ANG_VEL_NN_PARAMETERS_H
#define PPO_MLP_NO_ANG_VEL_NN_PARAMETERS_H

#define OBS_SIZE 17
#define NUM_CONTROLS 4

/* All tensors from policy.pth, flattened in PyTorch row-major order. */
/* log_std: (4,) */
extern const float log_std[4];
/* mlp_extractor.policy_net.0.weight: (64, 17) */
extern const float mlp_extractor_policy_net_0_weight[1088];
/* mlp_extractor.policy_net.0.bias: (64,) */
extern const float mlp_extractor_policy_net_0_bias[64];
/* mlp_extractor.policy_net.2.weight: (64, 64) */
extern const float mlp_extractor_policy_net_2_weight[4096];
/* mlp_extractor.policy_net.2.bias: (64,) */
extern const float mlp_extractor_policy_net_2_bias[64];
/* mlp_extractor.policy_net.4.weight: (64, 64) */
extern const float mlp_extractor_policy_net_4_weight[4096];
/* mlp_extractor.policy_net.4.bias: (64,) */
extern const float mlp_extractor_policy_net_4_bias[64];
/* mlp_extractor.value_net.0.weight: (64, 17) */
extern const float mlp_extractor_value_net_0_weight[1088];
/* mlp_extractor.value_net.0.bias: (64,) */
extern const float mlp_extractor_value_net_0_bias[64];
/* mlp_extractor.value_net.2.weight: (64, 64) */
extern const float mlp_extractor_value_net_2_weight[4096];
/* mlp_extractor.value_net.2.bias: (64,) */
extern const float mlp_extractor_value_net_2_bias[64];
/* mlp_extractor.value_net.4.weight: (64, 64) */
extern const float mlp_extractor_value_net_4_weight[4096];
/* mlp_extractor.value_net.4.bias: (64,) */
extern const float mlp_extractor_value_net_4_bias[64];
/* action_net.weight: (4, 64) */
extern const float action_net_weight[256];
/* action_net.bias: (4,) */
extern const float action_net_bias[4];
/* value_net.weight: (1, 64) */
extern const float value_net_weight[64];
/* value_net.bias: (1,) */
extern const float value_net_bias[1];

#endif /* PPO_MLP_NO_ANG_VEL_NN_PARAMETERS_H */
