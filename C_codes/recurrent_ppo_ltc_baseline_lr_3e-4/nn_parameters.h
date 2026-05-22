/*
File: nn_parameters.h
Generated from: Quadcopter3DGatesGym-v0/recurrent_ppo_ltc_baseline_lr_3e-4/recurrent_ppo_ltc_baseline_lr_3e-4_89600000_steps.zip
Model kind: ltc
Input: raw RL observation vector used by the Stable-Baselines3 policy.
*/
#ifndef RECURRENT_PPO_LTC_BASELINE_LR_3E_4_NN_PARAMETERS_H
#define RECURRENT_PPO_LTC_BASELINE_LR_3E_4_NN_PARAMETERS_H

#define OBS_SIZE 20
#define NUM_CONTROLS 4
#define HIDDEN_SIZE 64

/* All tensors from policy.pth, flattened in PyTorch row-major order. */
/* log_std: (4,) */
extern const float log_std[4];
/* mlp_extractor.policy_net.0.weight: (64, 64) */
extern const float mlp_extractor_policy_net_0_weight[4096];
/* mlp_extractor.policy_net.0.bias: (64,) */
extern const float mlp_extractor_policy_net_0_bias[64];
/* mlp_extractor.policy_net.2.weight: (64, 64) */
extern const float mlp_extractor_policy_net_2_weight[4096];
/* mlp_extractor.policy_net.2.bias: (64,) */
extern const float mlp_extractor_policy_net_2_bias[64];
/* mlp_extractor.value_net.0.weight: (64, 64) */
extern const float mlp_extractor_value_net_0_weight[4096];
/* mlp_extractor.value_net.0.bias: (64,) */
extern const float mlp_extractor_value_net_0_bias[64];
/* mlp_extractor.value_net.2.weight: (64, 64) */
extern const float mlp_extractor_value_net_2_weight[4096];
/* mlp_extractor.value_net.2.bias: (64,) */
extern const float mlp_extractor_value_net_2_bias[64];
/* action_net.weight: (4, 64) */
extern const float action_net_weight[256];
/* action_net.bias: (4,) */
extern const float action_net_bias[4];
/* value_net.weight: (1, 64) */
extern const float value_net_weight[64];
/* value_net.bias: (1,) */
extern const float value_net_bias[1];
/* lstm_actor.rnn_cell.gleak: (64,) */
extern const float lstm_actor_rnn_cell_gleak[64];
/* lstm_actor.rnn_cell.vleak: (64,) */
extern const float lstm_actor_rnn_cell_vleak[64];
/* lstm_actor.rnn_cell.cm: (64,) */
extern const float lstm_actor_rnn_cell_cm[64];
/* lstm_actor.rnn_cell.sigma: (64, 64) */
extern const float lstm_actor_rnn_cell_sigma[4096];
/* lstm_actor.rnn_cell.mu: (64, 64) */
extern const float lstm_actor_rnn_cell_mu[4096];
/* lstm_actor.rnn_cell.w: (64, 64) */
extern const float lstm_actor_rnn_cell_w[4096];
/* lstm_actor.rnn_cell.erev: (64, 64) */
extern const float lstm_actor_rnn_cell_erev[4096];
/* lstm_actor.rnn_cell.sensory_sigma: (20, 64) */
extern const float lstm_actor_rnn_cell_sensory_sigma[1280];
/* lstm_actor.rnn_cell.sensory_mu: (20, 64) */
extern const float lstm_actor_rnn_cell_sensory_mu[1280];
/* lstm_actor.rnn_cell.sensory_w: (20, 64) */
extern const float lstm_actor_rnn_cell_sensory_w[1280];
/* lstm_actor.rnn_cell.sensory_erev: (20, 64) */
extern const float lstm_actor_rnn_cell_sensory_erev[1280];
/* lstm_actor.rnn_cell.sparsity_mask: (64, 64) */
extern const float lstm_actor_rnn_cell_sparsity_mask[4096];
/* lstm_actor.rnn_cell.sensory_sparsity_mask: (20, 64) */
extern const float lstm_actor_rnn_cell_sensory_sparsity_mask[1280];
/* lstm_actor.rnn_cell.input_w: (20,) */
extern const float lstm_actor_rnn_cell_input_w[20];
/* lstm_actor.rnn_cell.input_b: (20,) */
extern const float lstm_actor_rnn_cell_input_b[20];
/* lstm_actor.rnn_cell.output_w: (64,) */
extern const float lstm_actor_rnn_cell_output_w[64];
/* lstm_actor.rnn_cell.output_b: (64,) */
extern const float lstm_actor_rnn_cell_output_b[64];
/* critic.0.weight: (64, 20) */
extern const float critic_0_weight[1280];
/* critic.0.bias: (64,) */
extern const float critic_0_bias[64];
/* critic.2.weight: (64, 64) */
extern const float critic_2_weight[4096];
/* critic.2.bias: (64,) */
extern const float critic_2_bias[64];
/* critic.4.weight: (64, 64) */
extern const float critic_4_weight[4096];
/* critic.4.bias: (64,) */
extern const float critic_4_bias[64];

#endif /* RECURRENT_PPO_LTC_BASELINE_LR_3E_4_NN_PARAMETERS_H */
