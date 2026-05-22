#include "nn_operations.h"

static float sigmoidf_local(float x) {
    if (x >= 0.0f) {
        float z = expf(-x);
        return 1.0f / (1.0f + z);
    }
    float z = expf(x);
    return z / (1.0f + z);
}

static float softplusf_local(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

static float lecun_tanhf(float x) {
    return 1.7159f * tanhf(0.666f * x);
}

static void clip_action(float *action) {
    for (int i = 0; i < NUM_CONTROLS; ++i) {
        if (action[i] < -1.0f) action[i] = -1.0f;
        if (action[i] > 1.0f) action[i] = 1.0f;
    }
}

static void matvec(const float *x, float *y, const float *w, const float *b, int in_dim, int out_dim) {
    for (int o = 0; o < out_dim; ++o) {
        float acc = b ? b[o] : 0.0f;
        for (int i = 0; i < in_dim; ++i) {
            acc += w[o * in_dim + i] * x[i];
        }
        y[o] = acc;
    }
}

static void tanh_inplace(float *x, int n) {
    for (int i = 0; i < n; ++i) x[i] = tanhf(x[i]);
}


#define LTC_UNFOLDS 6
#define LTC_EPS 1.0e-8f
#define RECURRENT_TIMESPAN 0.01f

static float nn_state[HIDDEN_SIZE];

void nn_reset(void) {
    for (int i = 0; i < HIDDEN_SIZE; ++i) nn_state[i] = 0.0f;
}

static void ltc_step(const float *obs, float *ltc_output) {
    float mapped[OBS_SIZE];
    float sensory_num[HIDDEN_SIZE];
    float sensory_den[HIDDEN_SIZE];
    float next_state[HIDDEN_SIZE];
    for (int i = 0; i < OBS_SIZE; ++i) mapped[i] = obs[i] * lstm_actor_rnn_cell_input_w[i] + lstm_actor_rnn_cell_input_b[i];
    for (int j = 0; j < HIDDEN_SIZE; ++j) {
        sensory_num[j] = 0.0f;
        sensory_den[j] = 0.0f;
        for (int i = 0; i < OBS_SIZE; ++i) {
            int idx = i * HIDDEN_SIZE + j;
            float act = softplusf_local(lstm_actor_rnn_cell_sensory_w[idx]) * sigmoidf_local((mapped[i] - lstm_actor_rnn_cell_sensory_mu[idx]) * lstm_actor_rnn_cell_sensory_sigma[idx]);
            act *= lstm_actor_rnn_cell_sensory_sparsity_mask[idx];
            sensory_num[j] += act * lstm_actor_rnn_cell_sensory_erev[idx];
            sensory_den[j] += act;
        }
    }
    for (int i = 0; i < HIDDEN_SIZE; ++i) next_state[i] = nn_state[i];
    for (int unfold = 0; unfold < LTC_UNFOLDS; ++unfold) {
        float updated[HIDDEN_SIZE];
        for (int j = 0; j < HIDDEN_SIZE; ++j) {
            float rec_num = sensory_num[j];
            float rec_den = sensory_den[j];
            for (int i = 0; i < HIDDEN_SIZE; ++i) {
                int idx = i * HIDDEN_SIZE + j;
                float act = softplusf_local(lstm_actor_rnn_cell_w[idx]) * sigmoidf_local((next_state[i] - lstm_actor_rnn_cell_mu[idx]) * lstm_actor_rnn_cell_sigma[idx]);
                act *= lstm_actor_rnn_cell_sparsity_mask[idx];
                rec_num += act * lstm_actor_rnn_cell_erev[idx];
                rec_den += act;
            }
            float gleak = softplusf_local(lstm_actor_rnn_cell_gleak[j]);
            float cm_t = softplusf_local(lstm_actor_rnn_cell_cm[j]) / (RECURRENT_TIMESPAN / (float)LTC_UNFOLDS);
            float numerator = cm_t * next_state[j] + gleak * lstm_actor_rnn_cell_vleak[j] + rec_num;
            float denominator = cm_t + gleak + rec_den;
            updated[j] = numerator / (denominator + LTC_EPS);
        }
        for (int j = 0; j < HIDDEN_SIZE; ++j) next_state[j] = updated[j];
    }
    for (int j = 0; j < HIDDEN_SIZE; ++j) {
        nn_state[j] = next_state[j];
        ltc_output[j] = next_state[j] * lstm_actor_rnn_cell_output_w[j] + lstm_actor_rnn_cell_output_b[j];
    }
}

void nn_control(const float *obs, float *action) {
    float ltc_output[HIDDEN_SIZE];
    float buf_a[64];
    float buf_b[64];
    ltc_step(obs, ltc_output);
    const float *current = ltc_output;
    float *next = buf_a;
    matvec(current, next, mlp_extractor_policy_net_0_weight, mlp_extractor_policy_net_0_bias, 64, 64);
    tanh_inplace(next, 64);
    current = next;
    next = (next == buf_a) ? buf_b : buf_a;
    matvec(current, next, mlp_extractor_policy_net_2_weight, mlp_extractor_policy_net_2_bias, 64, 64);
    tanh_inplace(next, 64);
    matvec(next, action, action_net_weight, action_net_bias, HIDDEN_SIZE, NUM_CONTROLS);
    clip_action(action);
}
