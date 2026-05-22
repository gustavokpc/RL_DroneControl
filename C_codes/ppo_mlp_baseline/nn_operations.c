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


void nn_reset(void) { }

void nn_control(const float *obs, float *action) {
    float buf_a[64];
    float buf_b[64];
    const float *current = obs;
    float *next = buf_a;
    matvec(current, next, mlp_extractor_policy_net_0_weight, mlp_extractor_policy_net_0_bias, 20, 64);
    tanh_inplace(next, 64);
    current = next;
    next = (next == buf_a) ? buf_b : buf_a;
    matvec(current, next, mlp_extractor_policy_net_2_weight, mlp_extractor_policy_net_2_bias, 64, 64);
    tanh_inplace(next, 64);
    current = next;
    next = (next == buf_a) ? buf_b : buf_a;
    matvec(current, next, mlp_extractor_policy_net_4_weight, mlp_extractor_policy_net_4_bias, 64, 64);
    tanh_inplace(next, 64);
    matvec(next, action, action_net_weight, action_net_bias, 64, NUM_CONTROLS);
    clip_action(action);
}
