#ifndef PPO_MLP_BASELINE_NN_OPERATIONS_H
#define PPO_MLP_BASELINE_NN_OPERATIONS_H

#include <math.h>
#include "nn_parameters.h"

void nn_reset(void);
void nn_control(const float *obs, float *action);

#endif /* PPO_MLP_BASELINE_NN_OPERATIONS_H */
