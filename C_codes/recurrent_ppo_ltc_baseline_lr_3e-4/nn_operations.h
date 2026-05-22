#ifndef RECURRENT_PPO_LTC_BASELINE_LR_3E_4_NN_OPERATIONS_H
#define RECURRENT_PPO_LTC_BASELINE_LR_3E_4_NN_OPERATIONS_H

#include <math.h>
#include "nn_parameters.h"

void nn_reset(void);
void nn_control(const float *obs, float *action);

#endif /* RECURRENT_PPO_LTC_BASELINE_LR_3E_4_NN_OPERATIONS_H */
