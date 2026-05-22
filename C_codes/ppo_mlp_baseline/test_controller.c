#include <stdio.h>
#include "nn_operations.h"

int main(void) {
    float obs[OBS_SIZE] = {0};
    float action[NUM_CONTROLS] = {0};
    nn_reset();
    nn_control(obs, action);
    for (int i = 0; i < NUM_CONTROLS; ++i) {
        printf("%s%.9g", i == 0 ? "" : " ", action[i]);
    }
    printf("\n");
    return 0;
}
