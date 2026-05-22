#include <stdio.h>
#include <stdlib.h>
#include "nn_operations.h"

int main(int argc, char **argv) {
    if (argc < OBS_SIZE + 1 || (argc - 1) % OBS_SIZE != 0) {
        fprintf(stderr, "Expected one or more observations, each with %d values.\n", OBS_SIZE);
        return 1;
    }

    int steps = (argc - 1) / OBS_SIZE;
    float obs[OBS_SIZE];
    float action[NUM_CONTROLS];
    nn_reset();

    for (int step = 0; step < steps; ++step) {
        for (int i = 0; i < OBS_SIZE; ++i) {
            obs[i] = strtof(argv[1 + step * OBS_SIZE + i], NULL);
        }
        nn_control(obs, action);
        for (int i = 0; i < NUM_CONTROLS; ++i) {
            printf("%.9f%s", action[i], i == NUM_CONTROLS - 1 ? "\n" : " ");
        }
    }
    return 0;
}
