// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF

#define GROUP_SIZE 16
#define N_RATIOS 6

constant float ratios[N_RATIOS] = {0.76f, 0.82f, 0.88f, 0.94f, 1.00f, 1.06f};

kernel void find_row_max(global const float *weights, global float *row_max, uint cols) {
    size_t row = get_global_id(0);
    float maximum = 1e-12f;
    for (uint col = 0; col < cols; ++col) {
        maximum = fmax(maximum, fabs(weights[row * cols + col]));
    }
    row_max[row] = maximum;
}

kernel void score_groups(global const float *weights, global const float *row_max,
                         global float *errors, global uchar *candidates, uint groups) {
    size_t index = get_global_id(0);
    size_t row = index / (N_RATIOS * groups);
    uint ratio = (index / groups) % N_RATIOS;
    uint group = index % groups;
    size_t offset = (row * groups + group) * GROUP_SIZE;
    float scale = (row_max[row] * ratios[ratio]) / 112.0f;
    float best = INFINITY;
    uchar best_scale = 0;

    for (uint option = 0; option < GROUP_SIZE; ++option) {
        float step = fmax(scale * (float)(option + 1), 1e-18f);
        float error = 0.0f;
        for (uint i = 0; i < GROUP_SIZE; ++i) {
            float weight = weights[offset + i];
            float quant = clamp(rint(weight / step), -8.0f, 7.0f);
            float residual = weight - quant * step;
            error += residual * residual;
        }
        if (error < best) {
            best = error;
            best_scale = (uchar)option;
        }
    }
    errors[index] = best;
    candidates[index] = best_scale;
}

kernel void choose_rows(global const float *errors, global const float *row_max,
                        global uchar *row_ratios, global float *row_scales, uint groups) {
    size_t row = get_global_id(0);
    float best = INFINITY;
    uchar chosen = 0;
    for (uint ratio = 0; ratio < N_RATIOS; ++ratio) {
        float error = 0.0f;
        size_t offset = (row * N_RATIOS + ratio) * groups;
        for (uint group = 0; group < groups; ++group) {
            error += errors[offset + group];
        }
        if (error < best) {
            best = error;
            chosen = (uchar)ratio;
        }
    }
    row_ratios[row] = chosen;
    row_scales[row] = (row_max[row] * ratios[chosen]) / 112.0f;
}

kernel void write_quants(global const float *weights, global const uchar *candidates,
                         global const uchar *row_ratios, global const float *row_scales,
                         global uchar *quants, global uchar *scales, uint groups) {
    size_t index = get_global_id(0);
    size_t row = index / groups;
    uint group = index % groups;
    uchar chosen = candidates[(row * N_RATIOS + row_ratios[row]) * groups + group];
    scales[index] = chosen;
    float step = fmax(row_scales[row] * (float)(chosen + 1), 1e-18f);
    size_t offset = index * GROUP_SIZE;
    float16 values = vload16(0, weights + offset);
    float16 quantized = clamp(rint(values / step), -8.0f, 7.0f) + 8.0f;
    vstore16(convert_uchar16(quantized), 0, quants + offset);
}
