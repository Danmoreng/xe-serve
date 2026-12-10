// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

use std::{slice, thread};

#[cfg(feature = "opencl")]
mod quantize_gemma4_rtn_opencl;

const GROUP_SIZE: usize = 16;
const RATIOS: [f32; 6] = [0.76, 0.82, 0.88, 0.94, 1.00, 1.06];

fn solve_row(weights: &[f32], row_scale: &mut f32, quants: &mut [u8], scales: &mut [u8]) {
    let row_max = weights.iter().map(|w| w.abs()).fold(1e-12, f32::max);
    let mut best_row_error = f32::MAX;
    let mut trial_quants = vec![0; weights.len()];
    let mut trial_scales = vec![0; scales.len()];

    for ratio in RATIOS {
        let scale = (row_max * ratio) / 112.0;
        let steps: [f32; GROUP_SIZE] = std::array::from_fn(|i| (scale * (i + 1) as f32).max(1e-18));
        let mut row_error = 0.0;
        for (group_index, (group, trial_group)) in weights
            .chunks_exact(GROUP_SIZE)
            .zip(trial_quants.chunks_exact_mut(GROUP_SIZE))
            .enumerate()
        {
            let mut best_group_error = f32::MAX;
            for (scale_index, step) in steps.iter().copied().enumerate() {
                let mut candidates = [0.0; GROUP_SIZE];
                let mut errors = [0.0; GROUP_SIZE];
                for (i, weight) in group.iter().copied().enumerate() {
                    let quant = (weight / step).round_ties_even().clamp(-8.0, 7.0);
                    let residual = weight - quant * step;
                    candidates[i] = quant;
                    errors[i] = residual * residual;
                }
                let error: f32 = errors.iter().sum();
                if error < best_group_error {
                    best_group_error = error;
                    trial_scales[group_index] = scale_index as u8;
                    for (dst, quant) in trial_group.iter_mut().zip(candidates) {
                        *dst = (quant + 8.0) as u8;
                    }
                }
            }
            row_error += best_group_error;
        }
        if row_error < best_row_error {
            best_row_error = row_error;
            *row_scale = scale;
            quants.copy_from_slice(&trial_quants);
            scales.copy_from_slice(&trial_scales);
        }
    }
}

/// # Safety
/// The caller supplies aligned contiguous buffers of the lengths implied by
/// `rows` and `cols`. Writable buffers must not overlap any other buffer.
#[no_mangle]
pub unsafe extern "C" fn xe_gemma4_rtn_g16(
    weights: *const f32,
    row_scales: *mut f32,
    quants: *mut u8,
    scales: *mut u8,
    rows: usize,
    cols: usize,
    threads: usize,
) {
    let groups = cols / GROUP_SIZE;
    let weights = unsafe { slice::from_raw_parts(weights, rows * cols) };
    let row_scales = unsafe { slice::from_raw_parts_mut(row_scales, rows) };
    let quants = unsafe { slice::from_raw_parts_mut(quants, rows * cols) };
    let scales = unsafe { slice::from_raw_parts_mut(scales, rows * groups) };
    let batch_rows = rows.div_ceil(threads.clamp(1, rows));

    thread::scope(|scope| {
        let batches = weights
            .chunks(batch_rows * cols)
            .zip(row_scales.chunks_mut(batch_rows))
            .zip(quants.chunks_mut(batch_rows * cols))
            .zip(scales.chunks_mut(batch_rows * groups));
        for (((weights, row_scales), quants), scales) in batches {
            scope.spawn(move || {
                for (((row, row_scale), quants), scales) in weights
                    .chunks_exact(cols)
                    .zip(row_scales)
                    .zip(quants.chunks_exact_mut(cols))
                    .zip(scales.chunks_exact_mut(groups))
                {
                    solve_row(row, row_scale, quants, scales);
                }
            });
        }
    });
}
