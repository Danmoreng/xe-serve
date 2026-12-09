// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

use std::{ptr, slice, sync::Mutex};

use opencl3::{
    command_queue::CommandQueue,
    context::Context,
    device::{get_all_devices, Device, CL_DEVICE_TYPE_GPU},
    kernel::{ExecuteKernel, Kernel},
    memory::{Buffer, CL_MEM_READ_ONLY, CL_MEM_READ_WRITE, CL_MEM_WRITE_ONLY},
    program::Program,
    types::{cl_mem_flags, CL_BLOCKING},
};

use super::{GROUP_SIZE, RATIOS};

struct Solver {
    find_row_max: Kernel,
    score_groups: Kernel,
    choose_rows: Kernel,
    write_quants: Kernel,
    queue: CommandQueue,
    context: Context,
}

impl Solver {
    fn new(index: usize) -> Result<Self, Box<dyn std::error::Error>> {
        let devices = get_all_devices(CL_DEVICE_TYPE_GPU)?;
        let device = Device::new(*devices.get(index).ok_or("OpenCL GPU index out of range")?);
        let context = Context::from_device(&device)?;
        let queue = CommandQueue::create_default(&context, 0)?;
        let program = Program::create_and_build_from_source(
            &context,
            include_str!("quantize_gemma4_rtn.cl"),
            "-cl-std=CL1.2 -cl-fp32-correctly-rounded-divide-sqrt",
        )?;
        let solver = Self {
            find_row_max: Kernel::create(&program, "find_row_max")?,
            score_groups: Kernel::create(&program, "score_groups")?,
            choose_rows: Kernel::create(&program, "choose_rows")?,
            write_quants: Kernel::create(&program, "write_quants")?,
            queue,
            context,
        };
        eprintln!("Rust RTN OpenCL device {index}: {}", device.name()?);
        Ok(solver)
    }

    fn buffer<T>(&self, len: usize, flags: cl_mem_flags) -> opencl3::Result<Buffer<T>> {
        unsafe { Buffer::create(&self.context, flags, len, ptr::null_mut()) }
    }

    fn solve(
        &self,
        input: &[f32],
        row_scales: &mut [f32],
        quants: &mut [u8],
        scales: &mut [u8],
        cols: u32,
    ) -> opencl3::Result<()> {
        let rows = row_scales.len();
        let groups = cols / GROUP_SIZE as u32;
        let trials = scales.len() * RATIOS.len();
        let mut weights = self.buffer(input.len(), CL_MEM_READ_ONLY)?;
        let row_max = self.buffer::<f32>(rows, CL_MEM_READ_WRITE)?;
        let errors = self.buffer::<f32>(trials, CL_MEM_READ_WRITE)?;
        let candidates = self.buffer::<u8>(trials, CL_MEM_READ_WRITE)?;
        let row_ratios = self.buffer::<u8>(rows, CL_MEM_READ_WRITE)?;
        let output_row_scales = self.buffer(rows, CL_MEM_READ_WRITE)?;
        let output_quants = self.buffer(quants.len(), CL_MEM_WRITE_ONLY)?;
        let output_scales = self.buffer(scales.len(), CL_MEM_WRITE_ONLY)?;

        // The queue is in-order; the final blocking reads complete all four kernels.
        unsafe {
            self.queue
                .enqueue_write_buffer(&mut weights, CL_BLOCKING, 0, input, &[])?;
            ExecuteKernel::new(&self.find_row_max)
                .set_arg(&weights)
                .set_arg(&row_max)
                .set_arg(&cols)
                .set_global_work_size(rows)
                .enqueue_nd_range(&self.queue)?;
            ExecuteKernel::new(&self.score_groups)
                .set_arg(&weights)
                .set_arg(&row_max)
                .set_arg(&errors)
                .set_arg(&candidates)
                .set_arg(&groups)
                .set_global_work_size(trials)
                .enqueue_nd_range(&self.queue)?;
            ExecuteKernel::new(&self.choose_rows)
                .set_arg(&errors)
                .set_arg(&row_max)
                .set_arg(&row_ratios)
                .set_arg(&output_row_scales)
                .set_arg(&groups)
                .set_global_work_size(rows)
                .enqueue_nd_range(&self.queue)?;
            ExecuteKernel::new(&self.write_quants)
                .set_arg(&weights)
                .set_arg(&candidates)
                .set_arg(&row_ratios)
                .set_arg(&output_row_scales)
                .set_arg(&output_quants)
                .set_arg(&output_scales)
                .set_arg(&groups)
                .set_global_work_size(scales.len())
                .enqueue_nd_range(&self.queue)?;
            self.queue
                .enqueue_read_buffer(&output_row_scales, CL_BLOCKING, 0, row_scales, &[])?;
            self.queue
                .enqueue_read_buffer(&output_quants, CL_BLOCKING, 0, quants, &[])?;
            self.queue
                .enqueue_read_buffer(&output_scales, CL_BLOCKING, 0, scales, &[])?;
        }
        Ok(())
    }
}

#[no_mangle]
extern "C" fn xe_gemma4_rtn_opencl_init(index: usize) -> *mut Mutex<Solver> {
    match Solver::new(index) {
        Ok(solver) => Box::into_raw(Box::new(Mutex::new(solver))),
        Err(error) => {
            eprintln!("Rust RTN OpenCL initialization failed: {error}");
            ptr::null_mut()
        }
    }
}

#[no_mangle]
unsafe extern "C" fn xe_gemma4_rtn_opencl_free(solver: *mut Mutex<Solver>) {
    drop(unsafe { Box::from_raw(solver) });
}

#[no_mangle]
unsafe extern "C" fn xe_gemma4_rtn_opencl_solve(
    solver: *const Mutex<Solver>,
    weights: *const f32,
    row_scales: *mut f32,
    quants: *mut u8,
    scales: *mut u8,
    rows: usize,
    cols: u32,
) -> i32 {
    let cols_usize = cols as usize;
    // The Python caller keeps all buffers initialized and alive, with no aliasing.
    let result = unsafe { &*solver }
        .lock()
        .map_err(|error| error.to_string())
        .and_then(|solver| unsafe {
            solver
                .solve(
                    slice::from_raw_parts(weights, rows * cols_usize),
                    slice::from_raw_parts_mut(row_scales, rows),
                    slice::from_raw_parts_mut(quants, rows * cols_usize),
                    slice::from_raw_parts_mut(scales, rows * (cols_usize / GROUP_SIZE)),
                    cols,
                )
                .map_err(|error| error.to_string())
        });
    if let Err(error) = result {
        eprintln!("Rust RTN OpenCL execution failed: {error}");
        return 1;
    }
    0
}
