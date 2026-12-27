// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Thin translation unit compiling all XeFITQ v4.0/v4.1 runtime headers with full Level-Zero types
// and exposing lightweight out-of-line helpers linked into xe-serve.

#include "prefill_precision.hpp"
#include "safetensors.hpp"
#include "xefitq_v4_dispatch.hpp"
#include "xefitq_v4_format.hpp"
#include "xefitq_v4_loader.hpp"
#include "xefitq_v4_lora.hpp"
#include "xefitq_v4_moe_slab.hpp"
#include "xefitq_v4_zipf_lmhead.hpp"

#include <cstdio>

namespace xe2 {

const char* xefitq_v4_route_name(XeFitqV4Route r) noexcept {
    switch (r) {
        case XeFitqV4Route::DecodeM1:          return "decode_m1";
        case XeFitqV4Route::VerifyXmxM2_16:    return "verify_xmx_m2_16";
        case XeFitqV4Route::DirectRegM16_32:   return "direct_reg_m16_32";
        case XeFitqV4Route::L2StripS8S8:       return "l2_strip_s8s8";
        case XeFitqV4Route::ExactFp16:         return "exact_fp16";
        case XeFitqV4Route::DirectRegBatchXmx: return "direct_reg_batch_xmx";
    }
    return "unknown";
}

bool xefitq_v4_probe_kernels(L0Runtime& l0, const std::string& kernel_dir, XeFitqV4Kernels& out) {
    return out.try_load(l0, kernel_dir);
}

void xefitq_v4_log_env_rollbacks(const XeFitqV4EnvFlags& env) {
    if (env.no_fuse || env.no_verify_xmx || env.no_batch_xmx || env.prefill_fp16 || env.lora_no_double) {
        std::fprintf(stderr,
                     "[KroQ] active diagnostic rollbacks: no_fuse=%d no_verify_xmx=%d no_batch_xmx=%d "
                     "prefill_fp16=%d lora_no_double=%d\n",
                     env.no_fuse ? 1 : 0, env.no_verify_xmx ? 1 : 0, env.no_batch_xmx ? 1 : 0,
                     env.prefill_fp16 ? 1 : 0, env.lora_no_double ? 1 : 0);
    }
}

} // namespace xe2
