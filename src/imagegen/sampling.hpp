// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xe2::imagegen {

inline constexpr std::string_view scheduler_names[]{
    "ideogram4", "simple", "sgm_uniform", "karras", "exponential", "ddim_uniform",
    "beta", "normal", "linear_quadratic", "kl_optimal", "custom"
};
inline constexpr std::string_view sampler_names[]{
    "euler", "ddim", "heun", "midpoint", "heunpp2", "dpm_2", "euler_ancestral",
    "dpm_2_ancestral", "dpmpp_2s_ancestral", "dpmpp_2m", "dpmpp_2m_sde",
    "dpmpp_2m_sde_heun", "dpmpp_3m_sde", "exp_heun_2_x0", "lcm", "ipndm",
    "ab3", "lms", "gradient_estimation", "dpmpp_sde", "exp_heun_2_x0_sde", "seeds_2", "seeds_3",
    "res_multistep", "res_multistep_ancestral", "ddpm", "ipndm_v", "deis", "er_sde", "dpm_fast",
    "sa_solver", "sa_solver_pece", "uni_pc", "uni_pc_bh2",
    "euler_cfg_pp", "euler_ancestral_cfg_pp", "dpmpp_2s_ancestral_cfg_pp", "dpmpp_2m_cfg_pp",
    "cfgpp_ud10_ab", "res_multistep_cfg_pp", "res_multistep_ancestral_cfg_pp",
    "gradient_estimation_cfg_pp", "dpm_adaptive",
    "dpmpp_sde_gpu", "dpmpp_2m_sde_gpu", "dpmpp_2m_sde_heun_gpu", "dpmpp_3m_sde_gpu"
};

struct SamplingOptions {
    std::string scheduler = "ideogram4", sampler = "euler";
    int steps = 12, width = 1024, height = 1024;
    double mu = 1.25, std = 2.25, alpha = 0.25, denoise = 1, eta = 1, s_noise = 1;
    std::vector<float> sigmas; // Custom grid, including the terminal zero.
    // Default additive noise follows Torch CPU. Select B70/XPU Philox for
    // device-side Comfy samplers. Brownian variants select by *_gpu suffix.
    bool xpu_noise = false;
};

struct SamplingPlan {
    std::vector<float> sigmas;      // Initial noise multiplier, then step targets.
    std::vector<float> eval_sigmas; // Ordered model times, first triple for adaptive.
    std::string sampler;
    float eta = 1, s_noise = 1;
    bool xpu_noise = false;
};

// ComfyUI BasicScheduler (or Ideogram4Scheduler) feeding SamplerCustom.
// As in ComfyUI, DPM Fast and adaptive integrate to the last positive
// grid point on their own time meshes. The input grid remains available.
SamplingPlan make_sampling_plan(const SamplingOptions& options);

// The caller initializes the packed FP32 latent with sigmas.front() * noise.
// Write Ideogram's raw velocity v for each callback. CONST predicts x0 = x + s*v.
// An optional supply of packed standard normals permits deterministic replay.
using Velocity = std::function<void(std::size_t eval, std::span<const float> x, std::span<float> v)>;
using DrawNoise = std::function<void(std::span<float>)>;
// CFG++ consumes the guided and unconditional raw predictions separately.
// evaluate() runs first. uncond() may return its cached negative branch.
inline bool requires_uncond(std::string_view sampler) {
    return sampler.ends_with("_cfg_pp") || sampler == "cfgpp_ud10_ab";
}
void integrate(const SamplingPlan& plan, std::span<float> latent, std::uint64_t seed,
               const Velocity& evaluate, const DrawNoise& draw = {}, const Velocity& uncond = {});

// DPM adaptive exposes three evaluation times at the start of each trial.
// Only the first trial can be scheduled before seeing the model outputs.
using AdaptiveVelocity = std::function<void(std::size_t eval, std::span<const float> trial_sigmas,
                                           std::span<const float> x, std::span<float> v)>;
void integrate_adaptive(const SamplingPlan&, std::span<float> latent, const AdaptiveVelocity& evaluate);

} // namespace xe2::imagegen
