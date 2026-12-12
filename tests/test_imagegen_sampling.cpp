// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "imagegen/sampling.hpp"
#include "imagegen/prompt.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace xe2::imagegen;
using Vec = std::vector<float>;

void check(bool ok, const std::string& field) {
    if (!ok) throw std::runtime_error("sampling check failed: " + field);
}

void near(double value, double expected, double tolerance, const std::string& field) {
    if (!(std::abs(value - expected) <= tolerance))
        throw std::runtime_error(field + ": got " + std::to_string(value) + ", expected " + std::to_string(expected));
}

template<class Fn> void rejects(Fn fn) {
    try { fn(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("expected rejection");
}

double moment(const Vec& v) {
    double sum = 0;
    for (std::size_t i = 0; i < v.size(); ++i) sum += double(i+1)*v[i];
    return sum;
}

void emit(const Vec& v) {
    std::cout << '[';
    for (std::size_t i = 0; i < v.size(); ++i) std::cout << (i?",":"") << v[i];
    std::cout << ']';
}

void test_grids(bool dump) {
    // ComfyUI 35415ae, Ideogram4Scheduler and all nine BasicScheduler
    // choices. Compare the complete default table and each grid's moment.
    const Vec preset{0.9998766184f,0.9910606146f,0.9775393009f,0.9574736953f,0.9286218882f,
        0.8879566789f,0.8315389752f,0.7545650601f,0.6519080997f,0.5197326541f,0.3589038551f,0.1801748723f,0};
    check(make_sampling_plan({}).sigmas == preset, "default Ideogram4Scheduler");
    struct Grid { const char* name; double expected; };
    for (Grid g : {Grid{"ideogram4",48.74719366}, {"simple",30.36199972}, {"sgm_uniform",30.38100035},
            {"karras",6.90874636}, {"exponential",4.58228058}, {"ddim_uniform",23.89399992},
            {"beta",28.50100006}, {"normal",26.05200011}, {"linear_quadratic",59.51944488},
            {"kl_optimal",22.21747586}}) {
        SamplingOptions o;
        o.scheduler = g.name;
        const auto initial = make_sampling_plan(o);
        check(initial.sigmas.size() == 13 && initial.eval_sigmas == Vec(initial.sigmas.begin(),
              initial.sigmas.end()-1), g.name);
        near(moment(initial.sigmas), g.expected, 2e-5, g.name);
        for (auto [steps, denoise] : {std::pair{12,1.0}, {7,0.61}, {31,0.25}, {200,1.0}, {12,0.012}}) {
            o.steps = steps;
            o.denoise = denoise;
            o.mu = -0.75;
            o.std = 1.5;
            o.alpha = 0.75;
            o.width = 1536;
            o.height = 768;
            const auto v = make_sampling_plan(o).sigmas;
            check(!v.empty() && v.back() == 0 && v.size() <= std::size_t(steps+1), g.name);
            if (dump) {
                std::cout << "[\"grid\",\"" << g.name << "\"," << steps << ',' << denoise << ',';
                emit(v);
                std::cout << "]\n";
            }
        }
        o.steps = 1;
        o.denoise = 1;
        if (o.scheduler == "kl_optimal") rejects([&]{ make_sampling_plan(o); });
        else check(make_sampling_plan(o).sigmas.size() == 2, "one-step grid");
    }
}

void test_methods(bool dump) {
    // Frozen small, model-free trajectories from ComfyUI's CONST samplers.
    // The local midpoint variant uses the classical explicit second order rule.
    struct Example { const char* method; std::size_t calls; double time_moment, result; };
    constexpr Example examples[]{
        {"euler",6,8,0.757642031}, {"ddim",6,8,0.757642031},
        {"heun",11,22.4375,0.740108788}, {"heunpp2",15,37.625,0.744792581},
        {"dpm_2",11,24.58770856,0.738359451}, {"euler_ancestral",6,8,0.551356494},
        {"dpm_2_ancestral",11,22.4375,0.517036080}, {"dpmpp_2s_ancestral",11,23.29737625,0.533376336},
        {"dpmpp_2m",6,8,0.731670916}, {"dpmpp_2m_sde",6,7.99989998,0.405519217},
        {"dpmpp_2m_sde_heun",6,7.99989998,0.373724192}, {"dpmpp_3m_sde",6,7.99989998,0.380294412},
        {"exp_heun_2_x0",11,22.43740043,0.742098093}, {"lcm",6,8,0.479577005},
        {"ipndm",6,8,0.746107399}, {"ab3",7,12,0.738596499},
        {"lms",6,8,0.744016111}, {"gradient_estimation",6,8,0.729850590},
        {"dpmpp_sde",11,24.98149139,0.508301914}, {"exp_heun_2_x0_sde",11,22.43740043,0.620712996},
        {"seeds_2",11,24.98149139,0.542157531}, {"seeds_3",16,51.29783832,0.568811834},
        {"res_multistep",6,8,0.729178011}, {"res_multistep_ancestral",6,8,0.948192537},
        {"ddpm",6,8,0.986130118}, {"ipndm_v",6,8,0.743775606}, {"deis",6,8,0.744340777},
        {"er_sde",6,7.99989998,0.553827286}, {"dpm_fast",6,9.74504957,0.698784232},
        {"sa_solver",6,7.99989998,0.525539279}, {"sa_solver_pece",11,22.43739998,0.521475375},
        {"uni_pc",6,8,0.740111053}, {"uni_pc_bh2",6,8,0.741523504},
        {"euler_cfg_pp",6,8,0.938444555}, {"euler_ancestral_cfg_pp",6,8,0.562166929},
        {"dpmpp_2s_ancestral_cfg_pp",11,22.4375,1.378561735}, {"dpmpp_2m_cfg_pp",6,8,1.926147342},
        {"cfgpp_ud10_ab",6,8,0.990094066}, {"res_multistep_cfg_pp",6,8,1.338842869},
        {"res_multistep_ancestral_cfg_pp",6,8,1.158910275}, {"gradient_estimation_cfg_pp",6,8,1.360884428},
        {"dpmpp_sde_gpu",11,24.98149139,0.508301914}, {"dpmpp_2m_sde_gpu",6,7.99989998,0.405519217},
        {"dpmpp_2m_sde_heun_gpu",6,7.99989998,0.373724192}, {"dpmpp_3m_sde_gpu",6,7.99989998,0.380294412}
    };
    static_assert(std::size(examples)+2 == std::size(sampler_names));
    for (const auto& ex : examples) {
        auto compare = [&](SamplingOptions o) {
            o.sampler = ex.method;
            const auto plan = make_sampling_plan(o);
            constexpr std::array draws{.125f,-.3125f,.25f,-.4375f,.625f};
            Vec x{.3125f}, states;
            std::size_t draw = 0;
            integrate(plan,x,42,[&](std::size_t i, auto in, auto v) {
                check(i == states.size() && in.size() == 1 && v.size() == 1, ex.method);
                states.push_back(in[0]);
                v[0] = .5f + plan.eval_sigmas.at(i)*.125f - in[0]*.25f;
            },[&](auto out){ out[0] = draws.at(draw++ % draws.size()); },
              [&](std::size_t i, auto in, auto v) {
                check(requires_uncond(ex.method) && states.size() == i+1, "CFG++ order");
                v[0] = .125f-in[0]*.375f+plan.eval_sigmas.at(i)*.25f;
            });
            if (o.scheduler == "custom" && o.eta == 1) {
                check(plan.eval_sigmas.size() == ex.calls, ex.method);
                near(moment(plan.eval_sigmas), ex.time_moment, 2e-5, ex.method);
                near(x[0], ex.result, 3e-6, ex.method);
            }
            if (dump) {
                std::cout << "[\"method\",\"" << ex.method << "\"," << o.eta << ',' << o.s_noise << ',';
                emit(plan.sigmas);
                std::cout << ',';
                emit(plan.eval_sigmas);
                std::cout << ',';
                emit(states);
                std::cout << ',' << x[0] << "]\n";
            }
        };
        SamplingOptions probe;
        probe.scheduler = "custom";
        probe.sigmas = {1,.8125f,.625f,.375f,.25f,.125f,0};
        compare(probe);
        const std::string_view name = ex.method;
        if (name != "er_sde" && (name.find("ancestral") != name.npos ||
            name.find("sde") != name.npos || name.starts_with("seeds_"))) {
            for (float eta : {0.f,.375f}) {
                probe.eta = eta;
                probe.s_noise = .75;
                compare(probe);
            }
        }
        // Broader cross-product for the optional Comfy differential test.
        if (dump) {
            for (auto scheduler : {"ideogram4","normal","simple"})
                for (int steps : {3,7,12}) {
                    SamplingOptions grid;
                    grid.steps = steps;
                    grid.scheduler = scheduler;
                    compare(grid);
                }
        }
    }
    SamplingOptions o;
    o.scheduler = "custom";
    o.sampler = "midpoint";
    o.sigmas = {1,0};
    const auto mid = make_sampling_plan(o);
    check(mid.eval_sigmas == Vec{1,.5f}, "midpoint times");
    Vec x{1};
    integrate(mid,x,42,[](auto, auto in, auto v){ v[0] = in[0]; });
    check(x[0] == 2.5f, "midpoint result");
}

void test_adaptive(bool dump) {
    SamplingOptions o;
    o.sampler = "dpm_adaptive";
    o.scheduler = "custom";
    o.sigmas = {1,.8125f,.625f,.375f,.25f,.125f,0};
    const auto p = make_sampling_plan(o);
    check(p.eval_sigmas.size() == 3, "adaptive initial trial");
    for (float stiffness : {.25f,40.f}) {
        Vec x{.3125f}, times, states;
        integrate_adaptive(p,x,[&](std::size_t i, auto trial, auto in, auto v) {
            check(trial.size() == 3 && i == times.size(), "adaptive callback order");
            if (i < 3) check(trial[i] == p.eval_sigmas[i], "adaptive initial times");
            times.push_back(trial[i%3]);
            states.push_back(in[0]);
            v[0] = .5f + times.back()*.125f - in[0]*stiffness;
        });
        if (stiffness > 1) {
            check(times.size() == 63 && times[0] == times[3] && states[0] == states[3],
                  "rejected adaptive trial changed latent");
            near(x[0],.012960724,2e-6,"stiff adaptive result");
        } else {
            check(times.size() == 15, "adaptive evaluations");
            near(x[0],.698114097,2e-6,"adaptive result");
        }
        if (dump) {
            std::cout << "[\"adaptive\"," << stiffness << ',';
            emit(times);
            std::cout << ',' << x[0] << "]\n";
        }
    }
    o.sigmas = {1,0};
    rejects([&]{ make_sampling_plan(o); });
}

void test_noise(bool dump) {
    SamplingOptions o;
    o.scheduler = "custom";
    o.sampler = "lcm";
    o.sigmas = {1,.75f,.5f,0};
    auto p = make_sampling_plan(o);
    Vec x(256);
    NoiseStream expected(43);
    const auto first = expected.next(x.size()), second = expected.next(x.size());
    integrate(p,x,42,[](auto, auto, auto v){ std::fill(v.begin(),v.end(),0); });
    for (int i = 0; i < 256; ++i) {
        int j = (4*(i%32)+(i/32)%4)*2+i/128;
        near(x[i], first[j]*.375f + second[j]*.5f, 1e-6, "seeded CHW noise packing");
    }
    if (dump) {
        std::cout << "[\"noise\",";
        emit(x);
        std::cout << "]\n";
    }
    o.scheduler = "ideogram4";
    o.sigmas.clear();
    o.steps = 7;
    o.sampler = "dpmpp_2m_sde";
    p = make_sampling_plan(o);
    for (auto entropy : {42ULL,987654321021ULL}) {
        std::fill(x.begin(),x.end(),0);
        integrate(p,x,entropy,[](auto, auto, auto v){ std::fill(v.begin(),v.end(),0); });
        if (dump) {
            std::cout << "[\"brownian\"," << entropy << ',';
            emit(p.sigmas);
            std::cout << ',';
            emit(x);
            std::cout << "]\n";
        }
    }
}

// Optional reference files from tools/imagegen/capture_rng.py. This
// comparison runs entirely on CPU. Access both random streams through
// their public solver paths to cover the CHW -> packed permutation too.
void test_xpu_capture(const std::filesystem::path& dir) {
    auto reference = [&](const std::string& name, std::size_t n) {
        std::ifstream in(dir/(name+".f32"),std::ios::binary|std::ios::ate);
        check(in && in.tellg() == std::streamoff(n*sizeof(float)), "missing or truncated " + name);
        Vec raw(n), packed(n);
        in.seekg(0);
        check(bool(in.read(reinterpret_cast<char*>(raw.data()),n*sizeof(float))), name);
        for (std::size_t i = 0; i < n; ++i)
            packed[i] = raw[(4*(i%32)+(i/32)%4)*(n/128)+i/128];
        return packed;
    };
    float noise_error = 0, tree_error = 0;
    std::size_t count = 0;
    auto compare = [&](std::span<const float> x, const Vec& y, float& error) {
        check(x.size() == y.size(), "XPU capture dimensions");
        for (std::size_t j = 0; j < x.size(); ++j) {
            const float difference = std::abs(x[j]-y[j]);
            if (!std::isfinite(difference)) throw std::runtime_error("invalid XPU draw");
            error = std::max(error,difference);
        }
    };
    SamplingOptions o;
    o.scheduler = "custom";
    o.sampler = "lcm";
    o.xpu_noise = true;
    auto check_normal = [&](std::uint64_t seed, std::size_t n) {
        o.sigmas = seed == 42 && n == 524288 ? Vec{1,.5f,.25f,.125f,0} : Vec{1,.5f,0};
        auto plan = make_sampling_plan(o);
        Vec x(n);
        integrate(plan,x,seed,[&](std::size_t i, auto in, auto v) {
            // Powers of two make the round trip from standard deviation exact.
            for (std::size_t j = 0; j < n; ++j) v[j] = -in[j]/plan.eval_sigmas[i];
            if (i) {
                const auto file = seed == 42 ? "normal-"+std::to_string(n)+"-"+std::to_string(i-1)
                                             : "normal-seed-"+std::to_string(seed);
                auto expected = reference(file,n);
                for (auto& sample : expected) sample = -sample;
                compare(v,expected,noise_error);
                count += n;
            }
        });
    };
    for (auto n : {256,32768,65536,110592,131072,524288,1179648,2097152}) check_normal(42,n);
    for (auto seed : {387750627ULL,987654321021ULL}) check_normal(seed,524288);
    constexpr std::size_t n = 524288;
    o.sampler = "dpmpp_2m_sde_gpu";
    auto velocity = [](auto,auto,auto v){ std::fill(v.begin(),v.end(),0); };
    for (int first : {0,1}) {
        o.sigmas = first ? Vec{.9998766184f,.9910606146f,.5197326541f,.1801748723f,0}
                         : Vec{.9998766184f,.1801748723f,0};
        auto plan = make_sampling_plan(o);
        Vec actual(n), replay(n);
        int index = first;
        integrate(plan,replay,42,velocity,[&](auto out) {
            const auto v = reference("brownian-"+std::to_string(index++),n);
            std::copy(v.begin(),v.end(),out.begin());
        });
        integrate(plan,actual,42,velocity);
        compare(actual,replay,tree_error);
    }
    std::cout << "B70 FP32 normals " << count << ", max abs " << noise_error
              << ", Brownian replay max abs " << tree_error << '\n';
    check(noise_error < 2e-6f && tree_error < 4e-6f, "XPU stream parity");
}

void test_preset_matrix() {
    // Exercise all paths with the actual 12-step logit-normal preset,
    // a compact packed latent and internally generated random draws.
    for (const auto& sampler : sampler_names) {
        SamplingOptions o;
        o.sampler = sampler;
        const auto p = make_sampling_plan(o);
        Vec x(256,.3125f);
        auto evaluate = [](auto, auto state, auto v) {
            for (std::size_t j = 0; j < state.size(); ++j) v[j] = .125f-.25f*state[j];
        };
        if (sampler == "dpm_adaptive")
            integrate_adaptive(p,x,[&](auto i, auto, auto state, auto v){ evaluate(i,state,v); });
        else integrate(p,x,42,evaluate,{},evaluate);
        for (float v : x) check(std::isfinite(v), "nonfinite preset result");
    }
}

void test_errors() {
    SamplingOptions o;
    auto bad = [&]{ rejects([&]{ make_sampling_plan(o); }); o = SamplingOptions{}; };
    o.steps = 0; bad();
    o.steps = 201; bad();
    o.scheduler = "made_up"; bad();
    o.sampler = "made_up"; bad();
    o.width = 123; bad();
    o.mu = 10.1; bad();
    o.alpha = -1; bad();
    o.std = 0; bad();
    o.denoise = 0; bad();
    o.denoise = 1.5; bad();
    o.denoise = 1e-6; bad();
    o.sigmas = {1,0}; bad();
    o.eta = -1; bad();
    o.s_noise = std::numeric_limits<double>::quiet_NaN(); bad();
    for (Vec invalid : {Vec{}, Vec{1}, Vec{1,.2f,.3f,0}, Vec{1,1.1f,0}, Vec{1,.5f,.5f,0},
         Vec{1,0,0}, Vec{1,.1f}, Vec{1,-.5f,0}, Vec{1,std::numeric_limits<float>::quiet_NaN(),0}}) {
        o.scheduler = "custom"; o.sigmas = invalid; bad();
    }
    o.scheduler = "exponential"; o.steps = 200; o.sampler = "deis"; bad();
    o.sampler = "uni_pc"; o.steps = 1; bad();
    Vec x{1};
    o.sampler = "euler_cfg_pp";
    rejects([&]{ integrate(make_sampling_plan(o),x,0,[](auto,auto,auto){}); });
    o = SamplingOptions{};
    auto p = make_sampling_plan(o);
    auto invalid = [](auto, auto, auto v){ v[0] = std::numeric_limits<float>::infinity(); };
    rejects([&]{ integrate(p,x,0,invalid); });
    p.eval_sigmas.pop_back();
    rejects([&]{ integrate(p,x,0,[](auto,auto,auto){}); });
}

} // namespace

int main(int argc, char** argv) try {
    if (argc == 3 && std::string(argv[1]) == "--xpu-draws") {
        test_xpu_capture(argv[2]);
        return 0;
    }
    const bool dump = argc == 2 && std::string(argv[1]) == "--dump";
    std::cout << std::setprecision(16);
    test_grids(dump);
    test_methods(dump);
    test_noise(dump);
    test_adaptive(dump);
    test_preset_matrix();
    test_errors();
    if (!dump) std::cout << "imagegen sampling tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
