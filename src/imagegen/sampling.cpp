// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// CPU FP32 reference. Numerical contracts follow ComfyUI 35415ae,
// nodes_ideogram4, samplers and k_diffusion/sampling with ModelType.FLOW.
// Inputs, predictions and workspaces all use the DiT's packed row order.
#include "sampling.hpp"
#include "prompt.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace xe2::imagegen {
namespace {

using Vec = std::vector<float>;
using Values = std::span<const float>;

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

// The smallest interior probability is 1/10000. Monotone inversion in
// double precision keeps the quantile calculation independent of libtorch.
double normal_quantile(double p) {
    double lo = -5, hi = 5;
    for (int i = 0; i < 50; ++i) {
        const double z = (lo + hi) / 2;
        if (std::erfc(-z / std::numbers::sqrt2) < 2*p) lo = z;
        else hi = z;
    }
    return (lo + hi) / 2;
}

// Comfy's beta scheduler rounds an inverse Beta(0.6,0.6) quantile onto
// 1000 bins. Invert just the bin boundaries instead. On [0,1/2] integrate
// the binomial series for t^(a-1) (1-t)^(a-1), reflecting the other half.
double beta_cdf(double x) {
    if (x >= 0.5) return x == 0.5 ? 0.5 : 1 - beta_cdf(1 - x);
    constexpr double a = 0.6;
    static const double norm = std::tgamma(2*a) / std::pow(std::tgamma(a), 2);
    double sum = 1/a, power = 1;
    for (int i = 1; i < 60; ++i) {
        power *= x * (i-a) / i;
        sum += power / (i+a);
        if (power < 1e-16) break;
    }
    return norm * std::pow(x, a) * sum;
}

int beta_index(double p) {
    int lo = 0, hi = 999;
    while (lo < hi) {
        const int i = (lo + hi) / 2;
        if (beta_cdf((i + 0.5) / 999) <= p) lo = i + 1;
        else hi = i;
    }
    return lo;
}

float linspace(float start, float stop, int index, int n) {
    if (n == 1) return start;
    const float step = (stop - start) / (n - 1);
    return index < n/2 ? std::fma(step, float(index), start)
                       : std::fma(-step, float(n-1-index), stop);
}

Vec schedule(const SamplingOptions& o) {
    const auto& name = o.scheduler;
    require(std::ranges::find(scheduler_names, name) != std::end(scheduler_names), "unsupported scheduler");
    require(o.steps >= 1 && o.steps <= 200, "expected 1..200 sampling steps");
    require(o.denoise > 0 && o.denoise <= 1, "denoise must be in (0,1]");
    if (name == "custom") {
        require(o.denoise == 1 && o.sigmas.size() >= 2 && o.sigmas.size() <= 201,
                "custom scheduler needs 1..200 intervals and denoise=1");
        for (std::size_t i = 1; i < o.sigmas.size(); ++i)
            require(o.sigmas[i] < o.sigmas[i-1], "custom sigmas must decrease strictly");
        return o.sigmas;
    }
    require(o.sigmas.empty(), "explicit sigmas require the custom scheduler");
    require(o.steps/o.denoise < 10001, "denoise would require more than 10000 schedule intervals");
    const int n = int(o.steps / o.denoise);
    Vec grid;
    grid.reserve(n+1);
    // Ideogram's ModelSamplingDiscreteFlow has unit shift and multiplier.
    // The discrete grid is 1/1000 ... 1, with no training point at zero.
    constexpr float minimum = 0.001f;
    if (name == "ideogram4") {
        require(o.width >= 256 && o.width <= 8192 && o.width%16 == 0 &&
                o.height >= 256 && o.height <= 8192 && o.height%16 == 0,
                "invalid Ideogram scheduler dimensions");
        require(o.mu >= -10 && o.mu <= 10 && o.std >= 0.1 && o.std <= 5 && o.alpha >= 0 && o.alpha <= 2,
                "expected mu in [-10,10], std in [0.1,5], alpha in [0,2]");
        const double mean = o.mu + o.alpha * std::log(o.width*o.height / (512.0*512));
        const double low = 1 / (1 + std::exp(7.5)), high = 1 / (1 + std::exp(-9.0));
        for (int i = n-o.steps; i < n; ++i) {
            const double level = i == 0 ? high : 1 / (1 + std::exp(-mean - o.std*normal_quantile(1.0-double(i)/n)));
            grid.push_back(float(std::clamp(level, low, high)));
        }
    } else if (name == "ddim_uniform") {
        for (int i = 1; i < 1000; i += std::max(1000/n, 1)) grid.push_back((i+1)/1000.f);
        std::reverse(grid.begin(), grid.end());
    } else if (name == "beta") {
        int last = -1;
        for (int i = 0; i < n; ++i) {
            const int index = beta_index(1.0 - double(i)/n);
            if (index != last) grid.push_back((index+1)/1000.f);
            last = index;
        }
    } else if (name == "simple") {
        for (int i = 0; i < n; ++i) grid.push_back((1000-int(i*(1000.0/n)))/1000.f);
    } else if (name == "linear_quadratic") {
        const int m = n/2;
        const double slope = 0.025 / std::max(m,1);
        for (int i = 0; i < n; ++i) {
            const double t = double(std::max(i-m, 0))/(n-m);
            grid.push_back(n == 1 ? 1.f : float(1 - i*slope - (1 - slope*n)*t*t));
        }
    } else if (name == "sgm_uniform" || name == "normal") {
        for (int i = 0; i < n; ++i) grid.push_back(linspace(1,minimum,i,n+(name=="sgm_uniform")));
    } else if (name == "exponential") {
        for (int i = 0; i < n; ++i) grid.push_back(std::exp(linspace(0,std::log(minimum),i,n)));
    } else if (name == "karras") {
        const float delta = float(std::pow(minimum,1.0/7)-1);
        for (int i = 0; i < n; ++i) grid.push_back(std::pow(1 + delta*linspace(0,1,i,n), 7.f));
    } else if (name == "kl_optimal") {
        require(n > 1, "kl_optimal requires at least two schedule intervals");
        for (int i = 0; i < n; ++i) {
            const float t = float(i)/(n-1);
            grid.push_back(std::tan(t*std::atan(minimum)+(1-t)*std::atan(1.f)));
        }
    }
    // BasicScheduler slices the tail even when DDIM returned extra points
    // or beta deduplicated bins. The actual step count is grid.size()-1.
    if (int(grid.size()) > o.steps) grid.erase(grid.begin(), grid.end()-o.steps);
    grid.push_back(0);
    return grid;
}

std::string_view solver(std::string_view name) {
    return name.ends_with("_gpu") ? name.substr(0,name.size()-4) : name;
}

bool sde(std::string_view name) {
    return name == "dpmpp_sde" || name == "dpmpp_2m_sde" || name == "dpmpp_2m_sde_heun" || name == "dpmpp_3m_sde";
}

bool seeds(std::string_view name) {
    return name == "seeds_2" || name == "seeds_3" || name == "exp_heun_2_x0_sde";
}

bool ancestral(std::string_view name) {
    return name == "dpm_2_ancestral" || name == "dpmpp_2s_ancestral" || name == "euler_ancestral";
}

float down_sigma(float s, float t, float eta) {
    return t * (1 + (t/s - 1)*eta);
}

std::pair<float,float> ancestral_split(float s, float t, float eta) {
    if (!eta || !t) return {t,0};
    if (std::isinf(s)) return {0,t};
    const float up = std::min(t,eta*std::sqrt(t*t*(s*s-t*t)/(s*s)));
    return {std::sqrt(std::max(t*t-up*up,0.f)), up};
}

float log_snr(float s) {
    if (s == 1) return -std::numeric_limits<float>::infinity();
    return -std::log(s/(1-s));
}

float snr_fraction(float s, float t, float r) {
    const float a = log_snr(s), b = log_snr(t);
    return 1/(1+std::exp(std::lerp(a,b,r)));
}

double tree_time(double t);

float snr_midpoint(float s, float t) {
    if (s == 1) return 0.9999f;
    const float a = log_snr(s);
    return 1 / (1 + std::exp(a + 0.5f*(log_snr(t)-a)));
}

// DPM Fast budgets model calls instead of intervals. Its internal
// uniform log-sigma mesh spans the first and last *positive* sigma.
struct FastStep { int order; float start, end; };

std::vector<FastStep> fast_grid(Values grid) {
    const int budget = int(grid.size())-1, n = budget/3 + 1;
    const float start = -std::log(grid.front()), stop = -std::log(grid[budget-1]);
    std::vector<FastStep> steps;
    for (int i = 0; i < n; ++i) {
        const int order = i == n-1 ? std::max(1,budget%3) : (i == n-2 && budget%3 == 0 ? 2 : 3);
        steps.push_back({order,linspace(start,stop,i,n+1),linspace(start,stop,i+1,n+1)});
    }
    return steps;
}

std::array<float,3> adaptive_trial(float start, float stop) {
    const float h = stop-start;
    require(h > 0, "adaptive step has no progress at FP32 precision");
    return {std::exp(-start),std::exp(-(start+h*(1.f/3))),std::exp(-(start+h*(2.f/3)))};
}

// Compute model times before allocating any device workspace. A Heun
// correction and the following predictor can share the same sigma, but
// have different input latents and therefore need separate evaluations.
Vec evaluations(const SamplingPlan& p) {
    const auto method = solver(p.sampler);
    require(std::ranges::find(sampler_names, p.sampler) != std::end(sampler_names), "unsupported sampler");
    const auto& grid = p.sigmas;
    require(grid.size() >= 2 && grid.size() <= 201 && grid.back() == 0,
            "need 1..200 intervals ending at zero");
    const bool uni = method.starts_with("uni_pc");
    if (uni) require(grid.size() >= 3, "UniPC requires at least two intervals");
    require(p.eta >= 0 && p.eta <= (sde(method) || seeds(method) ? 100.f : 1.f) &&
            p.s_noise >= 0 && p.s_noise <= 100, "invalid stochastic sampler parameters");
    const bool log_time = sde(method) || seeds(method) || method == "exp_heun_2_x0" ||
                          method == "er_sde" || method.starts_with("sa_solver");
    const bool strict = log_time || method.starts_with("res_multistep") || method == "ipndm_v" ||
                        method == "deis" || uni || method == "dpm_fast" || method.starts_with("dpmpp_2m") ||
                        method == "cfgpp_ud10_ab" || method == "lms" || method == "ab3";
    Vec eval;
    for (std::size_t i = 0; i+1 < grid.size(); ++i) {
        const float t = grid[i+1];
        float s = grid[i];
        require(s > 0 && s <= 1 && s >= t, "expected descending sigmas in [0,1]");
        if (i == 0 && log_time && s == 1) s = 0.9999f;
        if (strict)
            require(s > t, "multistep or log-SNR solver needs distinct decreasing sigmas");
        if (log_time && t > 0)
            require(log_snr(t) > log_snr(s), "log-SNR times collapse at FP32 precision");
        if (method == "ddpm" || uni || method == "deis")
            require(1+s*s > 1, "sigma too small for FP32 variance");
        if (uni || method == "deis")
            require(1+s*s > 1+t*t, "variance grid collapses at FP32 precision");
        if (method == "dpmpp_2m" || method == "dpmpp_2m_cfg_pp" || method.starts_with("res_multistep"))
            require(!t || std::log(s) > std::log(t), "log-sigma times collapse at FP32 precision");
        if (sde(method) && t > 0 && p.eta > 0 && p.s_noise > 0) {
            const float stop = method == "dpmpp_sde" ? snr_fraction(s,t,0.5f) : t;
            require(tree_time(s) > tree_time(stop) && tree_time(s) > tree_time(t),
                    "Brownian intervals need endpoints distinct at 1e-6 precision");
        }
        eval.push_back(s);
        if (method == "sa_solver_pece" && i) eval.push_back(s);
        if (method == "midpoint" || (method == "ab3" && i == 0))
            eval.push_back((s+t)/2);
        else if (t > 0) {
            const float down = ancestral(method) ? down_sigma(s,t,p.eta) : t;
            require(down > 0, "ancestral sigma underflow");
            if (method == "dpmpp_2s_ancestral_cfg_pp") {
                const auto low = ancestral_split(s,t,p.eta).first;
                if (low > 0) eval.push_back(std::exp(std::lerp(std::log(s),std::log(low),0.5f)));
            } else if (method == "heun" || method.starts_with("exp_heun_2_x0")) eval.push_back(t);
            else if (method == "dpmpp_sde" || method == "seeds_2") eval.push_back(snr_fraction(s,t,0.5f));
            else if (method == "seeds_3") {
                eval.push_back(snr_fraction(s,t,1.f/3));
                eval.push_back(snr_fraction(s,t,2.f/3));
            } else if (method == "heunpp2") {
                eval.push_back(t);
                if (grid[i+2] > 0) eval.push_back(grid[i+2]);
            } else if (method == "dpm_2" || method == "dpm_2_ancestral")
                eval.push_back(std::exp((std::log(s)+std::log(down))*0.5f));
            else if (method == "dpmpp_2s_ancestral")
                eval.push_back(snr_midpoint(s,down));
        }
    }
    if (method == "dpm_adaptive") {
        const float start = -std::log(grid.front()), stop = -std::log(grid[grid.size()-2]);
        require(start < stop-1e-5f, "DPM adaptive needs two distinct positive noise levels");
        const auto first = adaptive_trial(start,std::min(stop,start+0.05f));
        eval.assign(first.begin(),first.end());
    } else if (method == "dpm_fast") {
        eval.clear();
        for (auto [order,start,stop] : fast_grid(grid))
            for (int j = 0; j < order; ++j)
                eval.push_back(std::exp(-(start+float(j)/order*(stop-start))));
    }
    for (float v : eval) require(v > 0 && v <= 1, "invalid evaluation sigma");
    return eval;
}

// Integrate Lagrange basis functions over one interval. With at most
// four past derivatives the polynomials are cubic, so two-point Gauss
// quadrature is exact in real arithmetic even on a non-uniform grid.
std::array<float, 4> weights(Values grid, std::size_t i, int order) {
    std::array<float, 4> result{};
    const double s = grid[i], dt = double(grid[i+1])-s;
    for (int j = 0; j < order; ++j) {
        double value = 0;
        for (double node : {-1/std::numbers::sqrt3, 1/std::numbers::sqrt3}) {
            const double at = s + dt*0.5*(1+node);
            double product = 1;
            for (int k = 0; k < order; ++k)
                if (k != j) product *= (at-grid[i-k])/(double(grid[i-j])-grid[i-k]);
            value += product;
        }
        result[j] = float(dt*0.5*value);
    }
    return result;
}

// Variable-step iPNDM coefficients, following the reference implementation's
// fourth-order stencil on nonuniform grids (different from classical LMS).
std::array<float,4> ipndm_weights(Values grid, int i) {
    std::array<float,4> w{1,0,0,0};
    if (!i) return w;
    const float h = grid[i+1]-grid[i], u = grid[i]-grid[i-1];
    w[0] += 0.5f*h/u;
    w[1] = -0.5f*h/u;
    if (i < 2) return w;
    const float v = grid[i-1]-grid[i-2], a = (1-h*h/(3*u*(u+v)))/2;
    w[0] += a;
    w[1] -= (1+u/v)*a;
    w[2] = a*u/v;
    if (i < 3) return w;
    const float z = grid[i-2]-grid[i-3];
    const float c = (1-h/(3*(h+u)))/2 + (1-h/(2*(h+u)))*h/(6*(h+u+v));
    const float b = c*h*(h+u)*(h+u+v)/(u*(u+v)*(u+v+z)), r = u*(u+v)/(v*(v+z));
    w[0] += b;
    w[1] -= (1+u/v+r)*b;
    w[2] += (u/v+r*(1+v/z))*b;
    w[3] = -b*r*u/v;
    return w;
}

// Tabulated DEIS on its VP time axis. Evaluate the derivative of
// log(alpha) analytically, then reproduce the 10,000-point FP32 grid.
std::array<float,4> deis_weights(Values grid, int i, int order) {
    if (order == 1 || grid[i+1] == 0) return {grid[i+1]-grid[i],0,0,0};
    const float log_end = std::log(6401.f);
    const float slope = 2*(std::log(1.f+0.002f*0.002f)/0.001f-log_end)/(0.001f-1);
    const float beta = log_end - 0.5f*slope;
    auto time = [&](float sigma) {
        return (std::sqrt(beta*beta+2*slope*std::log(1+sigma*sigma))-beta)/slope;
    };
    float prev[3]{};
    for (int j = 0; j < order; ++j) {
        prev[j] = time(grid[i-j]);
        require(j == 0 || prev[j] > prev[j-1], "degenerate DEIS time grid");
    }
    const float t = time(grid[i+1]);
    std::array<double,3> integral{};
    constexpr int bins = 10000;
    for (int k = 0; k < bins; ++k) {
        const float u = linspace(prev[0],t,k,bins);
        const float alpha = std::exp(-0.5f*u*u*slope-u*beta);
        require(alpha > 0 && alpha < 1, "degenerate DEIS variance");
        const float density = 0.5f*(beta+slope*u)/std::sqrt(alpha*(1-alpha));
        for (int j = 0; j < order; ++j) {
            float basis = 1;
            for (int p = 0; p < order; ++p)
                if (p != j) basis *= (u-prev[p])/(prev[j]-prev[p]);
            integral[j] += density*basis;
        }
    }
    std::array<float,4> result{};
    for (int j = 0; j < order; ++j) {
        result[j] = float(integral[j]*(t-prev[0])/bins);
        require(std::isfinite(result[j]), "degenerate DEIS time grid");
    }
    return result;
}

// Host implementation of the B70 torch.randn FP32 stream (ATen XPU
// DistributionTemplates.h and Philox4x32.h). The reference has 65,536
// concurrent work items. Each lane emits a group of four normals, stored
// one lane stride apart. Transcendentals can differ by a few FP32 ulps.
constexpr std::size_t lanes = 65536;
using PhiloxWord = std::uint32_t;
std::array<PhiloxWord,4> philox(std::uint64_t seed, std::uint64_t block, PhiloxWord lane) {
    std::array<PhiloxWord,4> state{PhiloxWord(block),PhiloxWord(block>>32),lane,0};
    PhiloxWord key0 = PhiloxWord(seed), key1 = PhiloxWord(seed>>32);
    for (int round = 0; round < 10; ++round) {
        const auto a = 0xd2511f53ULL*state[0], b = 0xcd9e8d57ULL*state[2];
        state = {PhiloxWord(b>>32) ^ state[1] ^ key0, PhiloxWord(b),
                 PhiloxWord(a>>32) ^ state[3] ^ key1, PhiloxWord(a)};
        key0 += 0x9e3779b9u;
        key1 += 0xbb67ae85u;
    }
    return state;
}
std::array<float, 2> gaussian(PhiloxWord x, PhiloxWord y) {
    constexpr float inv = 0x1p-32f, turn = inv*2*std::numbers::pi_v<float>;
    const float u = float(x)*inv + inv/2;
    const float angle = std::fma(float(y),turn,turn/2);
    const float radius = std::sqrt(-2.f*std::log(u));
    return {radius*std::sin(angle),radius*std::cos(angle)};
}

// During a Brownian split all four components in a Philox block can be
// processed together. Restore the torch tensor order only at the end.
std::size_t philox_storage(std::size_t count) {
    const auto full = count/(4*lanes), tail = count%(4*lanes);
    return 4*(full*lanes + std::min(tail,lanes));
}

Vec restored(Vec&& grouped, std::size_t count) {
    Vec result(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto batch = i/(4*lanes), lane = i%lanes, channel = i/lanes%4;
        result[i] = grouped[4*(batch*lanes+lane)+channel];
    }
    return result;
}

class GaussianStream {
    std::uint64_t seed, position = 0;
    bool xpu;
    NoiseStream cpu;
public:
    GaussianStream(std::uint64_t seed, bool xpu) : seed(seed), xpu(xpu), cpu(seed) {}

    Vec next(std::size_t count) {
        if (!xpu) return cpu.next(count);
        require(count%4 == 0, "Philox needs complete four-component lanes");
        Vec samples(count);
        for (std::size_t j = 0; j < count; j += 4, ++position) {
            const auto bits = philox(seed,position/lanes,position%lanes);
            const auto a = gaussian(bits[0],bits[1]), b = gaussian(bits[2],bits[3]);
            samples[j] = a[0];
            samples[j+1] = a[1];
            samples[j+2] = b[0];
            samples[j+3] = b[1];
        }
        return samples;
    }

    Vec tensor(std::size_t count) {
        if (!xpu) return next(count);
        auto samples = next(philox_storage(count));
        // A fresh kernel launch skips the inactive lanes of the last block.
        position = ((position+lanes-1)/lanes)*lanes;
        return restored(std::move(samples),count);
    }
};

// NumPy SeedSequence with torchsde's 24-word pool. A Brownian node is
// addressed by its binary path and depth, including (0,0) for the root.
// Only the first generated state word seeds torch's CPU generator.
std::uint32_t interval_seed(std::uint64_t entropy, std::uint32_t path = 0, int depth = -1) {
    using Word = std::uint32_t;
    Word salt = 0x43b0d7e5u;
    auto fold = [](Word x) { return x ^ (x >> 16); };
    auto hash = [&](Word x) {
        x ^= salt;
        salt *= 0x931e8875u;
        return fold(x*salt);
    };
    auto mix = [&](Word& x, Word y) { x = fold(0xca01f9ddu*x - 0x4973f715u*hash(y)); };
    Word pool[24];
    for (auto& x : pool) {
        x = hash(Word(entropy));
        entropy >>= 32;
    }
    for (auto& x : pool)
        for (auto& y : pool)
            if (&x != &y) mix(y,x);
    if (depth >= 0)
        for (Word key : {path,Word(depth)})
            for (auto& x : pool) mix(x,key);
    return fold((pool[0]^0x8b51f9ddu) * (0x8b51f9ddu*0x58f38dedu));
}

// Round a binary64 value directly to six decimal places, like Python
// round(value,6). Scaling by 1e6 first can flip a halfway decision.
double tree_time(double t) {
    char text[32];
    const auto end = std::to_chars(text,text+sizeof(text),t,std::chars_format::fixed,6).ptr;
    double rounded = 0;
    std::from_chars(text,end,rounded);
    return rounded;
}

// CPU BrownianTree with tolerance 1e-6 and no Levy area. Compile only
// the branches needed by this query. Stream independent Gaussian chunks
// through the tree so working storage scales with depth, not image size.
// Repeated and overlapping queries reconstruct the same Brownian path.
class BrownianIncrement {
    struct Branch {
        GaussianStream stream;
        float left, inverse, deviation;
        int first = -1, second = -1;
    };
    std::uint64_t entropy;
    bool xpu;
    std::vector<Branch> branches;
    double begin, end;
    static constexpr int outside = -1, inside = -2;

    int split(double lo, double hi, std::uint32_t path, int depth) {
        if (end <= lo || begin >= hi) return outside;
        if (begin <= lo && hi <= end) return inside;
        const double mid = tree_time((lo+hi)*0.5);
        require(mid > lo && mid < hi && depth < 24, "invalid Brownian subdivision");
        const int node = int(branches.size());
        const double left = mid-lo, inverse = 1/(hi-lo);
        branches.push_back({GaussianStream(interval_seed(entropy,path,depth),xpu),
                            float(left),float(inverse),float(std::sqrt(left*(hi-mid)*inverse))});
        const int first = split(lo,mid,2*path,depth+1);
        const int second = split(mid,hi,2*path+1,depth+1);
        branches[node].first = first;
        branches[node].second = second;
        return node;
    }

    void collect(int node, Vec& increment, std::span<float> out) {
        if (node == inside) {
            for (std::size_t j = 0; j < out.size(); ++j) out[j] += increment[j];
            return;
        }
        auto& branch = branches[node];
        auto left = branch.stream.next(out.size());
        for (std::size_t j = 0; j < out.size(); ++j) {
            const float mean = (increment[j]*branch.left)*branch.inverse;
            left[j] = mean + branch.deviation*left[j];
            increment[j] -= left[j];
        }
        if (branch.first != outside) collect(branch.first,left,out);
        if (branch.second != outside) collect(branch.second,increment,out);
    }

public:
    explicit BrownianIncrement(bool xpu) : xpu(xpu) {}

    Vec draw(std::uint64_t seed, std::size_t elements, Values grid, float s, float t) {
        const auto count = xpu ? philox_storage(elements) : elements;
        entropy = seed;
        const double lo = grid[grid.size()-2], hi = grid.front();
        begin = tree_time(t);
        end = tree_time(s);
        require(s > t && begin < end, "Brownian intervals need endpoints distinct at 1e-6 precision");
        const int root = split(tree_time(lo),tree_time(hi),0,0);
        require(root != outside, "Brownian interval outside sampling grid");
        GaussianStream stream(interval_seed(entropy),xpu);
        Vec normal(count);
        const float initial = float(std::sqrt(hi-lo)), divisor = std::sqrt(s-t);
        for (std::size_t i = 0; i < count; i += 8192) {
            auto out = std::span(normal).subspan(i,std::min<std::size_t>(8192,count-i));
            auto increment = stream.next(out.size());
            for (auto& v : increment) v *= initial;
            collect(root,increment,out);
            // The sampler queries in descending order.
            for (auto& v : out) v = -v/divisor;
        }
        if (xpu) return restored(std::move(normal),elements);
        return normal;
    }
};

void finite(Values values) {
    for (float v : values)
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite sampler state");
}

// Compute x0 first and then take the derivative. Replacing this by -v
// is algebraically equivalent but changes the reference's FP32 trajectory.
void derivative(Values x, Vec& denoised, float sigma) {
    for (std::size_t j = 0; j < x.size(); ++j) denoised[j] = (x[j]-denoised[j])/sigma;
}

// Integrate an interpolant through at most four sample values given
// the moments of its weight function. Expanding centered basis polynomials
// avoids a dependency on a linear algebra package or matrix inversion.
using Four = std::array<double,4>;
std::array<float,4> interpolation(const Four& nodes, const Four& moments, int count) {
    std::array<float,4> weights{};
    for (int j = 0; j < count; ++j) {
        Four poly{1};
        int degree = 0;
        for (int i = 0; i < count; ++i) {
            if (i == j) continue;
            const double denom = nodes[j]-nodes[i];
            require(denom != 0, "indistinguishable interpolation nodes");
            for (int k = ++degree; k >= 0; --k)
                poly[k] = ((k ? poly[k-1] : 0)-nodes[i]*poly[k])/denom;
        }
        double sum = 0;
        for (int k = 0; k < count; ++k) sum += poly[k]*moments[k];
        weights[j] = float(sum);
    }
    return weights;
}

template<class Model, class Normal>
void stochastic_adams(const SamplingPlan& p, std::span<float> x, Model model, Normal normal) {
    const bool pece = p.sampler == "sa_solver_pece";
    Vec times(p.sigmas.begin(),p.sigmas.end()-1);
    times[0] = p.eval_sigmas[0];
    const int count = int(times.size());
    const auto n = x.size();
    std::array<Vec,4> history;
    Vec predicted(x.begin(),x.end()), noise(n);
    for (int i = 0; i < count; ++i) {
        for (int j = 3; j > 0; --j) history[j].swap(history[j-1]);
        model(predicted,history[0]);
        // The corrector reuses the preceding predictor's exact noise.
        auto update = [&](int start, int order, std::span<float> out, bool correct) {
            const float s = times[start], t = times[start+1];
            const bool noisy = double(t) <= 0.8 && double(t) >= 1.0-0.8;
            const double h = double(log_snr(t))-log_snr(s);
            const double rate = noisy ? 2 : 1, decay = std::exp(-rate*h);
            // Moments of rate*exp(rate*z) on [-h,0].
            Four moments{-std::expm1(-rate*h)}, nodes{};
            for (int k = 1; k < order; ++k)
                moments[k] = -std::pow(-h,k)*decay - k/rate*moments[k-1];
            for (int k = 0; k < order; ++k) nodes[k] = double(log_snr(times[i-k]))-log_snr(t);
            const auto coefficients = interpolation(nodes,moments,order);
            const float ratio = (t/s)*float(noisy ? std::exp(-h) : 1.0);
            const float alpha = t*std::exp(log_snr(t));
            if (!correct && noisy && p.s_noise > 0) {
                normal(s,t,noise);
                const float amplitude = t*std::sqrt(float(-std::expm1(-2*h)))*p.s_noise;
                for (auto& v : noise) v *= amplitude;
            }
            for (std::size_t j = 0; j < n; ++j) {
                float residual = 0;
                for (int k = order-1; k >= 0; --k) residual += coefficients[k]*history[k][j];
                out[j] = ratio*x[j] + alpha*residual;
                if (noisy && p.s_noise > 0) out[j] += noise[j];
            }
        };
        if (i && (pece || i+1 < count)) {
            update(i-1,std::min({4,i+1,count-i}),x,true);
            if (pece) model(x,history[0]);
        }
        if (i+1 == count) std::copy(history[0].begin(),history[0].end(),x.begin());
        else update(i,std::min({3,i+1,count-1-i}),predicted,false);
    }
}

// ComfyUI's UniPC wrapper changes coordinates: it evaluates the model at
// the original sigma but integrates in a variance-preserving latent space.
struct UniTime {
    float sigma, conversion, alpha, deviation, lambda;
    explicit UniTime(float s) : sigma(s), conversion(std::sqrt(1+s*s)) {
        const float l = 0.5f*std::log(1/(1+s*s));
        const float variance = 1-std::exp(2*l);
        alpha = std::exp(l);
        deviation = std::sqrt(variance);
        lambda = l-0.5f*std::log(variance);
    }
};

template<class Model>
void unipc(const SamplingPlan& p, std::span<float> x, Model model) {
    const auto n = x.size();
    const int count = int(p.sigmas.size())-1, maximum = std::min(3,count-1);
    std::vector<UniTime> times;
    for (float t : p.sigmas) times.emplace_back(t == 0 ? 0.001f : t);
    Vec input(n), predicted(n), next;
    std::array<Vec,3> history;
    auto project = [&](const UniTime& time, Values state, Vec& out) {
        for (std::size_t j = 0; j < n; ++j) input[j] = state[j]*time.conversion;
        model(input,out);
        derivative(input,out,time.sigma);
        for (std::size_t j = 0; j < n; ++j)
            out[j] = (state[j]-time.deviation*out[j])/time.alpha;
    };
    for (auto& v : x) v /= times[0].conversion;
    project(times[0],x,history[0]);
    for (int i = 1; i <= count; ++i) {
        const auto& from = times[i-1];
        const auto& to = times[i];
        const int order = i < maximum ? i : std::min(maximum,count+1-i);
        const float h = from.lambda-to.lambda, phi1 = std::expm1(h);
        const float factor = p.sampler == "uni_pc" ? h : phi1;
        Four nodes{}, moments{};
        if (order > 1) {
            require(h != 0, "degenerate UniPC interval");
            float phi = phi1/h-1;
            int factorial = 1;
            for (int k = 0; k < order; ++k) {
                nodes[k] = k+1 == order ? 1.f : (from.lambda-times[i-k-2].lambda)/h;
                moments[k] = phi*factorial/factor;
                factorial *= k+2;
                phi = phi/h-1.f/factorial;
            }
        }
        auto update = [&](std::span<float> out, bool correct) {
            const int used = correct ? order : order-1;
            const auto weight = used == 1 ? std::array<float,4>{0.5f} : interpolation(nodes,moments,used);
            const float ratio = to.deviation/from.deviation;
            for (std::size_t j = 0; j < n; ++j) {
                const float clean = history[0][j];
                float residual = correct ? weight[order-1]*(next[j]-clean) : 0;
                for (int k = 0; k < order-1; ++k)
                    residual += weight[k]*((history[k+1][j]-clean)/float(nodes[k]));
                out[j] = ratio*x[j]-to.alpha*phi1*clean-to.alpha*factor*residual;
            }
        };
        update(predicted,false);
        if (i == count) {
            for (std::size_t j = 0; j < n; ++j) x[j] = predicted[j]/to.alpha;
        } else {
            project(to,predicted,next);
            update(x,true);
            history[2].swap(history[1]);
            history[1].swap(history[0]);
            history[0].swap(next);
        }
    }
}

} // namespace

SamplingPlan make_sampling_plan(const SamplingOptions& o) {
    const int limit = sde(solver(o.sampler)) || seeds(o.sampler) ? 100 : 1;
    require(o.eta >= 0 && o.eta <= limit && o.s_noise >= 0 && o.s_noise <= 100,
            "invalid stochastic sampler parameters");
    SamplingPlan p{schedule(o), {}, o.sampler, float(o.eta), float(o.s_noise), o.xpu_noise};
    p.eval_sigmas = evaluations(p);
    return p;
}

void integrate(const SamplingPlan& p, std::span<float> x, std::uint64_t seed,
               const Velocity& evaluate, const DrawNoise& draw, const Velocity& uncond) {
    require(!x.empty() && bool(evaluate), "missing initial latent or velocity callback");
    require(p.eval_sigmas == evaluations(p), "inconsistent sampling plan");
    const auto method = solver(p.sampler);
    require(method != "dpm_adaptive", "use integrate_adaptive for dynamic timesteps");
    const auto& grid = p.sigmas;
    const auto n = x.size();
    std::size_t eval = 0;
    const bool cfg = requires_uncond(method);
    require(!cfg || bool(uncond), "CFG++ sampler needs an unconditional velocity");
    Vec a(n), b, c, prediction, negative;
    std::array<Vec,3> history;
    float h1 = 0, h2 = 0;
    auto model = [&](Values input, Vec& output) {
        const float sigma = p.eval_sigmas.at(eval);
        finite(input);
        output.resize(n);
        evaluate(eval, input, output);
        if (cfg) {
            negative.resize(n);
            uncond(eval,input,negative);
            for (std::size_t j = 0; j < n; ++j) negative[j] = input[j]+sigma*negative[j];
            finite(negative);
        }
        ++eval;
        for (std::size_t j = 0; j < n; ++j)
            output[j] = input[j] + sigma*output[j];
        finite(output);
    };
    auto remember = [&](int depth) {
        for (int k = depth-1; k > 0; --k) history[k].swap(history[k-1]);
        history[0].swap(a);
    };

    // Ancestral noise uses seed+1 on CPU, seed on XPU. DPM++ SDE
    // always seeds BrownianTree with the original 64-bit entropy.
    GaussianStream generator(p.xpu_noise ? seed : seed+1,p.xpu_noise);
    Vec random;
    auto normal = [&](float s, float t) {
        random.resize(n);
        if (draw) draw(random);
        else {
            require(n%128 == 0, "noise injection needs packed 128-channel latent rows");
            const auto chw = sde(method)
                ? BrownianIncrement(p.sampler.ends_with("_gpu")).draw(seed,n,grid,s,t)
                : generator.tensor(n);
            const auto rows = n/128;
            for (std::size_t row = 0; row < rows; ++row)
                for (int patch = 0; patch < 4; ++patch)
                    for (int channel = 0; channel < 32; ++channel)
                        random[row*128 + patch*32 + channel] = chw[(channel*4+patch)*rows+row];
        }
    };
    auto perturb = [&](std::span<float> state, float coefficient, float s, float t) {
        if (coefficient == 0 || p.s_noise == 0) return;
        normal(s,t);
        for (std::size_t j = 0; j < n; ++j) state[j] += random[j]*p.s_noise*coefficient;
    };

    if (method.starts_with("sa_solver") || method.starts_with("uni_pc")) {
        if (method.starts_with("uni_pc")) unipc(p,x,model);
        else stochastic_adams(p,x,model,[&](float s, float t, Vec& noise){
            normal(s,t);
            noise.swap(random);
        });
        require(eval == p.eval_sigmas.size(), "incomplete predictor-corrector sampling plan");
        finite(x);
        return;
    }
    if (method == "dpm_fast") {
        prediction.resize(n);
        for (auto [order,start,stop] : fast_grid(grid)) {
            const float s = p.eval_sigmas.at(eval), t = std::exp(-stop);
            const float h = stop-start, mix = t*std::expm1(h);
            model(x,a);
            derivative(x,a,s);
            float correction = 0;
            if (order > 1) {
                const float mid = p.eval_sigmas.at(eval), scale = mid*std::expm1(h/order);
                for (std::size_t j = 0; j < n; ++j) prediction[j] = x[j]-scale*a[j];
                model(prediction,b);
                derivative(prediction,b,mid);
                correction = mix;
            }
            if (order == 3) {
                const float mid = p.eval_sigmas.at(eval), span = h*(2.f/3);
                const float scale = mid*std::expm1(span);
                const float change = mid*2*(std::expm1(span)/span-1);
                for (std::size_t j = 0; j < n; ++j)
                    prediction[j] = x[j]-scale*a[j]-change*(b[j]-a[j]);
                model(prediction,b);
                derivative(prediction,b,mid);
                correction = t/(2.f/3)*(std::expm1(h)/h-1);
            }
            for (std::size_t j = 0; j < n; ++j)
                x[j] = x[j]-mix*a[j]-(order > 1 ? correction*(b[j]-a[j]) : 0);
        }
        require(eval == p.eval_sigmas.size(), "incomplete DPM Fast sampling plan");
        finite(x);
        return;
    }

    for (std::size_t i = 0; i+1 < grid.size(); ++i) {
        const float s = p.eval_sigmas.at(eval), t = grid[i+1], dt = t-s;
        model(x, a);
        // Solvers ending with the clean prediction use it directly.
        if (t == 0 && ((cfg && method != "cfgpp_ud10_ab") || sde(method) || seeds(method) || method == "exp_heun_2_x0" || method == "dpmpp_2m" ||
            method == "euler_ancestral" || method == "lcm" || method == "ipndm" || method == "ipndm_v" || method == "er_sde" ||
            method == "lms" || method == "gradient_estimation")) {
            std::copy(a.begin(), a.end(), x.begin());
        } else if (method == "cfgpp_ud10_ab") {
            // Variable-step AB2 correction and a linear extrapolation
            // of the two latest clean predictions on the zero endpoint.
            const float source = s*std::exp(log_snr(s));
            const float target = t == 0 ? 1 : t*std::exp(log_snr(t));
            const float step = i ? dt/(s-grid[i-1]) : 0;
            const auto coefficients = weights(grid,i,i ? 2 : 1);
            b.resize(n);
            c.resize(n);
            for (std::size_t j = 0; j < n; ++j) {
                const float raw = (x[j]-source*negative[j])/s;
                const float d = i ? raw + 0.1f*step*(raw-b[j]) : raw;
                const float change = target*a[j]+t*d-x[j];
                const float slope = change/dt;
                const float multistep = coefficients[0]*slope + coefficients[1]*c[j];
                x[j] += i ? std::lerp(change,multistep,0.25f) : change;
                if (!t && i) x[j] = a[j]-s*((a[j]-history[0][j])/(s-grid[i-1]));
                b[j] = raw;
                c[j] = slope;
            }
            remember(1);
        } else if (method == "euler_cfg_pp" || method == "euler_ancestral_cfg_pp") {
            const float source = s*std::exp(log_snr(s)), target = t*std::exp(log_snr(t));
            const float eta = method == "euler_cfg_pp" ? 0.f : p.eta;
            const auto [down,up] = ancestral_split(source ? s/source : std::numeric_limits<float>::infinity(),t/target,eta);
            for (std::size_t j = 0; j < n; ++j)
                x[j] = target*a[j]+target*down*((x[j]-source*negative[j])/s);
            perturb(x,target*up,s,t);
        } else if (method == "dpmpp_2s_ancestral_cfg_pp") {
            const auto [down,up] = ancestral_split(s,t,p.eta);
            if (down == 0) std::copy(a.begin(),a.end(),x.begin());
            else {
                const float h = std::log(s)-std::log(down);
                const float ratio = p.eval_sigmas.at(eval)/std::exp(std::log(s));
                const float mix = -std::expm1(-0.5f*h);
                prediction.resize(n);
                for (std::size_t j = 0; j < n; ++j)
                    prediction[j] = ratio*(x[j]+(a[j]-negative[j]))+mix*a[j];
                // The second prediction replaces the negative branch as
                // well. The guided correction still uses the first x0.
                model(prediction,b);
                const float factor = std::exp(std::log(down))/std::exp(std::log(s));
                const float bias = -std::expm1(-h);
                for (std::size_t j = 0; j < n; ++j)
                    x[j] = factor*(x[j]+(a[j]-negative[j]))+bias*b[j];
            }
            perturb(x,up,s,t);
        } else if (method == "dpmpp_2m_cfg_pp") {
            const float h = std::log(s)-std::log(t), ratio = std::exp(-h);
            const float correction = i ? -std::expm1(-h)*(0.5f/(h1/h)) : 0;
            for (std::size_t j = 0; j < n; ++j) {
                const float mix = -ratio*negative[j]+(i ? correction*(a[j]-history[0][j]) : 0);
                x[j] = a[j]+mix+ratio*x[j];
            }
            a.swap(negative);
            remember(1);
            h1 = h;
        } else if (method == "gradient_estimation_cfg_pp") {
            derivative(x,negative,s);
            for (std::size_t j = 0; j < n; ++j) {
                x[j] = a[j]+t*negative[j];
                if (i) x[j] += dt*(negative[j]-history[0][j]);
            }
            a.swap(negative);
            remember(1);
        } else if (method == "lcm") {
            for (std::size_t j = 0; j < n; ++j) x[j] = (1-t)*a[j];
            perturb(x,t,s,t);
        } else if (method == "er_sde") {
            // Third-order extended reverse-time SDE in sigma/alpha.
            auto scale = [](float u){ return u*(std::exp(std::pow(u,0.3f))+10); };
            const float u = std::exp(-log_snr(s)), v = std::exp(-log_snr(t));
            const float ratio = scale(v)/scale(u), alpha = t/v;
            const float linear = alpha/(s/u)*ratio, bias = alpha*(1-ratio);
            const float delta = v-u, bin = -delta/200;
            double first = 0, second = 0;
            if (i) {
                for (int k = 0; k < 200; ++k) {
                    const float value = v+k*bin, factor = 1/scale(value);
                    first += factor;
                    second += (value-u)*factor;
                }
                b.resize(n);
            }
            const float w1 = alpha*(delta+float(first)*bin*scale(v));
            const float w2 = alpha*(0.5f*delta*delta+float(second)*bin*scale(v));
            for (std::size_t j = 0; j < n; ++j) {
                x[j] = linear*x[j]+bias*a[j];
                if (i) {
                    const float slope = (a[j]-history[0][j])/(u-h1);
                    x[j] += w1*slope;
                    if (i > 1) x[j] += w2*((slope-b[j])/((u-h2)/2));
                    b[j] = slope;
                }
            }
            perturb(x,alpha*std::sqrt(std::max(0.f,v*v-u*u*(ratio*ratio))),s,t);
            remember(1);
            h2 = h1;
            h1 = u;
        } else if (method == "ddpm") {
            derivative(x,a,s);
            const float start = 1/(1+s*s), stop = 1/(1+t*t), alpha = start/stop;
            const float scale = std::sqrt(1/alpha), stddev = std::sqrt(1-start);
            const float norm = std::sqrt(1+s*s);
            for (std::size_t j = 0; j < n; ++j)
                x[j] = scale*(x[j]/norm - (1-alpha)*a[j]/stddev);
            if (t > 0) {
                perturb(x,std::sqrt((1-alpha)*(1-stop)/(1-start)),s,t);
                const float amplitude = std::sqrt(1+t*t);
                for (auto& v : x) v *= amplitude;
            }
        } else if (method.starts_with("res_multistep")) {
            const auto [down,up] = ancestral_split(s,t,method.starts_with("res_multistep_ancestral") ? p.eta : 0.f);
            const auto& base = cfg ? negative : a;
            if (!i || !down) {
                for (std::size_t j = 0; j < n; ++j) {
                    const float slope = (x[j]-base[j])/s;
                    x[j] = cfg ? a[j]+down*slope : x[j]+(down-s)*slope;
                }
            } else {
                const float h = std::log(s)-std::log(down);
                const float fraction = (std::log(h1)-std::log(grid[i-1]))/h;
                const float phi = -std::expm1(-h)/h;
                const float previous = (1-phi)/h/fraction;
                const float ratio = std::exp(-h);
                for (std::size_t j = 0; j < n; ++j) {
                    if (cfg) x[j] += a[j]-base[j];
                    x[j] = ratio*x[j] + h*((phi-previous)*base[j]+previous*history[0][j]);
                }
            }
            if (cfg) a.swap(negative);
            perturb(x,up,s,t);
            h1 = down;
            remember(1);
        } else if (method == "dpmpp_sde") {
            // The midpoint and full-step perturbations are *overlapping*
            // Brownian increments, both starting at the same sigma.
            const float mid = p.eval_sigmas.at(eval);
            const float start = log_snr(s), middle = start + 0.5f*(log_snr(t)-start);
            const float alpha = s*std::exp(start);
            auto stage = [&](std::span<float> out, Values clean, float sigma, float lambda) {
                const auto [down,up] = ancestral_split(std::exp(-start),std::exp(-lambda),p.eta);
                const float h = -std::log(down)-start, signal = sigma*std::exp(lambda);
                const float ratio = signal/alpha*std::exp(-h), mix = -signal*std::expm1(-h);
                for (std::size_t j = 0; j < n; ++j) out[j] = ratio*x[j]+mix*clean[j];
                perturb(out,signal*up,s,sigma);
            };
            prediction.resize(n);
            stage(prediction,a,mid,middle);
            model(prediction,b);
            stage(x,b,t,log_snr(t));
        } else if (seeds(method)) {
            // Explicit exponential RK in log-SNR time. Each stage reuses
            // the previous stochastic increment with exponential decay.
            const bool third = method == "seeds_3";
            const float r1 = third ? 1.f/3 : method == "seeds_2" ? 0.5f : 1.f, r2 = 2.f/3;
            const float h = log_snr(t)-log_snr(s), adjusted = h*(1+p.eta);
            Vec carry;
            auto stage = [&](std::span<float> out, const Vec& slope, float r, float previous,
                             float sigma, float from, bool midpoint) {
                const float lambda = std::lerp(log_snr(s),log_snr(t),r);
                const float mix = -std::expm1(-r*adjusted);
                const float weighted = previous == 0 ? 0 : midpoint ? mix : (1-mix/(r*adjusted))*r/previous;
                const float signal = sigma*std::exp(lambda), ratio = sigma/s*std::exp(-r*h*p.eta);
                for (std::size_t j = 0; j < n; ++j)
                    out[j] = ratio*x[j] + signal*((mix-weighted)*a[j]+weighted*slope[j]);
                if (p.eta > 0 && p.s_noise > 0) {
                    const float segment = (previous-r)*h*p.eta;
                    const float decay = std::exp(segment), scale = std::sqrt(-std::expm1(2*segment));
                    carry.resize(n);
                    // r=1 for exponential Heun. Comfy consumes a second
                    // draw even for the resulting zero-length segment.
                    normal(from,sigma);
                    for (std::size_t j = 0; j < n; ++j) {
                        carry[j] = decay*carry[j] + scale*random[j];
                        out[j] += carry[j]*sigma*p.s_noise;
                    }
                }
            };
            prediction.resize(n);
            const float u = p.eval_sigmas.at(eval);
            stage(prediction,a,r1,0,u,s,false);
            model(prediction,b);
            if (third) {
                const float v = p.eval_sigmas.at(eval);
                stage(prediction,b,r2,r1,v,u,false);
                model(prediction,c);
                stage(x,c,1,r2,t,v,false);
            } else stage(x,b,1,r1,t,u,method == "seeds_2");
        } else if (method == "dpmpp_2m") {
            const float h = std::log(s)-std::log(t);
            const float correction = i ? 0.5f/(h1/h) : 0;
            const float ratio = std::exp(std::log(t))/std::exp(std::log(s));
            const float mix = -std::expm1(-h);
            for (std::size_t j = 0; j < n; ++j) {
                const float clean = i ? (1+correction)*a[j] - correction*history[0][j] : a[j];
                x[j] = ratio*x[j] + mix*clean;
            }
            remember(1);
            h1 = h;
        } else if (sde(method) || method == "exp_heun_2_x0") {
            // Exponential integrators for the CONST flow parameterization:
            // lambda = log((1-sigma)/sigma), alpha = sigma*exp(lambda).
            const bool heun = method == "exp_heun_2_x0", third = method == "dpmpp_3m_sde";
            const float h = log_snr(t)-log_snr(s);
            const float eta = heun ? 0 : p.eta;
            const float interval = h*(1+eta);
            const float ratio = t/s*std::exp(-h*eta);
            const float mix = -std::expm1(-interval);
            const float alpha = t*std::exp(log_snr(t));
            const float phi2 = 1-mix/interval;
            if (heun) {
                prediction.resize(n);
                for (std::size_t j = 0; j < n; ++j)
                    prediction[j] = ratio*x[j] + alpha*mix*a[j];
                model(prediction, b);
                for (std::size_t j = 0; j < n; ++j)
                    x[j] = ratio*x[j] + alpha*((mix-phi2)*a[j]+phi2*b[j]);
            } else {
                const float r = h1/h, r_prev = h2/h, phi3 = phi2/interval - 0.5f;
                const float weight = method == "dpmpp_2m_sde" ? mix*0.5f : phi2;
                for (std::size_t j = 0; j < n; ++j) {
                    x[j] = ratio*x[j]+alpha*mix*a[j];
                    if (i == 0) continue;
                    const float slope = (a[j]-history[0][j])/r;
                    if (third && i >= 2) {
                        const float previous = (history[0][j]-history[1][j])/r_prev;
                        const float second = (slope-previous)/(r+r_prev);
                        x[j] += alpha*phi2*(slope + second*r) - alpha*phi3*second;
                    } else x[j] += alpha*weight*slope;
                }
                perturb(x,t*std::sqrt(-std::expm1(-2*h*eta)),s,t);
                remember(third ? 2 : 1);
                h2 = h1;
                h1 = h;
            }
        } else if (ancestral(method) && t > 0) {
            // Rectified flow uses a different deterministic endpoint and
            // renormalizes signal amplitude before adding fresh noise.
            const float down = down_sigma(s,t,p.eta);
            if (method == "dpm_2_ancestral") {
                const float mid = p.eval_sigmas.at(eval);
                derivative(x,a,s);
                prediction.resize(n);
                for (std::size_t j = 0; j < n; ++j) prediction[j] = x[j]+(mid-s)*a[j];
                model(prediction,b);
                derivative(prediction,b,mid);
                for (std::size_t j = 0; j < n; ++j) x[j] += (down-s)*b[j];
            } else {
                if (method == "dpmpp_2s_ancestral") {
                    const float r = p.eval_sigmas.at(eval)/s;
                    prediction.resize(n);
                    for (std::size_t j = 0; j < n; ++j) prediction[j] = r*x[j]+(1-r)*a[j];
                    model(prediction,a);
                }
                const float r = down/s;
                for (std::size_t j = 0; j < n; ++j) x[j] = r*x[j]+(1-r)*a[j];
            }
            if (p.eta > 0) {
                const float scale = (1-t)/(1-down);
                for (float& v : x) v *= scale;
                const float variance = t*t - down*down*((1-t)*(1-t))/((1-down)*(1-down));
                perturb(x,std::sqrt(std::max(variance,0.f)),s,t);
            }
        } else if (method == "lms" || method == "ab3" || method == "ipndm" ||
                   method == "deis" || method == "ipndm_v" ||
                   method == "gradient_estimation") {
            derivative(x,a,s);
            if (method == "ab3" && i == 0) {
                const float mid = p.eval_sigmas.at(eval);
                prediction.resize(n);
                for (std::size_t j = 0; j < n; ++j) prediction[j] = x[j]+(dt/2)*a[j];
                model(prediction,b);
                derivative(prediction,b,mid);
                for (std::size_t j = 0; j < n; ++j) x[j] += dt*b[j];
            } else if (method == "gradient_estimation") {
                for (std::size_t j = 0; j < n; ++j) {
                    x[j] += dt*a[j];
                    if (i) x[j] += dt*(a[j]-history[0][j]);
                }
            } else {
                const int order = std::min(int(i+1), (method == "ab3" || method == "deis") ? 3 : 4);
                constexpr float coefficients[4][4]{{1},{3,-1},{23,-16,5},{55,-59,37,-9}};
                constexpr float divisor[]{1,2,12,24};
                std::array<float,4> w{};
                if (method == "ipndm")
                    std::copy_n(coefficients[order-1], order, w.begin());
                else if (method == "ipndm_v") w = ipndm_weights(grid,int(i));
                else if (method == "deis") w = deis_weights(grid,int(i),order);
                else w = weights(grid,i,order);
                for (std::size_t j = 0; j < n; ++j) {
                    float change = w[0]*a[j];
                    for (int k = 1; k < order; ++k) change += w[k]*history[k-1][j];
                    if (method == "ipndm") change = dt*change/divisor[order-1];
                    if (method == "ipndm_v") change = dt*change;
                    x[j] += change;
                }
            }
            remember(method == "gradient_estimation" ? 1 : method == "ab3" ? 2 : 3);
        } else {
            // DDIM is an Euler alias in Comfy without an inpainting mask.
            // Heun and DPM2 both fall back to Euler for the final interval.
            derivative(x,a,s);
            if (method == "euler" || method == "ddim" || (t == 0 && method != "midpoint")) {
                for (std::size_t j = 0; j < n; ++j) x[j] += dt*a[j];
            } else {
                const float mid = p.eval_sigmas.at(eval);
                prediction.resize(n);
                for (std::size_t j = 0; j < n; ++j) prediction[j] = x[j]+(mid-s)*a[j];
                model(prediction,b);
                derivative(prediction,b,mid);
                if (method == "heunpp2") {
                    const float next = grid[i+2];
                    if (next > 0) {
                        for (std::size_t j = 0; j < n; ++j) prediction[j] += (next-mid)*b[j];
                        model(prediction,c);
                        derivative(prediction,c,next);
                    }
                    const float w = (next > 0 ? 3 : 2)*grid[0], w2 = mid/w, w3 = next/w;
                    for (std::size_t j = 0; j < n; ++j)
                        x[j] += dt*((1-w2-w3)*a[j] + w2*b[j] + (next > 0 ? w3*c[j] : 0));
                } else if (method == "heun") {
                    for (std::size_t j = 0; j < n; ++j) x[j] += dt*((a[j]+b[j])/2);
                } else {
                    for (std::size_t j = 0; j < n; ++j) x[j] += dt*b[j];
                }
            }
        }
    }
    require(eval == p.eval_sigmas.size(), "incomplete sampling plan");
    finite(x);
}

// Embedded order-2/order-3 DPM Solver. Both estimates reuse the same
// initial and one-third evaluations. A rejected trial leaves the latent
// and previous low-order estimate untouched. It still consumes three
// model calls. Cap work if the local tolerance cannot be met.
void integrate_adaptive(const SamplingPlan& p, std::span<float> x, const AdaptiveVelocity& evaluate) {
    require(p.sampler == "dpm_adaptive" && evaluations(p) == p.eval_sigmas, "invalid adaptive plan");
    require(!x.empty() && bool(evaluate), "missing initial latent or adaptive velocity callback");
    const std::size_t n = x.size();
    Vec first(n), middle(n), last(n), input(n), low(n), high(n), previous(x.begin(),x.end());
    float time = -std::log(p.sigmas.front());
    const float end = -std::log(p.sigmas[p.sigmas.size()-2]);
    double proposed = 0.05;
    std::size_t calls = 0;
    while (time < end-1e-5f) {
        require(calls < 600, "DPM adaptive exceeded 600 evaluations");
        const float stop = std::min(end,time+float(proposed));
        const auto sigmas = adaptive_trial(time,stop);
        auto evaluate_slope = [&](Values state, Vec& slope) {
            finite(state);
            const float s = sigmas[calls%3];
            evaluate(calls++,sigmas,state,slope);
            for (std::size_t j = 0; j < n; ++j) slope[j] = (state[j]-(state[j]+s*slope[j]))/s;
            finite(slope);
        };
        const float h = stop-time, u = (1.f/3)*h, v = (2.f/3)*h, t = std::exp(-stop);
        const float part1 = sigmas[1]*std::expm1(u), part2 = sigmas[2]*std::expm1(v);
        const float change = sigmas[2]*2*(std::expm1(v)/v-1);
        evaluate_slope(x,first);
        for (std::size_t j = 0; j < n; ++j) input[j] = x[j]-part1*first[j];
        evaluate_slope(input,middle);
        for (std::size_t j = 0; j < n; ++j)
            input[j] = x[j]-part2*first[j]-change*(middle[j]-first[j]);
        evaluate_slope(input,last);

        const float mix = t*std::expm1(h);
        const float linear = t/(2.f/3)*std::expm1(h), quadratic = t/(2.f/3)*(std::expm1(h)/h-1);
        double scaled_error = 0;
        for (std::size_t j = 0; j < n; ++j) {
            const float base = x[j]-mix*first[j];
            low[j] = base-linear*(middle[j]-first[j]);
            high[j] = base-quadratic*(last[j]-first[j]);
            const float tolerance = std::max(0.0078f,0.05f*std::max(std::abs(low[j]),std::abs(previous[j])));
            const float e = (low[j]-high[j])/tolerance;
            scaled_error += double(e)*e;
        }
        const float error = float(std::sqrt(scaled_error/n));
        require(std::isfinite(error), "nonfinite DPM adaptive estimate");
        // Comfy defaults p=0, i=1, d=0 and controller order 3.
        const double factor = 1+std::atan(std::pow(1/(error+1e-8),1./3)-1);
        proposed *= factor;
        if (factor >= 0.81) {
            previous.swap(low);
            std::copy(high.begin(),high.end(),x.begin());
            time = stop;
        }
    }
    finite(x);
}

} // namespace xe2::imagegen
