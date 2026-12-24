// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU launch-recorder tests for multi-slot dispatch seams that otherwise only run inside GPU engine bodies.
#include "gemma4_model.hpp"
#include "qwen3_hybrid_model.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

struct Q3FakeRuntime {
    ze_kernel_handle_t k_plain = reinterpret_cast<ze_kernel_handle_t>((uintptr_t)0x1001);
    ze_kernel_handle_t k_add = reinterpret_cast<ze_kernel_handle_t>((uintptr_t)0x1002);
    int plain_calls = 0;
    int add_calls = 0;
    bool wrong_kernel = false;
    void* last_hidden = nullptr;
    void* last_residual = nullptr;
    void* last_weight = nullptr;
    void* last_norm = nullptr;
    int last_h = 0;
    float last_eps = 0.0f;

    void launch(ze_kernel_handle_t k, uint32_t, int, int, int, int, int,
                void* hidden, void* weight, void* norm, int H, float eps) {
        if (k != k_plain) {
            wrong_kernel = true;
            return;
        }
        ++plain_calls;
        last_hidden = hidden;
        last_weight = weight;
        last_norm = norm;
        last_h = H;
        last_eps = eps;
    }
    void launch(ze_kernel_handle_t k, uint32_t gx, int, int, int, int, int,
                void* hidden, void* residual, void* weight, void* norm, int H, float eps) {
        if (k != k_add) {
            wrong_kernel = true;
            return;
        }
        ++add_calls;
        last_hidden = hidden;
        last_residual = residual;
        last_weight = weight;
        last_norm = norm;
        last_h = H;
        last_eps = eps;
        float* h = (float*)hidden;
        const float* r = (const float*)residual;
        for (int i = 0; i < (int)gx * H; ++i) h[i] += r[i];
    }
};

struct Q3FakeEngine {
    Q3FakeRuntime l0_;
    ze_kernel_handle_t k_rmsnorm_1pw_ = l0_.k_plain;
    ze_kernel_handle_t k_add_rmsnorm_1pw_ = l0_.k_add;
    void* d_hidden_ = nullptr;
    void* d_o_out_ = nullptr;
    void* d_mlp_out_ = nullptr;
    void* d_norm_ = nullptr;
};

void test_q3_input_norm_residual() {
    constexpr int H = 4;
    constexpr float eps = 1e-6f;
    float w[H] = {1.0f, 1.0f, 1.0f, 1.0f};

    auto run_case = [&](const char* name, int rows, int layer, std::vector<float> hidden,
                        const std::vector<float>& attn, const std::vector<float>& mlp,
                        const std::vector<float>& expected) {
        Q3FakeEngine e;
        std::vector<float> norm((size_t)rows * H, 0.0f);
        std::vector<float> attn_copy = attn;
        std::vector<float> mlp_copy = mlp;
        e.d_hidden_ = hidden.data();
        e.d_o_out_ = attn_copy.data();
        e.d_mlp_out_ = mlp_copy.data();
        e.d_norm_ = norm.data();
        xe2::q3_slot_input_norm(e, layer, rows, H, (void*)w, eps);

        const bool operands = e.l0_.last_hidden == e.d_hidden_ && e.l0_.last_weight == (void*)w &&
                              e.l0_.last_norm == e.d_norm_ && e.l0_.last_h == H && e.l0_.last_eps == eps &&
                              !e.l0_.wrong_kernel;
        const bool launch = layer == 0
                                ? e.l0_.plain_calls == 1 && e.l0_.add_calls == 0 && e.l0_.last_residual == nullptr
                                : e.l0_.plain_calls == 0 && e.l0_.add_calls == 1 && e.l0_.last_residual == e.d_mlp_out_;
        check(hidden == expected && operands && launch, name);
    };

    run_case("Q3 slot input norm: layer 0 performs no residual add ([0] reference)", 1, 0,
             {1, 2, 3, 4}, {90, 91, 92, 93}, {10, 11, 12, 13},
             {1, 2, 3, 4});
    run_case("Q3 slot input norm: lone survivor [1] adds the MLP down projection", 1, 3,
             {2, 4, 6, 8}, {90, 91, 92, 93}, {0.5f, -1.0f, 2.0f, 4.0f},
             {2.5f, 3, 8, 12});
    run_case("Q3 slot input norm: batch [0,1] adds matching MLP rows", 2, 5,
             {1, 0, -1, 2, 3, 1, 0, -2},
             {90, 91, 92, 93, 94, 95, 96, 97},
             {0.25f, 0.5f, 0.75f, 1.0f, -0.25f, -0.5f, -0.75f, -1.0f},
             {1.25f, .5f, -.25f, 3, 2.75f, .5f, -.75f, -3});
    run_case("Q3 slot input norm: batch [1,0] preserves row order while adding MLP rows", 2, 7,
             {3, 1, 0, -2, 1, 0, -1, 2},
             {90, 91, 92, 93, 94, 95, 96, 97},
             {1.0f, 0.75f, 0.5f, 0.25f, -1.0f, -0.75f, -0.5f, -0.25f},
             {4, 1.75f, .5f, -1.75f, 0, -.75f, -1.5f, 1.75f});
}

template<class T>
concept RingEngine = requires(T& e) { e.reset_slot(0); };
static_assert(!RingEngine<xe2::Gemma4Engine>);

struct GemmaFakeCfg {
    int hidden_size = 4;
    int num_layers = 1;
    int per_layer_input = 256;
    int vocab_size = 16;
    float rms_norm_eps = 1e-6f;
};

struct PleFakeRuntime {
    ze_kernel_handle_t k_bf16 = reinterpret_cast<ze_kernel_handle_t>((uintptr_t)0x2001);
    ze_kernel_handle_t k_i8 = reinterpret_cast<ze_kernel_handle_t>((uintptr_t)0x2002);
    int bf16_calls = 0;
    int i8_calls = 0;
    bool bad_launch = false;
    bool i8_shape_ok = false;
    bool bf16_shape_ok = false;
    void* bf16_table_low = nullptr;
    void* bf16_table_high = nullptr;
    void* i8_table_low = nullptr;
    void* i8_table_high = nullptr;
    void* i8_scale_low = nullptr;
    void* i8_scale_high = nullptr;

    void launch(ze_kernel_handle_t k, uint32_t gx, uint32_t gy, int, int, int, int,
                void*, void*, void* table_low, void* table_high, void*, void*,
                int layers, int split_token, float) {
        if (k != k_bf16) {
            bad_launch = true;
            return;
        }
        ++bf16_calls;
        bf16_table_low = table_low;
        bf16_table_high = table_high;
        bf16_shape_ok = gx == 1 && gy >= 1 && layers == 1 && split_token == 8;
    }

    void launch(ze_kernel_handle_t k, uint32_t gx, uint32_t gy, int, int, int, int,
                void*, void*, void* table_low_v, void* table_high_v,
                void* scales_low_v, void* scales_high_v, void* tokens_v, void* output_v,
                int layers, int split_token, float) {
        if (k != k_i8) {
            bad_launch = true;
            return;
        }
        ++i8_calls;
        i8_table_low = table_low_v;
        i8_table_high = table_high_v;
        i8_scale_low = scales_low_v;
        i8_scale_high = scales_high_v;
        i8_shape_ok = gx == 1 && gy >= 1 && gy <= 7 && layers == 1 && split_token == 8;
        if (!i8_shape_ok || !table_low_v || !table_high_v || !scales_low_v || !scales_high_v || !tokens_v || !output_v) {
            bad_launch = true;
            return;
        }
        const auto* table_low = (const int8_t*)table_low_v;
        const auto* table_high = (const int8_t*)table_high_v;
        const auto* scales_low = (const float*)scales_low_v;
        const auto* scales_high = (const float*)scales_high_v;
        const int* tokens = (const int*)tokens_v;
        float* output = (float*)output_v;
        for (int row = 0; row < (int)gy; ++row) {
            const int token = tokens[row];
            if (token < 0 || token >= 16) {
                bad_launch = true;
                return;
            }
            const bool low = token < 8;
            const int local = low ? token : token - 8;
            const int8_t* table = low ? table_low : table_high;
            const float* scales = low ? scales_low : scales_high;
            for (int g = 0; g < 2; ++g)
                output[(size_t)row * 2 + g] = (float)table[(size_t)local * 256 + g * 128] * scales[(size_t)local * 2 + g];
        }
    }
};

struct GemmaPleFakeEngine {
    GemmaFakeCfg cfg_;
    PleFakeRuntime l0_;
    xe2::Gemma4PleDtype ple_dtype_ = xe2::Gemma4PleDtype::Int8;
    ze_kernel_handle_t k_ple_inputs_ = l0_.k_bf16;
    ze_kernel_handle_t k_ple_inputs_i8_ = l0_.k_i8;
    void* ple_embeddings_[2] = {};
    void* ple_scales_[2] = {};
    void* d_ple_projected_ = nullptr;
    void* ple_projection_norm_ = nullptr;
    void* d_tok_ids_ = nullptr;
    void* d_ple_inputs_ = nullptr;
    void* d_hidden_ = nullptr;
    void* ple_model_projection_ = nullptr;
    int project_m = 0;
    int project_h = 0;
    int project_n = 0;

    void launch_ple_project(void*, void*, void*, int M, int H, int N, float) {
        project_m = M;
        project_h = H;
        project_n = N;
    }
};

struct PleHarness {
    std::array<int8_t, 8 * 256> low{};
    std::array<int8_t, 8 * 256> high{};
    std::array<uint16_t, 8 * 256> bf16_low{};
    std::array<uint16_t, 8 * 256> bf16_high{};
    std::array<float, 16> sl{};
    std::array<float, 16> sh{};
    std::array<int, 7> toks{15, 3, 12, 4, 11, 7, 8};
    std::array<float, 14> result{};
    std::array<uint16_t, 256> projected{};
    std::array<uint16_t, 256> norm{};
    GemmaPleFakeEngine e;

    PleHarness() {
        for (int t = 0; t < 8; ++t) {
            for (int i = 0; i < 256; ++i) {
                low[(size_t)t * 256 + i] = (int8_t)(t + 1);
                high[(size_t)t * 256 + i] = (int8_t)-(t + 1);
            }
            sl[(size_t)t * 2] = 2.0f;
            sl[(size_t)t * 2 + 1] = 3.0f;
            sh[(size_t)t * 2] = 4.0f;
            sh[(size_t)t * 2 + 1] = 5.0f;
        }
        for (size_t i = 0; i < bf16_low.size(); ++i) {
            bf16_low[i] = (uint16_t)(0x3f80 + (i % 7));
            bf16_high[i] = (uint16_t)(0xbf80 + (i % 5));
        }
        e.ple_embeddings_[0] = low.data();
        e.ple_embeddings_[1] = high.data();
        e.ple_scales_[0] = sl.data();
        e.ple_scales_[1] = sh.data();
        e.d_tok_ids_ = toks.data();
        e.d_ple_inputs_ = result.data();
        e.d_ple_projected_ = projected.data();
        e.ple_projection_norm_ = norm.data();
    }
};

void test_gemma4_prepare_ple_int8() {
    const std::array<float, 14> expected{-32, -40, 8, 12, -20, -25, 10, 15, -16, -20, 16, 24, -4, -5};

    {
        PleHarness h;
        xe2::gemma4_prepare_ple(h.e, 7);
        check(h.result == expected && h.e.l0_.i8_calls == 1 && h.e.l0_.bf16_calls == 0 &&
                  h.e.l0_.i8_shape_ok && !h.e.l0_.bad_launch &&
                  h.e.l0_.i8_scale_low == (void*)h.sl.data() && h.e.l0_.i8_scale_high == (void*)h.sh.data() &&
                  h.e.l0_.i8_table_low == (void*)h.low.data() && h.e.l0_.i8_table_high == (void*)h.high.data() &&
                  h.e.project_m == 7 && h.e.project_h == 4 && h.e.project_n == 256,
              "Gemma PLE batched slots dispatch selects INT8 and exact raw scaled rows");
    }
    for (int row = 0; row < 7; ++row) {
        PleHarness h;
        h.e.d_tok_ids_ = h.toks.data() + row;
        xe2::gemma4_prepare_ple(h.e, 1);
        check(h.e.l0_.i8_calls == 1 && h.e.l0_.i8_shape_ok && !h.e.l0_.bad_launch &&
                  h.result[0] == expected[(size_t)row * 2] && h.result[1] == expected[(size_t)row * 2 + 1],
              "Gemma PLE single-row slot exact scaled token " + std::to_string(h.toks[(size_t)row]));
    }
    {
        PleHarness h;
        h.e.ple_dtype_ = xe2::Gemma4PleDtype::Bf16;
        h.e.ple_embeddings_[0] = h.bf16_low.data();
        h.e.ple_embeddings_[1] = h.bf16_high.data();
        xe2::gemma4_prepare_ple(h.e, 2);
        check(h.e.l0_.bf16_calls == 1 && h.e.l0_.i8_calls == 0 && h.e.l0_.bf16_shape_ok &&
                  !h.e.l0_.bad_launch && h.e.l0_.bf16_table_low == (void*)h.bf16_low.data() &&
                  h.e.l0_.bf16_table_high == (void*)h.bf16_high.data(),
              "Gemma PLE BF16 control dispatches distinct unscaled table halves");
    }
}

void test_gemma4_moe_cache_slot_guard() {
    constexpr int E = 128;
    constexpr uint64_t bpe = 1024;
    auto throws = [&](int requested, int slots, uint64_t free_bytes) {
        try {
            (void)xe2::gemma4_moe_cache_slots(requested, E, slots, free_bytes, bpe);
            return false;
        } catch (const std::runtime_error&) {
            return true;
        }
    };
    check(throws(16, 2, 1024 * 1024), "Gemma MoE cache: explicit 16/128 slots is refused with two decode requests");
    check(!throws(128, 2, 128 * bpe) && xe2::gemma4_moe_cache_slots(128, E, 2, 128 * bpe, bpe) == 128,
          "Gemma MoE cache: explicit fully resident 128/128 slots is allowed at the exact byte boundary");
    check(throws(0, 2, 127 * bpe), "Gemma MoE cache: auto-fit 127/128 slots is refused with two decode requests");
    check(throws(0, 2, 0), "Gemma MoE cache: auto-fit with no free expert bytes is refused with two decode requests");
    check(!throws(0, 2, 128 * bpe) && xe2::gemma4_moe_cache_slots(0, E, 2, 128 * bpe, bpe) == 128,
          "Gemma MoE cache: auto-fit full residency is allowed with two decode requests");
    check(!throws(0, 1, 127 * bpe) && xe2::gemma4_moe_cache_slots(0, E, 1, 127 * bpe, bpe) == 127,
          "Gemma MoE cache: partial auto-fit remains allowed for one decode request");
    check(!throws(16, 1, 128 * bpe) && xe2::gemma4_moe_cache_slots(16, E, 1, 128 * bpe, bpe) == 16,
          "Gemma MoE cache: explicit partial cache remains allowed for one decode request");
}

} // namespace

int main() {
    test_q3_input_norm_residual();
    test_gemma4_prepare_ple_int8();
    test_gemma4_moe_cache_slot_guard();
    if (g_fail) {
        std::printf("test_engine_slot_dispatch_cpu: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("test_engine_slot_dispatch_cpu: ALL PASSED\n");
    return 0;
}
