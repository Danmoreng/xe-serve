// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Pure CPU unit tests for Hy4.1-flash (hy_v4_flash) native EXL3 (mul1) support:
//   1. Fail-closed codebook & bitrate gates (mul1 ONLY, reject mcg/3inst/1.5/4.5/7.0/8.0 bpw).
//   2. Hy41Exl3ExpertLayout exact byte sizes & 256-byte-aligned offsets (unfused 3-proj + fused gate_up+down).
//   3. Hy41Exl3FitPlan across 1x B70 (30.3 GiB) and 2x B70 --tp 2 (60.6 GiB) for 2.0..6.0 bpw,
//      verifying 2.5 bpw and 3.0 bpw fit 100% of all 20,992 experts in 2x B70 VRAM with 0 PCIe streaming.
//   4. hy41_detect_exl3_checkpoint() on valid split/fused checkpoints, non-EXL3 checkpoints,
//      and fail-closed rejections (mcg, missing codebook provenance, bad bitrates, bad shapes).
//   5. Pure-CPU super-tile expert slot packing into 256-byte-aligned slots.

#include "hy41_exl3.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace xe2;

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        ++g_checks;                                                            \
        if (!(cond)) {                                                         \
            ++g_failed;                                                        \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                   \
            std::printf(__VA_ARGS__);                                          \
            std::printf("\n");                                                 \
        }                                                                      \
    } while (0)

bool throws_with(const std::function<void()>& fn, const char* needle = nullptr) {
    try {
        fn();
    } catch (const std::exception& e) {
        if (needle != nullptr && std::string(e.what()).find(needle) == std::string::npos) {
            std::printf("  (threw '%s', expected '%s')\n", e.what(), needle);
            return false;
        }
        return true;
    }
    return false;
}

struct MockTensorView {
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    std::string dtype;
    std::vector<int64_t> shape;
};

class MockSafetensorsStore {
public:
    bool has(const std::string& name) const { return tensors_.count(name) > 0; }
    const MockTensorView& get(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("missing tensor: " + name);
        return it->second;
    }
    const std::unordered_map<std::string, MockTensorView>& tensors() const { return tensors_; }
    const std::unordered_map<std::string, std::string>& metadata() const { return metadata_; }

    void set_meta(const std::string& k, const std::string& v) { metadata_[k] = v; }

    void add_tensor(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape,
                    std::vector<uint8_t> bytes) {
        storage_.push_back(std::move(bytes));
        const auto& buf = storage_.back();
        tensors_[name] = MockTensorView{buf.empty() ? nullptr : buf.data(), buf.size(), dtype, shape};
    }

    void add_zero_tensor(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape,
                         size_t nbytes) {
        // Store header-only / tiny sentinel for large mock tensors or full zero buffer if small
        storage_.emplace_back(nbytes, 0);
        const auto& buf = storage_.back();
        tensors_[name] = MockTensorView{buf.data(), buf.size(), dtype, shape};
    }

    void add_mul1(const std::string& base, uint32_t val = kExl3Mul1Const) {
        std::vector<uint8_t> b(4);
        std::memcpy(b.data(), &val, 4);
        add_tensor(base + ".mul1", "I32", {}, std::move(b));
    }

    void add_exl3_proj(const std::string& base, int K, int N, int bits2, bool with_mul1_tensor = true) {
        const size_t tr_bytes = static_cast<size_t>(K / 16) * static_cast<size_t>(N / 16) *
                                static_cast<size_t>(8 * bits2) * sizeof(uint16_t);
        add_zero_tensor(base + ".trellis", "I16", {K / 16, N / 16, 8 * bits2}, tr_bytes);
        add_zero_tensor(base + ".suh", "F16", {K}, static_cast<size_t>(K) * 2);
        add_zero_tensor(base + ".svh", "F16", {N}, static_cast<size_t>(N) * 2);
        if (with_mul1_tensor) add_mul1(base);
    }

private:
    std::unordered_map<std::string, MockTensorView> tensors_;
    std::unordered_map<std::string, std::string> metadata_;
    std::vector<std::vector<uint8_t>> storage_;
};

Hy41Config make_official_hy41_42layer_cfg() {
    Hy41Config cfg;
    cfg.num_hidden_layers = 42;
    cfg.is_swa_layer.assign(42, true);
    // Official Hy4.1-flash: 12 DSA layers + 30 SWA layers
    for (int i = 0; i < 12; ++i) {
        cfg.is_swa_layer[static_cast<size_t>(i * 3 + 2)] = false;
    }
    cfg.is_moe_layer.assign(42, true);
    cfg.is_moe_layer[0] = false;  // layer 0 dense, layers 1..41 LatentMoE
    cfg.engram_layer_indices = {1, 11, 21, 31};
    cfg.engram_layer_ids_1based = {2, 12, 22, 32};
    return cfg;
}

void test_codebook_and_bitrate_gates() {
    hy41_exl3_check_codebook("mul1", "test");
    CHECK(throws_with([] { hy41_exl3_check_codebook("mcg", "test"); }, "mul1"), "reject mcg codebook");
    CHECK(throws_with([] { hy41_exl3_check_codebook("3inst", "test"); }, "mul1"), "reject 3inst codebook");
    CHECK(throws_with([] { hy41_exl3_check_codebook("", "test"); }, "mul1"), "reject empty codebook");

    const std::array<int, 7> expected_b2 = {4, 5, 6, 7, 8, 10, 12};
    for (size_t i = 0; i < kHy41Exl3SupportedBpws.size(); ++i) {
        CHECK(hy41_exl3_bpw_to_bits2(kHy41Exl3SupportedBpws[i]) == expected_b2[i],
              "supported bpw %.1f -> bits2=%d", kHy41Exl3SupportedBpws[i], expected_b2[i]);
    }
    for (double bad : {0.0, -2.0, 1.5, 2.25, 4.5, 5.5, 7.0, 8.0}) {
        CHECK(throws_with([bad] { (void)hy41_exl3_bpw_to_bits2(bad); }, "unsupported expert bitrate"),
              "reject unsupported bpw %.2f", bad);
    }
}

void test_expert_layout() {
    // 1. Unfused LatentMoE: gate [1536,1536], up [1536,1536], down [1536,1536]
    for (double bpw : kHy41Exl3SupportedBpws) {
        const int b2 = hy41_exl3_bpw_to_bits2(bpw);
        const auto lay = Hy41Exl3ExpertLayout::from_bpw(bpw, false, 1536, 1536);
        const size_t expected_tr = static_cast<size_t>(1536 / 16) * (1536 / 16) * (8 * b2) * 2;
        const size_t expected_vec = 1536ULL * 2ULL;
        const size_t expected_total = 3ULL * (expected_tr + 2ULL * expected_vec);

        CHECK(!lay.fused_gate_up, "unfused flag");
        CHECK(lay.gate.trellis_bytes == expected_tr, "trellis_bytes match at %.1f bpw", bpw);
        CHECK(lay.gate.suh_bytes == expected_vec && lay.gate.svh_bytes == expected_vec, "suh/svh 3072 B");
        CHECK(lay.raw_bytes == expected_total, "raw_bytes exact at %.1f bpw", bpw);
        CHECK(lay.aligned_bytes == expected_total, "1536x1536 naturally 256B aligned");
        CHECK(lay.slot_bytes_4k % 4096 == 0 && lay.slot_bytes_4k >= lay.aligned_bytes, "4K slot alignment");

        const auto offs = lay.part_offsets();
        const auto sizes = lay.part_sizes();
        CHECK(offs.size() == 9 && sizes.size() == 9, "9 parts in unfused layout");
        for (size_t i = 0; i < offs.size(); ++i) {
            CHECK((offs[i] % 256) == 0, "unfused part %zu offset 256-byte aligned", i);
            if (i + 1 < offs.size()) {
                CHECK(offs[i] + sizes[i] <= offs[i + 1], "unfused parts non-overlapping");
            }
        }
    }

    // Spot-check exact byte totals for 2.5 and 3.0 bpw
    const auto l25 = Hy41Exl3ExpertLayout::from_bpw(2.5, false, 1536, 1536);
    CHECK(l25.aligned_bytes == 2230272ULL, "2.5 bpw unfused expert = 2,230,272 B (got %zu)", l25.aligned_bytes);
    const auto l30 = Hy41Exl3ExpertLayout::from_bpw(3.0, false, 1536, 1536);
    CHECK(l30.aligned_bytes == 2672640ULL, "3.0 bpw unfused expert = 2,672,640 B (got %zu)", l30.aligned_bytes);

    // 2. Fused gate_up [3072,1536] + down [1536,1536]
    const auto lf30 = Hy41Exl3ExpertLayout::from_bpw(3.0, true, 1536, 1536);
    CHECK(lf30.fused_gate_up, "fused flag");
    CHECK(lf30.gate_up.trellis_bytes == 2ULL * l30.gate.trellis_bytes, "fused gate_up trellis = 2x single");
    CHECK(lf30.gate_up.suh_bytes == 3072ULL && lf30.gate_up.svh_bytes == 6144ULL, "fused svh = 6144 B");
    CHECK(lf30.aligned_bytes == l30.aligned_bytes - 3072ULL, "fused saves one 3072 B suh");
    const auto foffs = lf30.part_offsets();
    CHECK(foffs.size() == 6, "6 parts in fused layout");
    for (size_t i = 0; i < foffs.size(); ++i) {
        CHECK((foffs[i] % 256) == 0, "fused part %zu offset 256-byte aligned", i);
    }

    // 3. Reject non-128-aligned expert dimensions
    CHECK(throws_with([] { (void)Hy41Exl3ExpertLayout::from_bpw(3.0, false, 1500, 1536); }, "multiples of 128"),
          "reject non-128 latent_dim");
}

void test_fit_plan() {
    const Hy41Config cfg = make_official_hy41_42layer_cfg();
    const auto plans = Hy41Exl3FitPlan::sweep_all_bitrates(cfg);
    CHECK(plans.size() == 7, "7 supported expert bitrates");

    std::printf("\nHy4.1-flash EXL3 VRAM Fit Sweep (41 MoE layers x 512E = 20,992 experts, 32K BF16 KV):\n");
    for (const auto& p : plans) {
        std::printf("  %s\n", p.format_summary().c_str());
        CHECK(p.single_b70.total_experts == 20992, "20,992 total experts");
        CHECK(p.dual_b70_tp2.total_experts == 20992, "20,992 total experts in tp2");
        CHECK(p.dual_b70_tp2.experts_owned_per_gpu == 10496, "10,496 experts/GPU in tp2");
        CHECK(p.single_b70.vram_budget_per_gpu_bytes == kHy41Exl3B70UsableVramBytes, "1x B70 = 30.3 GiB");
        CHECK(p.dual_b70_tp2.total_vram_budget_bytes == kHy41Exl3TwoB70UsableVramBytes, "2x B70 = 60.6 GiB");

        // 1x B70 always needs host streaming (even 2.0 bpw experts alone are 34.95 GiB > 30.3 GiB)
        CHECK(!p.single_b70.fits_100pct_vram, "1x B70 requires RAM/NVMe streaming at %.1f bpw", p.bpw);
        CHECK(p.single_b70.vram_resident_experts_total > 4000, "1x B70 caches >= 4k hot experts");

        if (p.bpw <= 3.0 + 1e-6) {
            CHECK(p.dual_b70_tp2.fits_100pct_vram && p.dual_b70_tp2.zero_pcie_streaming,
                  "%.1f bpw fits 100%% of 20,992 experts in 2x B70 VRAM with 0 PCIe streaming", p.bpw);
            CHECK(p.dual_b70_tp2.vram_resident_experts_total == 20992, "all 20,992 resident");
            CHECK(p.dual_b70_tp2.host_ram_needed_bytes == 0, "0 host offload bytes");
        } else {
            CHECK(!p.dual_b70_tp2.fits_100pct_vram && !p.dual_b70_tp2.zero_pcie_streaming,
                  "%.1f bpw exceeds 60.6 GiB and needs host streaming", p.bpw);
            CHECK(p.dual_b70_tp2.host_ram_needed_bytes > 0, "host offload bytes > 0");
        }
    }

    // Also verify 2.5 bpw fits 100% in 2x B70 even with INT8/FP8 dense spine
    Hy41Exl3FitOptions i8_opt;
    i8_opt.dense_mode = Hy41DenseSpineMode::Int8Fp8;
    const auto p25_i8 = Hy41Exl3FitPlan::build(cfg, 2.5, i8_opt);
    CHECK(p25_i8.dual_b70_tp2.fits_100pct_vram && p25_i8.dual_b70_tp2.zero_pcie_streaming,
          "2.5 bpw fits 100%% in 2x B70 even with INT8/FP8 dense spine");
}

void test_detect_checkpoint() {
    const Hy41Config cfg = make_official_hy41_42layer_cfg();

    // 1. Clean non-EXL3 store -> is_exl3 = false
    {
        MockSafetensorsStore st;
        st.add_zero_tensor("model.layers.1.mlp.experts.gate_up_proj_packed", "I32", {512, 3072, 192}, 16);
        const auto d = hy41_detect_exl3_checkpoint(st, cfg);
        CHECK(!d.is_exl3, "non-EXL3 checkpoint returns is_exl3=false");
    }

    // 2. Valid split EXL3 (mul1) at 2.5 bpw
    {
        MockSafetensorsStore st;
        st.set_meta("exl3_codebook", "mul1");
        st.add_exl3_proj("model.layers.1.mlp.experts.0.gate_proj", 1536, 1536, 5, true);
        st.add_exl3_proj("model.layers.1.mlp.experts.0.up_proj", 1536, 1536, 5, true);
        st.add_exl3_proj("model.layers.1.mlp.experts.0.down_proj", 1536, 1536, 5, true);
        const auto d = hy41_detect_exl3_checkpoint(st, cfg);
        CHECK(d.is_exl3, "valid split 2.5 bpw detected");
        CHECK(d.codebook == "mul1", "codebook is mul1");
        CHECK(d.scheme == Hy41Exl3ExpertScheme::SplitGateUpDown, "split scheme");
        CHECK(d.first_moe_layer == 1, "first moe layer is 1");
        CHECK(d.gate_bits2 == 5 && d.up_bits2 == 5 && d.down_bits2 == 5, "bits2=5");
        CHECK(std::fabs(d.expert_bpw - 2.5) < 1e-9, "bpw=2.5");
        CHECK(d.expert_layout.aligned_bytes == 2230272ULL, "detected layout size matches");
    }

    // 3. Valid fused EXL3 (mul1) at 3.0 bpw (metadata-only mul1 provenance)
    {
        MockSafetensorsStore st;
        st.set_meta("exl3_codebook", "mul1");
        st.add_exl3_proj("model.layers.1.mlp.experts.0.gate_up_proj", 1536, 3072, 6, false);
        st.add_exl3_proj("model.layers.1.mlp.experts.0.down_proj", 1536, 1536, 6, false);
        const auto d = hy41_detect_exl3_checkpoint(st, cfg);
        CHECK(d.is_exl3 && d.scheme == Hy41Exl3ExpertScheme::FusedGateUpDown, "fused 3.0 bpw detected");
        CHECK(d.gate_bits2 == 6 && d.down_bits2 == 6, "bits2=6");
    }

    // 4. Fail-closed rejections:
    // 4a. mcg codebook in metadata
    CHECK(throws_with([&] {
              MockSafetensorsStore st;
              st.set_meta("exl3_codebook", "mcg");
              st.add_exl3_proj("model.layers.1.mlp.experts.0.gate_proj", 1536, 1536, 6, false);
              st.add_exl3_proj("model.layers.1.mlp.experts.0.up_proj", 1536, 1536, 6, false);
              st.add_exl3_proj("model.layers.1.mlp.experts.0.down_proj", 1536, 1536, 6, false);
              (void)hy41_detect_exl3_checkpoint(st, cfg);
          }, "mul1"),
          "reject mcg in metadata");

    // 4b. .mcg marker tensor even when metadata claims mul1
    CHECK(throws_with([&] {
              MockSafetensorsStore st;
              st.set_meta("exl3_codebook", "mul1");
              st.add_exl3_proj("model.layers.1.mlp.experts.0.gate_proj", 1536, 1536, 6, true);
              st.add_exl3_proj("model.layers.1.mlp.experts.0.up_proj", 1536, 1536, 6, true);
              st.add_exl3_proj("model.layers.1.mlp.experts.0.down_proj", 1536, 1536, 6, true);
              st.add_zero_tensor("model.layers.1.mlp.experts.0.gate_proj.mcg", "I32", {}, 4);
              (void)hy41_detect_exl3_checkpoint(st, cfg);
          }, "mul1"),
          "reject .mcg marker tensor");

    // 4c. Trellis without any codebook provenance (never infer from shape/filename)
    CHECK(throws_with([&] {
              MockSafetensorsStore st;
              st.add_exl3_proj("model.layers.1.mlp.experts.0.gate_proj", 1536, 1536, 6, false);
              st.add_exl3_proj("model.layers.1.mlp.experts.0.up_proj", 1536, 1536, 6, false);
              st.add_exl3_proj("model.layers.1.mlp.experts.0.down_proj", 1536, 1536, 6, false);
              (void)hy41_detect_exl3_checkpoint(st, cfg);
          }, "codebook"),
          "reject trellis without mul1 provenance");

    // 4d. Wrong .mul1 scalar constant
    CHECK(throws_with([&] {
              MockSafetensorsStore st;
              st.add_exl3_proj("model.layers.1.mlp.experts.0.gate_proj", 1536, 1536, 6, false);
              st.add_mul1("model.layers.1.mlp.experts.0.gate_proj", 0x12345678u);
              st.add_exl3_proj("model.layers.1.mlp.experts.0.up_proj", 1536, 1536, 6, true);
              st.add_exl3_proj("model.layers.1.mlp.experts.0.down_proj", 1536, 1536, 6, true);
              (void)hy41_detect_exl3_checkpoint(st, cfg);
          }, "0x83DCD12D"),
          "reject bad .mul1 scalar value");

    // 4e. Unsupported bitrate (1.5 bpw -> bits2=3; 7.0 bpw -> bits2=14)
    CHECK(throws_with([&] {
              MockSafetensorsStore st;
              st.set_meta("exl3_codebook", "mul1");
              st.add_exl3_proj("model.layers.1.mlp.experts.0.gate_proj", 1536, 1536, 3, true);
              st.add_exl3_proj("model.layers.1.mlp.experts.0.up_proj", 1536, 1536, 3, true);
              st.add_exl3_proj("model.layers.1.mlp.experts.0.down_proj", 1536, 1536, 3, true);
              (void)hy41_detect_exl3_checkpoint(st, cfg);
          }, "bits2=3"),
          "reject 1.5 bpw (bits2=3)");

    CHECK(throws_with([&] {
              MockSafetensorsStore st;
              st.set_meta("exl3_codebook", "mul1");
              st.add_exl3_proj("model.layers.1.mlp.experts.0.gate_proj", 1536, 1536, 14, true);
              st.add_exl3_proj("model.layers.1.mlp.experts.0.up_proj", 1536, 1536, 14, true);
              st.add_exl3_proj("model.layers.1.mlp.experts.0.down_proj", 1536, 1536, 14, true);
              (void)hy41_detect_exl3_checkpoint(st, cfg);
          }, "bits2=14"),
          "reject 7.0 bpw (bits2=14)");

    // 4f. Mixed bitrates across experts in layer 1
    CHECK(throws_with([&] {
              MockSafetensorsStore st;
              st.set_meta("exl3_codebook", "mul1");
              st.add_exl3_proj("model.layers.1.mlp.experts.0.gate_proj", 1536, 1536, 6, true);
              st.add_exl3_proj("model.layers.1.mlp.experts.0.up_proj", 1536, 1536, 6, true);
              st.add_exl3_proj("model.layers.1.mlp.experts.0.down_proj", 1536, 1536, 6, true);
              st.add_exl3_proj("model.layers.1.mlp.experts.5.gate_proj", 1536, 1536, 5, true);
              st.add_exl3_proj("model.layers.1.mlp.experts.5.up_proj", 1536, 1536, 5, true);
              st.add_exl3_proj("model.layers.1.mlp.experts.5.down_proj", 1536, 1536, 5, true);
              (void)hy41_detect_exl3_checkpoint(st, cfg);
          }, "mixed EXL3 expert bitrates"),
          "reject mixed expert bitrates");

    // 4g. Wrong suh shape
    CHECK(throws_with([&] {
              MockSafetensorsStore st;
              st.set_meta("exl3_codebook", "mul1");
              st.add_zero_tensor("model.layers.1.mlp.experts.0.gate_proj.trellis", "I16", {96, 96, 48},
                                 96ULL * 96ULL * 48ULL * 2ULL);
              st.add_zero_tensor("model.layers.1.mlp.experts.0.gate_proj.suh", "F16", {1024}, 2048);
              st.add_zero_tensor("model.layers.1.mlp.experts.0.gate_proj.svh", "F16", {1536}, 3072);
              st.add_exl3_proj("model.layers.1.mlp.experts.0.up_proj", 1536, 1536, 6, true);
              st.add_exl3_proj("model.layers.1.mlp.experts.0.down_proj", 1536, 1536, 6, true);
              (void)hy41_detect_exl3_checkpoint(st, cfg);
          }, "suh"),
          "reject wrong suh shape");
}

void test_pack_expert_slot_roundtrip() {
    // Use 128x128 synthetic expert dimensions to verify super-tile packing & 256-byte offset layout quickly
    const auto layout = Hy41Exl3ExpertLayout::from_bpw(2.5, false, 128, 128);
    const size_t tr_u16 = static_cast<size_t>(128 / 16) * (128 / 16) * (8 * 5);
    std::vector<uint16_t> g_tr(tr_u16, 0x1234u), u_tr(tr_u16, 0x2345u), d_tr(tr_u16, 0x3456u);
    std::vector<uint16_t> g_su(128, 0x3C00u), g_sv(128, 0x3C00u);
    std::vector<uint16_t> u_su(128, 0x4000u), u_sv(128, 0x4000u);
    std::vector<uint16_t> d_su(128, 0x4200u), d_sv(128, 0x4200u);

    std::vector<uint8_t> slot(layout.aligned_bytes, 0xFFu);
    hy41_exl3_pack_expert_slot(layout,
                               g_tr.data(), g_su.data(), g_sv.data(),
                               u_tr.data(), u_su.data(), u_sv.data(),
                               d_tr.data(), d_su.data(), d_sv.data(),
                               slot.data(), slot.size(), 1);

    uint16_t got_su = 0, got_sv = 0;
    std::memcpy(&got_su, slot.data() + layout.up.suh_off, 2);
    std::memcpy(&got_sv, slot.data() + layout.down.svh_off, 2);
    CHECK(got_su == 0x4000u && got_sv == 0x4200u, "packed expert scales landed at exact aligned offsets");
}

}  // namespace

int main() {
    test_codebook_and_bitrate_gates();
    test_expert_layout();
    test_fit_plan();
    test_detect_checkpoint();
    test_pack_expert_slot_roundtrip();
    std::printf("\ntest_hy41_exl3_cpu: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
