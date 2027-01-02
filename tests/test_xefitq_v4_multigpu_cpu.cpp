// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Pure-CPU test suite for Sprint K4-C: KroQ multi-GPU PP/TP/EP planning,
// KRQ1/KRZ1 pp_census byte accounting, 4 KiB O_DIRECT EP=4 slabs,
// hardware_doctor KroQ format detection, and 1F PP micro-batch concurrency schedules.

#include "format_isa_policy.hpp"
#include "hardware_doctor.hpp"
#include "xefitq_v4_dispatch.hpp"
#include "xefitq_v4_loader.hpp"
#include "xefitq_v4_multigpu_plan.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond, ...) do { \
    ++g_checks; \
    if (!(cond)) { \
        ++g_failed; \
        std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
        std::printf(__VA_ARGS__); \
        std::printf("\n"); \
    } \
} while (0)

template <class Fn>
static bool throws_any(Fn&& fn) {
    try { fn(); return false; } catch (...) { return true; }
}

static bool approx(double a, double b, double tol = 1e-9) {
    return std::fabs(a - b) <= tol;
}

static void test_kroq_byte_estimator_and_census() {
    // 1. Exact linear projection byte accounting (payload + FP16 svh + BF16 suh; s_row/g_scale fold on host).
    const auto lin = kroq_linear_vram_bytes(2048u, 2048u, 64u, false);
    const uint64_t tiles = (2048ULL * 2048ULL) / 256ULL;
    CHECK(lin.payload_bytes == tiles * 128ULL, "KRQ1 4bpw 2048x2048 payload exact");
    CHECK(lin.svh_bytes == 4096ULL, "FP16 svh bytes = 2*N");
    CHECK(lin.suh_bf16_bytes == 4096ULL, "BF16 suh bytes = 2*K");
    CHECK(lin.total_bytes() == tiles * 128ULL + 8192ULL, "total linear bytes exact");

    // H_128_out pads N=2000 up to 2048 (vs 2000 for Identity).
    const auto lin_h128 = kroq_linear_vram_bytes(2000u, 2048u, 64u, true);
    CHECK(lin_h128.payload_bytes == lin.payload_bytes, "H_128_out pads N=2000 -> 2048");
    CHECK(throws_any([&] { (void)kroq_linear_vram_bytes(0u, 256u, 64u); }), "rejects n_out=0");
    CHECK(throws_any([&] { (void)kroq_linear_vram_bytes(256u, 256u, 10u); }), "rejects bpw_n16<12");

    // 2. Zipf tied lm_head bytes include payload + row_scale + bit1 suh + nibble tier + prefix + inv_perm.
    const uint64_t zipf = kroq_zipf_lmhead_vram_bytes(128256u, 4096u, 8u, 48u, true, false, false, 64u);
    CHECK(zipf > (128256ULL * 4096ULL * 48ULL) / 128ULL, "Zipf includes tables + inv_perm");
    const uint64_t zipf_off = kroq_zipf_lmhead_vram_bytes(128256u, 4096u, 8u, 48u, true, true, false, 64u);
    CHECK(zipf_off == zipf + pp_census_align64(128256ULL * 2ULL), "row_offset adds 2*V aligned bytes");

    // 3. pp_census_from_tensor_infos KroQ detection & byte rules (model.language_model.layers.).
    std::vector<PPCensusTensor> info;
    for (int l = 0; l < 4; ++l) {
        const std::string p = "model.language_model.layers." + std::to_string(l);
        info.push_back({p + ".self_attn.q_proj.kroq_v1.header", 48ULL, {12}});
        info.push_back({p + ".self_attn.q_proj.kroq_v1.stream", 1048576ULL, {524288}});
        info.push_back({p + ".self_attn.q_proj.kroq_v1.suh_bit1", 256ULL, {256}});   // -> 4096 B BF16
        info.push_back({p + ".self_attn.q_proj.kroq_v1.svh", 4096ULL, {2048}});
        info.push_back({p + ".self_attn.q_proj.kroq_v1.s_row", 8192ULL, {2048}});   // folded -> 0 B
        info.push_back({p + ".self_attn.q_proj.kroq_v1.g_scale", 4ULL, {1}});       // folded -> 0 B
        info.push_back({p + ".mlp.experts.0.gate_proj.kroq_v1.header", 48ULL, {12}});
        info.push_back({p + ".mlp.experts.0.gate_proj.kroq_v1.stream", 524288ULL, {262144}});
    }
    // Tied Zipf embed_tokens (KRZ1) routed to back_extra with host-built inv_perm.
    info.push_back({"model.language_model.embed_tokens.kroq_v1_zipf.header", 48ULL, {12}});
    info.push_back({"model.language_model.embed_tokens.kroq_v1_zipf.payload_all", 16777216ULL, {8388608}});
    info.push_back({"model.language_model.embed_tokens.kroq_v1_zipf.row_scale", 2048ULL, {1024}});
    info.push_back({"model.language_model.embed_tokens.kroq_v1_zipf.suh_bit1", 256ULL, {256}});
    info.push_back({"model.language_model.embed_tokens.kroq_v1_zipf.tier_bpw_n16", 16ULL, {8}});
    info.push_back({"model.language_model.embed_tokens.kroq_v1_zipf.tier_offsets", 36ULL, {9}});

    const PPCensus c = pp_census_from_tensor_infos(info, false, false, false);
    CHECK(c.layer_bytes.size() == 4u, "KroQ census finds 4 layers");
    const uint64_t exp_dense = 1048576ULL + 4096ULL + 4096ULL;
    const uint64_t exp_moe = 524288ULL;
    CHECK(c.layer_bytes[0] == exp_dense + exp_moe, "KroQ census drops header/s_row/g_scale & expands suh_bit1 16x");
    CHECK(c.expert_bytes[0] == exp_moe, "KroQ census isolates expert bytes");
    const uint64_t exp_back = 16777216ULL + 2048ULL + 256ULL + 4096ULL; // + inv_perm (2048 * 2)
    CHECK(c.back_extra == exp_back, "KroQ Zipf tied embed_tokens + inv_perm accounted on back_extra");

    // 4. Alternate layer prefix (NemoChonk `layers.`, legacy XEV4/XEZ4 suffixes).
    std::vector<PPCensusTensor> nc;
    for (int l = 0; l < 2; ++l) {
        const std::string p = "layers." + std::to_string(l);
        nc.push_back({p + ".attention.wq.xefitq_v4.header", 48ULL, {12}});
        nc.push_back({p + ".attention.wq.xefitq_v4.stream", 65536ULL, {32768}});
        nc.push_back({p + ".experts.0.w1.xefitq_v4.stream", 131072ULL, {65536}});
    }
    const PPCensus nc_c = pp_census_from_tensor_infos(nc, false, false, false);
    CHECK(nc_c.layer_bytes.size() == 2u, "KroQ census supports NemoChonk layers. prefix");
    CHECK(nc_c.expert_bytes[0] == 131072ULL, "KroQ census supports .experts. path");
}

static void test_pp_auto_heterogeneous_and_homogeneous() {
    auto gib = [](double g) { return static_cast<uint64_t>(g * 1073741824.0); };
    const PPDevice b70_0{0, gib(32.0), 608}, b70_1{1, gib(32.0), 608};
    const PPDevice b70_2{2, gib(32.0), 608}, b70_3{3, gib(32.0), 608};
    const PPDevice b60{1, gib(24.0), 456};
    const PPDevice b580{1, gib(12.0), 456};

    // LFM3-1.7B: fits single B580 (pp=1).
    const auto lfm = kroq_geom_lfm3_1p7b(64u);
    const auto r_lfm = plan_kroq_pp_auto(lfm, {b580}, PPCacheMode::Auto, 4096u, 1u);
    CHECK(r_lfm.plan.pp() == 1 && r_lfm.plan.resident, "LFM3-1.7B fits resident on 1x B580");

    // Qwen4-35B (KroQ 4.0/3.5 bpw): resident on 1x B70, heterogeneous pp=2 on B70+B580 at 4.0 bpw / 32K.
    const auto q4_35 = kroq_geom_qwen4_35b(64u, 56u);
    const auto r_q4_2b70 = plan_kroq_pp_auto(q4_35, {b70_0, b70_1}, PPCacheMode::Auto, 8192u, 1u);
    CHECK(r_q4_2b70.plan.resident && r_q4_2b70.max_fill_ratio <= 1.0, "Qwen4-35B fits on 2x B70");
    CHECK(r_q4_2b70.stage_linear_bytes[0] > 0 && r_q4_2b70.stage_moe_bytes[0] > 0, "Qwen4-35B breakdown populated");

    // At 64K x 4 concurrent (~34.7 GiB > 1x B70 usable), B70+B580 genuinely splits pp=2 with fewer layers on B580.
    const auto r_q4_het = plan_kroq_pp_auto(q4_35, {b70_0, b580}, PPCacheMode::Auto, 65536u, 4u);
    CHECK(r_q4_het.plan.pp() == 2, "64Kx4 Qwen4-35B spans B70+B580 (pp=2)");
    CHECK(r_q4_het.plan.bounds[1] < static_cast<int>(q4_35.num_layers) / 2,
          "B580 stage gets fewer layers than B70 (cut=%d)", r_q4_het.plan.bounds[1]);

    // Muse-30B (dense, 64 layers): fits resident on 2x B70 and B70+B60.
    const auto muse = kroq_geom_muse_30b(64u);
    const auto r_muse_2 = plan_kroq_pp_auto(muse, {b70_0, b70_1}, PPCacheMode::Auto, 8192u, 1u);
    CHECK(r_muse_2.plan.pp() == 1 || (r_muse_2.plan.pp() == 2 && r_muse_2.plan.resident), "Muse-30B resident on 2x B70");
    const auto r_muse_b60 = plan_kroq_pp_auto(muse, {b70_0, b60}, PPCacheMode::Auto, 8192u, 1u);
    CHECK(r_muse_b60.plan.resident && r_muse_b60.max_fill_ratio <= 1.0, "Muse-30B resident on B70+B60");
    if (r_muse_b60.plan.pp() == 2) {
        CHECK(r_muse_b60.plan.stage_bytes[1] > r_muse_b60.plan.stage_bytes[0], "Muse B70 holds more than B60");
    }

    // NemoChonk-95B (2-proj MoE, 48 layers): resident on 4x B70, capacity-weighted or cached on B70+B60/B70+B580.
    const auto nc = kroq_geom_nemochonk_95b(64u, 48u);
    const auto r_nc_4 = plan_kroq_pp_auto(nc, {b70_0, b70_1, b70_2, b70_3}, PPCacheMode::Auto, 8192u, 1u);
    CHECK(r_nc_4.plan.resident && r_nc_4.plan.pp() <= 4 && r_nc_4.max_fill_ratio <= 1.0,
          "NemoChonk-95B resident on 4x B70 (pp=%d)", r_nc_4.plan.pp());
    const auto r_nc_4_forced = plan_kroq_pp_auto(nc, {b70_0, b70_1, b70_2, b70_3}, PPCacheMode::On, 8192u, 1u);
    CHECK(r_nc_4_forced.plan.pp() == 4 && r_nc_4_forced.plan.moe_cache, "NemoChonk-95B cache mode spans 4x B70");
    const auto r_nc_het = plan_kroq_pp_auto(nc, {b70_0, b60}, PPCacheMode::Auto, 8192u, 1u);
    CHECK(r_nc_het.plan.pp() == 2, "NemoChonk-95B uses pp=2 on B70+B60");
    if (!r_nc_het.plan.moe_cache) {
        CHECK(r_nc_het.plan.stage_bytes[1] > r_nc_het.plan.stage_bytes[0], "NemoChonk B70 holds more than B60");
    }
    const auto r_nc_b580 = plan_kroq_pp_auto(nc, {b70_0, b580}, PPCacheMode::Auto, 8192u, 1u);
    CHECK(r_nc_b580.plan.pp() == 2 && r_nc_b580.plan.moe_cache, "NemoChonk-95B streams MoE on B70+B580");
}

static void test_tp_ep_alignment_and_guards() {
    // Verify all 12 model families are represented.
    constexpr KroqFamily kAll[12] = {
        KroqFamily::Qwen4Moe, KroqFamily::Qwen3Hybrid, KroqFamily::MuseGlimmer, KroqFamily::NemoChonk,
        KroqFamily::DeepSeekV41, KroqFamily::Glm5Next, KroqFamily::Gemma4, KroqFamily::Llama,
        KroqFamily::Lfm3, KroqFamily::Inkling2, KroqFamily::NemotronH, KroqFamily::Hy41,
    };
    for (int i = 0; i < 12; ++i) {
        const auto fi = kroq_family_info(kAll[i]);
        CHECK(fi.name && fi.name[0] != '\0' && fi.layer_prefix && fi.layer_prefix[0] != '\0',
              "family %d metadata populated", i);
    }

    // Qwen4-35B (moe_inter=512): TP=2, EP=2, EP=4 all valid & 4 KiB aligned;
    // TP=4 fails closed on 3-proj MoE because 512 / 256 = 2 blocks < 4 TP ranks.
    const auto q4 = kroq_geom_qwen4_35b(64u, 56u);
    for (int tp : {1, 2}) {
        const auto r = validate_kroq_multigpu_shard(q4, tp, 1, 1, true, 4);
        CHECK((r.valid && r.odirect_zero_pad) || (tp == 1 && r.valid),
              "Qwen4-35B TP=%d valid (errs=%zu)", tp, r.errors.size());
        if (tp > 1) {
            CHECK(r.local_q_heads == 16u / static_cast<uint32_t>(tp), "Qwen4 TP=%d local_q_heads", tp);
            CHECK(r.local_kv_heads == 4u / static_cast<uint32_t>(tp), "Qwen4 TP=%d local_kv_heads", tp);
            CHECK(r.collective.valid(), "Qwen4 TP=%d collective layout valid", tp);
        }
    }
    const auto q4_tp4 = validate_kroq_multigpu_shard(q4, 4, 1, 1, true, 4);
    CHECK(!q4_tp4.valid, "Qwen4-35B TP=4 fails closed (moe_inter=512 -> 2 blocks < 4 ranks)");
    auto q4_wide = q4;
    q4_wide.moe_inter = 1024u;
    const auto q4_wide_tp4 = validate_kroq_multigpu_shard(q4_wide, 4, 1, 1, true, 4);
    CHECK(q4_wide_tp4.valid && q4_wide_tp4.odirect_zero_pad, "Wide MoE (moe_inter=1024) TP=4 valid & 4 KiB aligned");
    for (int ep : {2, 4}) {
        const auto r = validate_kroq_multigpu_shard(q4, 1, ep, 1, true, 1);
        CHECK(r.valid && r.odirect_zero_pad && r.local_experts == 256u / static_cast<uint32_t>(ep),
              "Qwen4-35B EP=%d valid & 4 KiB zero-pad", ep);
    }
    // Direct plan_xefitq_moe_ep check for EP=4 vs fail-closed EP=3.
    const XeFitqMoeExpertShape q4_sh = xefitq_qwen4_35b_expert_shape(56u, true);
    const auto ep4_r3 = plan_xefitq_moe_ep(q4_sh, 256u, 3, 4, 0u, 0u, true);
    CHECK(ep4_r3.local_experts == 64u && ep4_r3.global_expert_id(0) == 3 && ep4_r3.owns(7), "EP=4 rank 3 mapping");
    CHECK(throws_any([&] { (void)plan_xefitq_moe_ep(q4_sh, 256u, 0, 3, 0u, 0u, true); }), "EP=3 still rejected");

    // Muse-30B (dense, H_128_out): TP=2/4 pass; EP=2 fails closed.
    const auto muse = kroq_geom_muse_30b(64u);
    CHECK(validate_kroq_multigpu_shard(muse, 2, 1).valid, "Muse-30B TP=2 valid");
    CHECK(validate_kroq_multigpu_shard(muse, 4, 1).valid, "Muse-30B TP=4 valid");
    CHECK(!validate_kroq_multigpu_shard(muse, 1, 2).valid, "Muse-30B rejects EP=2 (dense)");

    // NemoChonk-95B (2-proj MoE): EP=2/4 pass; TP=2/4 fail closed on 2-proj MoE.
    const auto nc = kroq_geom_nemochonk_95b(64u, 48u);
    CHECK(validate_kroq_multigpu_shard(nc, 1, 2, 1, true).valid, "NemoChonk-95B EP=2 valid & 4 KiB aligned");
    CHECK(validate_kroq_multigpu_shard(nc, 1, 4, 1, true).valid, "NemoChonk-95B EP=4 valid & 4 KiB aligned");
    CHECK(!validate_kroq_multigpu_shard(nc, 2, 1).valid, "NemoChonk-95B rejects TP=2 on 2-proj MoE");
    CHECK(!validate_kroq_multigpu_shard(nc, 4, 1).valid, "NemoChonk-95B rejects TP=4 on 2-proj MoE");

    // LFM3-1.7B: TP=2/4 valid; EP=2 rejected.
    const auto lfm = kroq_geom_lfm3_1p7b(64u);
    CHECK(validate_kroq_multigpu_shard(lfm, 2, 1).valid, "LFM3-1.7B TP=2 valid");
    CHECK(validate_kroq_multigpu_shard(lfm, 4, 1).valid, "LFM3-1.7B TP=4 valid");
    CHECK(!validate_kroq_multigpu_shard(lfm, 1, 2).valid, "LFM3-1.7B rejects EP=2");

    // Invalid combinations and unaligned dims fail closed.
    CHECK(!validate_kroq_multigpu_shard(q4, 3, 1).valid, "rejects TP=3");
    CHECK(!validate_kroq_multigpu_shard(q4, 1, 3).valid, "rejects EP=3");
    CHECK(!validate_kroq_multigpu_shard(q4, 2, 2).valid, "rejects TP=2 + EP=2");
    CHECK(!validate_kroq_multigpu_shard(q4, 2, 1, 2).valid, "rejects PP=2 + TP=2");
    CHECK(!validate_kroq_multigpu_shard(q4, 1, 2, 2).valid, "rejects PP=2 + EP=2");
    auto bad_h = lfm;
    bad_h.hidden_size = 384u;
    CHECK(!validate_kroq_multigpu_shard(bad_h, 2, 1).valid, "rejects hidden_size=384 (not %%256)");
}

static void test_pp_microbatch_schedules() {
    for (int s : {2, 4}) {
        for (int c : {1, 2, 4, 8, 16, 32}) {
            // 1. max_microbatch=1: exact 1F util == C / (C + S - 1).
            const auto sch1 = plan_pp_microbatches(s, c, 1, 1.5, 0.05);
            CHECK(verify_pp_microbatch_schedule(sch1), "verify S=%d C=%d mb=1", s, c);
            const double exp_util = static_cast<double>(c) / static_cast<double>(c + s - 1);
            CHECK(approx(sch1.util_with_microbatch, exp_util), "exact util S=%d C=%d: %.4f vs %.4f",
                  s, c, sch1.util_with_microbatch, exp_util);
            CHECK(approx(sch1.util_with_microbatch + sch1.bubble_fraction, 1.0), "util + bubble == 1");
            if (c >= 2) {
                CHECK(sch1.util_with_microbatch > sch1.util_no_microbatch, "bubble reduction S=%d C=%d", s, c);
                CHECK(sch1.speedup_vs_no_microbatch > 1.0, "speedup > 1x S=%d C=%d", s, c);
            }
            CHECK(sch1.estimated_makespan_ms > 0.0 && sch1.estimated_throughput_slots_per_s > 0.0,
                  "latency/throughput finite S=%d C=%d", s, c);

            // 2. max_microbatch=4: respects cap, keeps K >= min(C, S), 0 dropped/dup slots.
            const auto sch4 = plan_pp_microbatches(s, c, 4, 2.0, 0.05);
            CHECK(verify_pp_microbatch_schedule(sch4), "verify S=%d C=%d mb=4", s, c);
            CHECK(sch4.num_microbatches >= std::min(c, s), "K >= min(C, S) for S=%d C=%d mb=4", s, c);
            if (c >= s) {
                CHECK(sch4.util_with_microbatch > sch4.util_no_microbatch, "mb=4 beats serial S=%d C=%d", s, c);
            }
        }
    }
    const auto empty = plan_pp_microbatches(4, 0, 4);
    CHECK(verify_pp_microbatch_schedule(empty) && empty.num_microbatches == 0, "empty schedule valid");
    const auto single = plan_pp_microbatches(1, 8, 4);
    CHECK(verify_pp_microbatch_schedule(single) && approx(single.util_with_microbatch, 1.0), "S=1 util==1");
    CHECK(throws_any([&] { (void)plan_pp_microbatches(0, 4, 1); }), "rejects n_stages=0");
    CHECK(throws_any([&] { (void)plan_pp_microbatches(2, -1, 1); }), "rejects active_slots=-1");
    CHECK(throws_any([&] { (void)plan_pp_microbatches(2, 4, 0); }), "rejects max_microbatch=0");
}

static void test_doctor_kroq_detection() {
    CHECK(std::string(hwpolicy::model_format_name(hwpolicy::ModelFormat::Kroq)) == "kroq",
          "ModelFormat::Kroq name");
    hwpolicy::ModelProfile mp{};
    mp.model_type = "qwen4_moe";
    mp.moe = true;
    mp.format = hwpolicy::ModelFormat::Kroq;
    const auto sup = hwpolicy::cpu_cold_format_support(mp);
    CHECK(sup.support == hwpolicy::Support::No, "KroQ CPU-cold fails closed until benchmarked");

    // Synthetic checkpoint dir with KroQ quantization_config.json.
    const auto tmp = std::filesystem::temp_directory_path() / "xe_test_kroq_doctor_cpu";
    std::filesystem::remove_all(tmp);
    std::filesystem::create_directories(tmp);
    {
        std::ofstream cfg(tmp / "config.json");
        cfg << R"({"model_type":"qwen4_moe","num_experts":256,"quantization_config":{"quant_method":"kroq_v1"}})";
    }
    bool known = false;
    hwpolicy::GpuTopology g{};
    g.count = 2; g.vram_bytes = 32ULL << 30;
    const auto prof = doctor::load_model_profile(tmp.string(), g, known);
    CHECK(known && prof.format == hwpolicy::ModelFormat::Kroq, "doctor detects kroq_v1 metadata");
    std::filesystem::remove_all(tmp);

    // Synthetic checkpoint dir with NO quantization_config, only a .safetensors header with .kroq_v1.header.
    const auto tmp2 = std::filesystem::temp_directory_path() / "xe_test_kroq_doctor_hdr_cpu";
    std::filesystem::remove_all(tmp2);
    std::filesystem::create_directories(tmp2);
    {
        std::ofstream cfg(tmp2 / "config.json");
        cfg << R"({"model_type":"qwen4_moe","num_experts":256})";
    }
    {
        const std::string hdr = R"({"model.layers.0.self_attn.q_proj.kroq_v1.header":{"dtype":"U32","shape":[12],"data_offsets":[0,48]}})";
        const uint64_t hn = hdr.size();
        unsigned char le[8]{};
        for (int i = 0; i < 8; ++i) le[i] = static_cast<unsigned char>((hn >> (i * 8)) & 0xFFu);
        std::ofstream sf(tmp2 / "model-00001-of-00001.safetensors", std::ios::binary);
        sf.write(reinterpret_cast<const char*>(le), 8);
        sf.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    }
    known = false;
    const auto prof2 = doctor::load_model_profile(tmp2.string(), g, known);
    CHECK(known && prof2.format == hwpolicy::ModelFormat::Kroq, "doctor detects .kroq_v1.header in safetensors");
    std::filesystem::remove_all(tmp2);

    // NemoChonk params.json + .kroq_v1.header -> Kroq (not Mxfp4!).
    const auto tmp3 = std::filesystem::temp_directory_path() / "xe_test_kroq_doctor_nemochonk_cpu";
    std::filesystem::remove_all(tmp3);
    std::filesystem::create_directories(tmp3);
    {
        std::ofstream pf(tmp3 / "params.json");
        pf << R"({"hybrid_layer_pattern":"M*","moe":{"num_experts":128}})";
    }
    {
        const std::string hdr = R"({"layers.0.attention.wq.kroq_v1.header":{"dtype":"U32","shape":[12],"data_offsets":[0,48]}})";
        const uint64_t hn = hdr.size();
        unsigned char le[8]{};
        for (int i = 0; i < 8; ++i) le[i] = static_cast<unsigned char>((hn >> (i * 8)) & 0xFFu);
        std::ofstream sf(tmp3 / "model-00001-of-00001.safetensors", std::ios::binary);
        sf.write(reinterpret_cast<const char*>(le), 8);
        sf.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    }
    known = false;
    const auto prof3 = doctor::load_model_profile(tmp3.string(), g, known);
    CHECK(known && prof3.model_type == "nemochonk" && prof3.format == hwpolicy::ModelFormat::Kroq,
          "doctor detects NemoChonk KroQ via params.json + .kroq_v1.header");
    std::filesystem::remove_all(tmp3);

    // NemoChonk params.json WITHOUT KroQ header -> stays Mxfp4 fallback.
    const auto tmp4 = std::filesystem::temp_directory_path() / "xe_test_mxfp4_doctor_nemochonk_cpu";
    std::filesystem::remove_all(tmp4);
    std::filesystem::create_directories(tmp4);
    {
        std::ofstream pf(tmp4 / "params.json");
        pf << R"({"hybrid_layer_pattern":"M*","moe":{"num_experts":128}})";
    }
    known = false;
    const auto prof4 = doctor::load_model_profile(tmp4.string(), g, known);
    CHECK(known && prof4.model_type == "nemochonk" && prof4.format == hwpolicy::ModelFormat::Mxfp4,
          "doctor keeps Mxfp4 fallback for non-KroQ NemoChonk params.json");
    std::filesystem::remove_all(tmp4);
}

static void test_pp_microbatch_wave_dispatch() {
    for (int s : {2, 4}) {
        for (int c = 1; c <= 16; ++c) {
            for (int max_mb : {1, 2, 4}) {
                std::vector<int> outputs(static_cast<size_t>(c), -1);
                std::vector<int> seen(static_cast<size_t>(c), 0);
                // Double-buffered hop state keyed by [boundary * 2 + parity][slot_id] -> value.
                std::vector<std::vector<int>> hop_buf(static_cast<size_t>((s - 1) * 2),
                                                      std::vector<int>(static_cast<size_t>(c), -1));
                std::vector<int> stage_done(static_cast<size_t>(s) * static_cast<size_t>(c), 0);
                PPMicroBatchSchedule used{};
                const bool ok = q4_pp_run_microbatch_slots(
                    s, c, max_mb,
                    [](int) { return true; },
                    [&](const Q4PPPipeTask& t, const PPMicroBatchSlot& mb) {
                        for (int sid : mb.slot_ids) {
                            const int val = (t.stage == 0)
                                ? (sid * 17 + 5)
                                : (hop_buf[static_cast<size_t>((t.stage - 1) * 2 + t.hop_read_slot)][static_cast<size_t>(sid)] * 3 + t.stage);
                            if (t.stage + 1 < s) {
                                hop_buf[static_cast<size_t>(t.stage * 2 + t.hop_write_slot)][static_cast<size_t>(sid)] = val;
                            }
                            if (t.is_last_stage) {
                                outputs[static_cast<size_t>(sid)] = val;
                                seen[static_cast<size_t>(sid)] += 1;
                            }
                            stage_done[static_cast<size_t>(t.stage) * static_cast<size_t>(c) + static_cast<size_t>(sid)] += 1;
                        }
                    },
                    &used);
                CHECK(ok, "microbatch dispatch ok S=%d C=%d mb=%d", s, c, max_mb);
                CHECK(verify_pp_microbatch_schedule(used), "used schedule valid S=%d C=%d mb=%d", s, c, max_mb);
                for (int sid = 0; sid < c; ++sid) {
                    int ref = sid * 17 + 5;
                    for (int st = 1; st < s; ++st) ref = ref * 3 + st;
                    CHECK(seen[static_cast<size_t>(sid)] == 1, "slot %d seen once S=%d C=%d mb=%d", sid, s, c, max_mb);
                    CHECK(outputs[static_cast<size_t>(sid)] == ref, "slot %d order/value exact S=%d C=%d mb=%d", sid, s, c, max_mb);
                    for (int st = 0; st < s; ++st) {
                        CHECK(stage_done[static_cast<size_t>(st) * static_cast<size_t>(c) + static_cast<size_t>(sid)] == 1,
                              "stage %d ran slot %d once", st, sid);
                    }
                }
            }
        }
    }
    // Abort path returns false cleanly without running past abort wave.
    int aborted_wave = -1;
    CHECK(!q4_pp_run_microbatch_slots(
              4, 8, 1,
              [&](int w) { aborted_wave = w; return w < 2; },
              [](const Q4PPPipeTask&, const PPMicroBatchSlot&) {}),
          "microbatch wave abort returns false");
    CHECK(aborted_wave == 2, "microbatch wave aborted at wave 2");
}

static void write_synth_safetensors(const std::filesystem::path& path, const std::string& header_json,
                                    uint64_t data_bytes = 0) {
    const uint64_t hn = header_json.size();
    unsigned char le[8]{};
    for (int i = 0; i < 8; ++i) le[i] = static_cast<unsigned char>((hn >> (i * 8)) & 0xFFu);
    {
        std::ofstream sf(path, std::ios::binary);
        sf.write(reinterpret_cast<const char*>(le), 8);
        sf.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
    }
    if (data_bytes > 0) {
        std::filesystem::resize_file(path, 8 + hn + data_bytes);
    }
}

static std::string read_text_file(const std::string& path) {
    std::ifstream f(path);
    std::string out((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return out;
}

static void test_ep4_config_and_2rank_collective_guards() {
    const std::string ds = read_text_file("src/deepseek_v41_model.cpp");
    CHECK(!ds.empty(), "read src/deepseek_v41_model.cpp");
    CHECK(ds.find("if (ep_size_ != 1 && ep_size_ != 2 && ep_size_ != 4)") != std::string::npos,
          "DSV41 lifts EP config guard to {1, 2, 4}");
    CHECK(ds.find("deepseek_v41 runtime P2P EP alloc currently supports ep_size=2 only") != std::string::npos,
          "DSV41 setup_ep_alloc guards ep_size!=2");
    CHECK(ds.find("deepseek_v41 runtime P2P EP link currently supports ep_size=2 only") != std::string::npos,
          "DSV41 link_ep_peers guards ep_size!=2");
    CHECK(ds.find("deepseek_v41 runtime P2P EP AllReduce currently supports ep_size=2 only") != std::string::npos,
          "DSV41 ep_allreduce_routed guards ep_size!=2");
    CHECK(ds.find("pp_census_is_kroq_meta_only(name)") != std::string::npos,
          "DSV41 PP census drops KroQ host-only metadata");

    const std::string gm = read_text_file("src/glm5_next_engine.cpp");
    CHECK(!gm.empty(), "read src/glm5_next_engine.cpp");
    CHECK(gm.find("if (ep_size_ != 1 && ep_size_ != 2 && ep_size_ != 4)") != std::string::npos,
          "GLM5 lifts EP config guard to {1, 2, 4}");
    CHECK(gm.find("glm5_next runtime P2P EP alloc currently supports ep_size=2 only") != std::string::npos,
          "GLM5 setup_ep_alloc guards ep_size!=2");
    CHECK(gm.find("glm5_next runtime P2P EP link currently supports ep_size=2 only") != std::string::npos,
          "GLM5 link_ep_peers guards ep_size!=2");
    CHECK(gm.find("glm5_next runtime P2P EP AllReduce currently supports ep_size=2 only") != std::string::npos,
          "GLM5 ep_allreduce_routed guards ep_size!=2");
}

static void test_kroq_pp_auto_census_all_families() {
    auto gib = [](double g) { return static_cast<uint64_t>(g * 1073741824.0); };
    // 1. dir_has_kroq_safetensors_header matches all canonical & legacy KroQ/Zipf suffixes.
    for (const char* suffix : {".kroq_v1.header", ".kroq.header", ".kroq_v1_zipf.header",
                               ".kroq_zipf.header", ".kroq.zipf.header", ".krz1.header",
                               ".xefitq_v4p1.header", ".xefitq_v4.header", ".xefitq.header",
                               ".xefitq_v4p1_zipf.header", ".xefitq_zipf.header", ".xez4.header"}) {
        const auto td = std::filesystem::temp_directory_path() / "xe_test_kroq_suffix_cpu";
        std::filesystem::remove_all(td);
        std::filesystem::create_directories(td);
        write_synth_safetensors(td / "model.safetensors",
            std::string("{\"model.layers.0.q_proj") + suffix + "\":{\"dtype\":\"U32\",\"shape\":[12],\"data_offsets\":[0,48]}}");
        CHECK(hwpolicy::dir_has_kroq_safetensors_header(td.string()), "detects suffix %s", suffix);
        std::filesystem::remove_all(td);
    }

    // 2. Real temp safetensors dirs for Qwen4-35B, Muse-30B, NemoChonk-95B, Llama, Gemma.
    struct FamilyCase {
        const char* name;
        const char* layer_pfx;
        const char* head_key; // explicit head or tied embed_tokens/tok_embeddings
        bool has_experts;
        uint64_t stream_bytes;
    };
    const FamilyCase cases[] = {
        {"qwen4_35b",    "model.language_model.layers.", "model.language_model.embed_tokens", true,  1048576ULL},
        {"muse_30b",     "model.layers.",                "lm_head",                           false, 2097152ULL},
        {"nemochonk_95b","layers.",                      "tok_embeddings",                    true,  1048576ULL},
        {"llama",        "model.layers.",                "model.embed_tokens",                false, 524288ULL},
        {"gemma",        "model.language_model.layers.", "model.language_model.embed_tokens", false, 524288ULL},
    };
    for (const auto& fc : cases) {
        const auto td = std::filesystem::temp_directory_path() / (std::string("xe_test_kroq_census_") + fc.name);
        std::filesystem::remove_all(td);
        std::filesystem::create_directories(td);
        std::string hdr = "{";
        uint64_t off = 0;
        auto add = [&](const std::string& k, const char* dt, const std::string& sh, uint64_t nb) {
            if (hdr.size() > 1) hdr += ",";
            hdr += "\"" + k + "\":{\"dtype\":\"" + dt + "\",\"shape\":" + sh + ",\"data_offsets\":[" +
                   std::to_string(off) + "," + std::to_string(off + nb) + "]}";
            off += nb;
        };
        const uint64_t expert_bytes = 524288ULL;
        for (int l = 0; l < 4; ++l) {
            const std::string lp = std::string(fc.layer_pfx) + std::to_string(l);
            add(lp + ".self_attn.q_proj.kroq_v1.header",   "U32", "[12]", 48ULL);
            add(lp + ".self_attn.q_proj.kroq_v1.stream",   "U16", "[" + std::to_string(fc.stream_bytes / 2) + "]", fc.stream_bytes);
            add(lp + ".self_attn.q_proj.kroq_v1.suh_bit1", "U8",  "[256]", 256ULL);   // expands 16x -> 4096 B
            add(lp + ".self_attn.q_proj.kroq_v1.svh",      "F16", "[2048]", 4096ULL);
            add(lp + ".self_attn.q_proj.kroq_v1.s_row",    "F32", "[2048]", 8192ULL); // folded -> 0 B
            add(lp + ".self_attn.q_proj.kroq_v1.g_scale",  "F32", "[1]", 4ULL);       // folded -> 0 B
            if (fc.has_experts) {
                add(lp + ".experts.0.w1.kroq_v1.header", "U32", "[12]", 48ULL);
                add(lp + ".experts.0.w1.kroq_v1.stream", "U16", "[" + std::to_string(expert_bytes / 2) + "]", expert_bytes);
            }
        }
        const std::string hk = std::string(fc.head_key) + ".kroq_v1_zipf";
        add(hk + ".header",      "U32", "[12]", 48ULL);
        add(hk + ".payload_all", "U16", "[524288]", 1048576ULL);
        add(hk + ".row_scale",   "F16", "[1024]", 2048ULL);
        add(hk + ".suh_bit1",    "U8",  "[256]", 256ULL);
        hdr += "}";
        write_synth_safetensors(td / "model.safetensors", hdr, off);

        bool is_kroq = false;
        const PPCensus c = kroq_pp_census_dir(td.string(), &is_kroq);
        CHECK(is_kroq, "%s detected as KroQ by kroq_pp_census_dir", fc.name);
        CHECK(c.layer_bytes.size() == 4u, "%s finds 4 layers", fc.name);
        const uint64_t exp_layer = fc.stream_bytes + 4096ULL + 4096ULL + (fc.has_experts ? expert_bytes : 0ULL);
        CHECK(c.layer_bytes[0] == exp_layer, "%s layer 0 exact KroQ bytes (%llu vs %llu)",
              fc.name, (unsigned long long)c.layer_bytes[0], (unsigned long long)exp_layer);
        CHECK(c.expert_bytes[0] == (fc.has_experts ? expert_bytes : 0ULL), "%s expert bytes exact", fc.name);
        const uint64_t exp_back = 1048576ULL + 2048ULL + 256ULL + 4096ULL; // + host inv_perm
        CHECK(c.back_extra == exp_back, "%s Zipf back_extra exact (%llu vs %llu)",
              fc.name, (unsigned long long)c.back_extra, (unsigned long long)exp_back);
        const PPPlan plan = pp_auto_plan(c, {{0, gib(32.0), 608}, {1, gib(32.0), 608}},
                                         fc.has_experts ? PPCacheMode::Auto : PPCacheMode::Off);
        CHECK(plan.resident && plan.pp() == 1, "%s feeds pp_auto_plan cleanly", fc.name);
        std::filesystem::remove_all(td);
    }

    // 3. NemoChonk explicit output.* head also routes to back_extra and suppresses tied tok_embeddings.
    {
        const auto td = std::filesystem::temp_directory_path() / "xe_test_kroq_census_nc_explicit_out";
        std::filesystem::remove_all(td);
        std::filesystem::create_directories(td);
        const std::string hdr =
            R"({"layers.0.attention.wq.kroq_v1.header":{"dtype":"U32","shape":[12],"data_offsets":[0,48]},)"
            R"("layers.0.attention.wq.kroq_v1.stream":{"dtype":"U16","shape":[32768],"data_offsets":[48,65584]},)"
            R"("output.kroq_v1_zipf.header":{"dtype":"U32","shape":[12],"data_offsets":[65584,65632]},)"
            R"("output.kroq_v1_zipf.payload_all":{"dtype":"U16","shape":[65536],"data_offsets":[65632,196704]},)"
            R"("tok_embeddings.kroq_v1_zipf.header":{"dtype":"U32","shape":[12],"data_offsets":[196704,196752]},)"
            R"("tok_embeddings.kroq_v1_zipf.payload_all":{"dtype":"U16","shape":[65536],"data_offsets":[196752,327824]}})";
        write_synth_safetensors(td / "model.safetensors", hdr, 327824ULL);
        bool is_kroq = false;
        const PPCensus c = kroq_pp_census_dir(td.string(), &is_kroq);
        CHECK(is_kroq && c.layer_bytes.size() == 1u && c.back_extra == 131072ULL,
              "NemoChonk explicit output.* suppresses double-counting tok_embeddings");
        std::filesystem::remove_all(td);
    }

    // 4. Non-KroQ directory returns is_kroq=false cleanly.
    {
        const auto td = std::filesystem::temp_directory_path() / "xe_test_non_kroq_census";
        std::filesystem::remove_all(td);
        std::filesystem::create_directories(td);
        write_synth_safetensors(td / "model.safetensors",
            R"({"model.layers.0.self_attn.q_proj.weight":{"dtype":"BF16","shape":[64,64],"data_offsets":[0,8192]}})",
            8192ULL);
        bool is_kroq = true;
        const PPCensus c = kroq_pp_census_dir(td.string(), &is_kroq);
        CHECK(!is_kroq && c.layer_bytes.empty(), "BF16 dir returns is_kroq=false");
        std::filesystem::remove_all(td);
    }

    // 5. Wiring checks in main.cpp, muse_glimmer_model.cpp, nemochonk_model.cpp.
    const std::string maincpp = read_text_file("src/main.cpp");
    CHECK(maincpp.find("xe2::kroq_pp_census_dir(model_dir, &is_kroq)") != std::string::npos,
          "main.cpp invokes kroq_pp_census_dir for --pp auto");
    CHECK(maincpp.find("dir_is_kroq && (muse_glimmer_type || nemochonk_type)") != std::string::npos,
          "main.cpp plans KroQ --pp auto for Muse and NemoChonk");
    CHECK(maincpp.find("format=kroq, exact census=") != std::string::npos,
          "main.cpp logs exact KroQ census on single-GPU families");
    CHECK(read_text_file("src/muse_glimmer_model.cpp").find("kroq_pp_census_dir(model_dir, &is_kroq_census)") != std::string::npos,
          "MuseGlimmerPipeline auto PP uses exact KroQ census");
    CHECK(read_text_file("src/nemochonk_model.cpp").find("kroq_pp_census_dir(model_dir, &is_kroq_census)") != std::string::npos,
          "NemoChonkPipeline auto PP uses exact KroQ census");
}

static void test_muse_glimmer_kroq_p1_contracts() {
    const std::string muse_src = read_text_file("src/muse_glimmer_model.cpp");

    // P1-1: No duplicate MuseXeFitqSlot::d_suh_bf16 / suh_bf16_bytes; uses xefitq_v4_suh_ptr everywhere.
    CHECK(muse_src.find("suh_bf16_bytes") == std::string::npos,
          "MuseXeFitqSlot dropped duplicate suh_bf16_bytes allocation");
    CHECK(muse_src.find("s.d_suh_bf16") == std::string::npos &&
          muse_src.find("sq.d_suh_bf16") == std::string::npos &&
          muse_src.find("sg.d_suh_bf16") == std::string::npos &&
          muse_src.find("tmp.d_suh_bf16") == std::string::npos,
          "MuseXeFitqSlot/State dropped duplicate d_suh_bf16 references");
    CHECK(muse_src.find("xefitq_v4_suh_ptr(s.w, use_suh)") != std::string::npos,
          "MuseXeFitqState::launch_linear uses xefitq_v4_suh_ptr (exact FP16 use_suh=2)");
    CHECK(muse_src.find("xefitq_v4_suh_ptr(sq.w, use_suh)") != std::string::npos &&
          muse_src.find("xefitq_v4_suh_ptr(sg.w, use_suh)") != std::string::npos,
          "MuseXeFitqState fused QKV/gate-up helpers use xefitq_v4_suh_ptr");
    CHECK(muse_src.find("xefitq_v4_suh_ptr(w, use_suh)") != std::string::npos,
          "launch_xefitq_tp2_overlap_and_allreduce uses xefitq_v4_suh_ptr");

    // P1-2: Explicit RowN/ColK slice bounds + fail-closed header n_out/k_in/k_pad/n_pad validation.
    CHECK(muse_src.find("exp_begin, exp_count") != std::string::npos &&
          muse_src.find("static_cast<int>(slot.w.hdr.n_out) != loc_n") != std::string::npos &&
          muse_src.find("static_cast<int>(slot.w.hdr.k_in) != loc_k") != std::string::npos &&
          muse_src.find("static_cast<int>(slot.w.hdr.k_pad) != loc_k") != std::string::npos &&
          muse_src.find("static_cast<int>(slot.w.hdr.n_pad) < loc_n") != std::string::npos,
          "MuseGlimmer load_lin passes explicit slice bounds and validates n_out/k_in/k_pad/n_pad");

    // Exercise plan_xefitq_v4_shard_slice on Muse-30B TP=2 explicit slices (RowN + ColK + fail-closed).
    XeFitqV4Header hdr{};
    hdr.state_bits = 16u;
    hdr.n16 = 64u;
    hdr.words_per_tile = 64u;
    hdr.flags = kXeFitqV4FlagUseH128Out | kXeFitqV4FlagSuhIsFp16;
    hdr.n_out = 6144u;
    hdr.n_pad = 6144u;
    hdr.k_in = 8192u;
    hdr.k_pad = 8192u;
    XeFitqV4SlicePlan plan{};
    std::string err;

    // RowN q_proj / mlp_gate explicit TP=2 rank 1.
    CHECK(plan_xefitq_v4_shard_slice(hdr, {XeFitqV4ShardAxis::RowN, 1, 2, 0u, 3072u, 3072u}, plan, &err) &&
          plan.sharded && plan.row_begin == 3072u && plan.row_count == 3072u && plan.col_count == 8192u,
          "Muse-30B RowN explicit slice rank 1 valid (%s)", err.c_str());
    // ColK mlp_down explicit TP=2 rank 1 (6144 x 16384 -> 6144 x 8192).
    hdr.k_in = 16384u;
    hdr.k_pad = 16384u;
    CHECK(plan_xefitq_v4_shard_slice(hdr, {XeFitqV4ShardAxis::ColK, 1, 2, 0u, 8192u, 8192u}, plan, &err) &&
          plan.sharded && plan.col_begin == 8192u && plan.col_count == 8192u && plan.row_count == 6144u,
          "Muse-30B ColK explicit slice rank 1 valid (%s)", err.c_str());
    // Asymmetric 128-aligned lm_head RowN explicit slice (e.g. vocab 128256, rank 0 gets 64128, rank 1 gets 64128).
    hdr.n_out = 128256u;
    hdr.n_pad = 128256u;
    hdr.k_in = 6144u;
    hdr.k_pad = 6144u;
    CHECK(plan_xefitq_v4_shard_slice(hdr, {XeFitqV4ShardAxis::RowN, 0, 2, 0u, 0u, 64256u}, plan, &err) &&
          plan.row_begin == 0u && plan.row_count == 64256u,
          "Asymmetric 128-aligned RowN explicit slice valid (%s)", err.c_str());
    // Out-of-bounds and misaligned explicit slices must fail closed.
    CHECK(!plan_xefitq_v4_shard_slice(hdr, {XeFitqV4ShardAxis::RowN, 1, 2, 0u, 128000u, 512u}, plan, &err),
          "Out-of-bounds RowN explicit slice fails closed");
    CHECK(!plan_xefitq_v4_shard_slice(hdr, {XeFitqV4ShardAxis::ColK, 1, 2, 0u, 128u, 256u}, plan, &err),
          "Misaligned ColK explicit slice fails closed");

    // P1-3: Hoisted strip_s8/strip_f16 outside S-slice loop in launch_xefitq_tp2_overlap_and_allreduce.
    const size_t fn_pos = muse_src.find("int launch_xefitq_tp2_overlap_and_allreduce(");
    CHECK(fn_pos != std::string::npos, "Found launch_xefitq_tp2_overlap_and_allreduce");
    if (fn_pos != std::string::npos) {
        const size_t fn_end = muse_src.find("return 1;", fn_pos);
        const std::string body = muse_src.substr(fn_pos, (fn_end == std::string::npos ? muse_src.size() : fn_end) - fn_pos);
        const size_t strip_pos = body.find("xefitq_v4_launch_strip_s8(*rt, xk, w, sc.d_strip");
        const size_t slice_pos = body.find("for (int si = 0; si < S; ++si)", strip_pos == std::string::npos ? 0 : strip_pos);
        const size_t bcs_pos = body.find("if (is_last_strip) emit_bcs_slice(si);", slice_pos == std::string::npos ? 0 : slice_pos);
        CHECK(strip_pos != std::string::npos && slice_pos != std::string::npos && strip_pos < slice_pos &&
              bcs_pos != std::string::npos && slice_pos < bcs_pos,
              "strip_s8 hoisted before S-slice loop and BCS fires on final strip");
    }
    // Verify Muse-30B B70 strip unpack count (3 strips total, vs 12 with S=4 inside loop => 4x reduction).
    constexpr size_t kStripCapBytes = size_t(20) << 20;
    const int o_strips = xefitq_v4_strip_unpack_count(6144, 3072, 32, kStripCapBytes);
    const int d_strips = xefitq_v4_strip_unpack_count(6144, 8192, 32, kStripCapBytes);
    CHECK(o_strips == 3 && d_strips == 3,
          "Muse-30B TP=2 B70 strip counts exact (o=%d, down=%d; 4x fewer than 4x3=12)", o_strips, d_strips);
    int visited_strips = 0;
    int visited_slices = 0;
    xefitq_v4_for_each_strip_rows(4096, 1024, 6144, 2048,
        [&](int, int) { ++visited_strips; },
        [&](int, int, int, int) { ++visited_slices; });
    CHECK(visited_strips == 3 && visited_slices == 12,
          "strip-outer loop visits each N-strip once across all S=4 slices");
}

static void test_nemochonk_pp_auto_resolution() {
    // Non-KroQ NemoChonk (MXFP4/EXL3/BF16): `--devices all --pp auto` or `--pp auto` sets
    // pp_auto=true, pp_set=true, pp_size=1 and skips the KroQ census block -> must resolve to 0 (auto PP).
    CHECK(resolve_nemochonk_pp(/*tp=*/1, /*ep=*/1, /*pp=*/1, /*pp_auto=*/true, /*implicit=*/false) == 0,
          "non-KroQ NemoChonk --devices all --pp auto resolves to po.pp=0");
    // Bare NemoChonk without --devices/--pp: implicit_moe_pp=true -> po.pp=0.
    CHECK(resolve_nemochonk_pp(1, 1, 1, false, true) == 0,
          "bare NemoChonk implicit_moe_pp resolves to po.pp=0");
    // KroQ NemoChonk after kroq_pp_census_dir planning: pp_auto cleared to false, pp_size=plan.pp().
    CHECK(resolve_nemochonk_pp(1, 1, 1, false, false) == 1,
          "KroQ census plan pp=1 stays po.pp=1");
    CHECK(resolve_nemochonk_pp(1, 1, 2, false, false) == 2,
          "KroQ census plan pp=2 stays po.pp=2");
    CHECK(resolve_nemochonk_pp(1, 1, 4, false, false) == 4,
          "KroQ census plan pp=4 stays po.pp=4");
    // Explicit --pp N overrides auto.
    CHECK(resolve_nemochonk_pp(1, 1, 3, false, false) == 3,
          "explicit --pp 3 resolves to po.pp=3");
    // TP / EP always pin po.pp=1 even if flags were passed.
    CHECK(resolve_nemochonk_pp(2, 1, 2, true, true) == 1,
          "TP=2 pins po.pp=1");
    CHECK(resolve_nemochonk_pp(1, 2, 2, true, true) == 1,
          "EP=2 pins po.pp=1");

    // Wiring guard in src/main.cpp: ensure the v0.20.0 `!pp_set` regression cannot return.
    const std::string maincpp = read_text_file("src/main.cpp");
    CHECK(maincpp.find("po.pp = xe2::resolve_nemochonk_pp(tp_size, ep_size, pp_size, pp_auto, implicit_moe_pp);") != std::string::npos,
          "main.cpp wires NemoChonk po.pp through resolve_nemochonk_pp");
    CHECK(maincpp.find("(pp_auto || implicit_moe_pp) && !pp_set") == std::string::npos,
          "main.cpp no longer gates pp_auto on !pp_set");
}

int main() {
    test_kroq_byte_estimator_and_census();
    test_pp_auto_heterogeneous_and_homogeneous();
    test_tp_ep_alignment_and_guards();
    test_pp_microbatch_schedules();
    test_pp_microbatch_wave_dispatch();
    test_doctor_kroq_detection();
    test_ep4_config_and_2rank_collective_guards();
    test_kroq_pp_auto_census_all_families();
    test_muse_glimmer_kroq_p1_contracts();
    test_nemochonk_pp_auto_resolution();
    if (g_failed != 0) {
        std::printf("FAILED: %d / %d checks\n", g_failed, g_checks);
        return 1;
    }
    std::printf("PASS: %d checks (test_xefitq_v4_multigpu_cpu)\n", g_checks);
    return 0;
}
