// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// GLM-5.3-Flash text configuration and fail-closed checkpoint contract
// (model_type glm5_next / glm5_next_text).
//
// This header is deliberately free of Level-Zero types so the checkpoint contract is
// testable in the CPU-only suites. The execution engine consumes this validated
// geometry; malformed or unsupported variants must fail here, before any weight byte
// is interpreted.

#include "dsv41_ep.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

enum class Glm5QuantKind { None, Fp8Block128, Exl3Mul1, XeFitqV4 };

struct Glm5NextConfig {
    int vocab = 0;
    int hidden = 0;
    int dense_intermediate = 0;
    int moe_intermediate = 0;
    int layers = 0;
    int attention_heads = 0;
    int key_value_heads = 0;
    int q_lora_rank = 0;
    int kv_lora_rank = 0;
    int qk_head_dim = 0;
    int qk_nope_head_dim = 0;
    int qk_rope_head_dim = 0;
    int v_head_dim = 0;
    bool mla_use_nope = false;

    // Per-layer schedules. `layer_types` uses the released checkpoint spelling
    // (`deepseek_sparse_attention`); HF normalizes the same kind to
    // `indexed_attention` internally.
    std::vector<std::string> layer_types;
    std::vector<std::string> mlp_layer_types;
    std::vector<std::string> indexer_types;
    std::vector<int> kda_layers;
    std::vector<int> full_attention_layers;

    // Kimi-delta linear attention (KDA).
    int linear_num_heads = 0;
    int linear_head_dim = 0;
    int linear_conv_kernel = 0;
    float linear_lower_bound = 0.0f;

    // DeepSeek sparse attention lightning indexer.
    int index_heads = 0;
    int index_head_dim = 0;
    int index_topk = 0;
    int index_kpool = 0;
    bool index_kpool_compress = false;
    bool index_kpool_always_select_tail = false;
    bool index_share_for_mtp_iteration = false;
    bool indexer_rope_interleave = false;

    // MoE router.
    int first_k_dense_replace = 0;
    int shared_experts = 0;
    int routed_experts = 0;
    int experts_per_token = 0;
    int n_group = 0;
    int topk_group = 0;
    bool norm_topk_prob = false;
    float routed_scaling_factor = 0.0f;
    float swiglu_limit = 0.0f;
    std::string scoring_func;
    std::string topk_method;
    std::string hidden_act;

    // Manifold-constrained Hyper-Connections.
    bool mhc = false;
    int hc_mult = 0;
    int hc_sinkhorn_iters = 0;
    float hc_eps = 0.0f;

    float rms_norm_eps = 0.0f;
    int max_position_embeddings = 0;
    int num_nextn_predict_layers = 0;
    std::vector<int> eos_token_ids;

    Glm5QuantKind quant = Glm5QuantKind::None;
    std::string quant_method;
    std::string exl3_codebook;
    double exl3_avg_bits = 0.0;
    int exl3_head_bits = 0;
    std::string fp8_fmt;
    int fp8_block_m = 0;
    int fp8_block_n = 0;
    std::string xefitq_wire_ver;
    uint32_t xefitq_bpw_n16 = 0;

    static Glm5NextConfig from_file(const std::string& config_json);
    static Glm5NextConfig from_json_text(const std::string& json_text);

    bool is_linear_attention(int layer) const;
    bool is_sparse_attention(int layer) const;
    bool is_dense_mlp(int layer) const;
    bool is_sparse_mlp(int layer) const;
    bool is_full_indexer(int layer) const;
    bool has_mtp() const { return num_nextn_predict_layers > 0; }
    int linear_qkv_dim() const { return linear_num_heads * linear_head_dim; }
    void validate() const;
};

struct Glm5TensorInfo {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t nbytes = 0;
};

struct Glm5SchemaReport {
    size_t required_tensors = 0;
    size_t quantized_linears = 0;
    size_t bf16_linears = 0;
    uint64_t required_bytes = 0;
    bool has_mtp_weights = false;
    bool fused_kda_layout = false;
};

// Validates every required text-model tensor name, shape and storage dtype without
// touching tensor payload bytes. Extra tensors (notably model.visual.* in the
// multimodal checkpoint) are ignored by this text contract. Any missing or
// malformed required tensor throws.
Glm5SchemaReport glm5_validate_text_schema(const Glm5NextConfig& cfg, const std::vector<Glm5TensorInfo>& tensors);

// Validates an optional official NextN (layer `cfg.layers`) sidecar for a checkpoint whose config and tensors
// stripped the draft block (num_nextn_predict_layers == 0, as in the community EXL3 repacks; zai-org/GLM-5.3-Flash
// ships it as FP8 + BF16). `tensors` may be the whole official checkpoint or an extract of layer N: tensors
// outside layer N are ignored, every layer-N tensor the draft block needs must be present with the exact dtype
// and shape. Fails closed when the config already carries MTP weights (two sources would be ambiguous) or when
// the sidecar has no layer-N tensors.
Glm5SchemaReport glm5_validate_mtp_sidecar(const Glm5NextConfig& cfg, const std::vector<Glm5TensorInfo>& tensors);

struct Glm5MemoryEstimate {
    uint64_t embedding_bytes = 0;
    uint64_t dense_attention_bytes = 0;
    uint64_t sparse_attention_bytes = 0;
    uint64_t dense_mlp_bytes = 0;
    uint64_t shared_expert_bytes = 0;
    uint64_t routed_expert_bytes = 0;
    uint64_t router_bytes = 0;
    uint64_t hyper_connection_bytes = 0;
    uint64_t norm_bytes = 0;
    uint64_t indexer_bytes = 0;
    uint64_t lm_head_bytes = 0;
    uint64_t total_bytes = 0;
};

// First-order BF16 parameter footprint derived from the validated geometry. This is
// an architecture estimator for fit planning, not a substitute for the checkpoint
// census: quantized checkpoints override individual linear storage costs.
Glm5MemoryEstimate glm5_estimate_bf16_memory(const Glm5NextConfig& cfg);

// Pure expert parallelism (--ep 2, GLM-5.3-Flash): routed experts are interleaved by expert id
// (`expert_id % ep_size == ep_rank`), so each of the two ranks owns exactly half of the 288 experts per sparse MoE
// layer (144) while embeddings, KDA/MLA attention, the dense MLP prefix, shared experts, mHC and norms stay
// replicated. The expert host-tier budget splits evenly across ranks with zero duplication.
inline int glm5_ep_local_experts(int routed_experts, int rank, int ep_size) {
    return dsv41_ep_local_count(routed_experts, rank, ep_size);
}
inline int glm5_ep_stage_experts(int sparse_layers, int routed_experts, int rank, int ep_size) {
    if (sparse_layers < 0) throw std::runtime_error("Fail-closed: glm5_next sparse layer count must be non-negative");
    return sparse_layers * dsv41_ep_local_count(routed_experts, rank, ep_size);
}
inline uint64_t glm5_ep_host_budget_per_rank(uint64_t total_host_bytes, int ep_size) {
    if (ep_size < 1) throw std::runtime_error("Fail-closed: glm5_next ep_size must be >= 1");
    return total_host_bytes / (uint64_t)ep_size;
}
// EP2 host RAM balance: rank 0 holds lm_head (+ layer-N NextN MTP when enabled), leaving fewer VRAM
// expert slots than rank 1. Skewing host RAM toward rank 0 equalizes VRAM+RAM coverage across ranks
// while keeping the sum exact.
inline uint64_t glm5_ep2_host_budget_for_rank(uint64_t total_host_bytes, int rank, bool rank0_has_mtp) {
    if (rank != 0 && rank != 1) throw std::runtime_error("Fail-closed: glm5_next EP2 rank must be 0 or 1");
    const uint64_t r0 = (total_host_bytes * (rank0_has_mtp ? 535ull : 512ull)) / 1000ull;
    return rank == 0 ? r0 : (total_host_bytes - r0);
}
// --ep wins over XE_GLM5_EP (GLM-5.3's own alias), which wins over XE_DSV41_EP; only 1 and 2 are accepted.
inline int glm5_ep_parse_flag(const std::string& flag, const char* glm5_env, const char* dsv41_env) {
    if (!flag.empty()) return dsv41_ep_parse_value(flag, "--ep");
    if (glm5_env && *glm5_env) return dsv41_ep_parse_value(std::string(glm5_env), "XE_GLM5_EP");
    if (dsv41_env && *dsv41_env) return dsv41_ep_parse_value(std::string(dsv41_env), "XE_DSV41_EP");
    return 1;
}

// ---- Prefill scratch arena planner (pure host planner, no Level Zero types; CPU-testable) ----------------------
// Every scratch buffer of the GLM-5.3-Flash forward arena is sized and placed here. Lifetimes are bitmasks over the
// ordered phases of ONE layer (attention mHC -> attention projections -> KDA / sparse indexer -> attention epilogue ->
// FFN mHC -> FFN strips -> router -> shared expert -> routed MoE). A buffer's mask lists every phase in which it is
// read or written; two buffers whose masks intersect never share bytes. Chunk-resident buffers (residual stream, MoE
// input/output, per-token mHC tables, ids/positions) and the dedicated scratch output `x3` carry ~0u and therefore
// never alias. In Safe mode no aliasing is performed at all (sequential layout, decode arena and the per-expert
// fallback); in Compact mode the projection scratch of attention/FFN/shared overlays the routed-MoE accumulator and
// its pair tables, and the KDA chunk tiles overlay the EXL3 activation//strip scratch.

enum Glm5ArenaPhase : uint32_t {
    kGalHcAttn = 1u << 0,
    kGalAttnProj = 1u << 1,
    kGalKda = 1u << 2,
    kGalIndexer = 1u << 3,
    kGalAttnEpi = 1u << 4,
    kGalHcFfn = 1u << 5,
    kGalFfn = 1u << 6,
    kGalRouter = 1u << 7,
    kGalShared = 1u << 8,
    kGalRouted = 1u << 9,
};

enum class Glm5ArenaMode { Safe, Compact };

// Buffer ids in engine binding order (see glm5_next_engine.cpp).
#define GLM5_ARENA_BUFS(X)                                                                                     \
    X(Ids) X(Positions) X(Xhc) X(X2) X(X4) X(HcPre) X(HcPost) X(HcComb) X(Big1) X(Big2) X(Big3) X(RouteLogits)   \
    X(RouteIds) X(RouteW) X(MoeAcc) X(GenOut) X(TopkGroups) X(TopkPhys) X(IxScore) X(IxQt) X(GateF32) X(Exl3A)   \
    X(Exl3DpStrip) X(Exl3Xi8) X(Exl3Sx) X(Exl3Xhat) X(MoeAG) X(MoeAU) X(MoeGp) X(MoeUp) X(MoeAD) X(MoeYp)       \
    X(MoeTok) X(MoePw) X(MoeOrd) X(MoePslot) X(MoeGrp) X(PreQ8) X(PreSx) X(PreXh) X(PreGp) X(PreUp)             \
    X(PreA8d) X(PreSxd) X(PreXhd) X(PreAG) X(PreAU) X(PreAD) X(PreWq) X(PreTok) X(PrePw) X(PreOrd) X(PreTab)    \
    X(X1) X(X3) X(HcSplit) X(HcFnHi) X(HcFnLo) X(HcMixes) X(HcSq) X(KdaQhat) X(KdaKhat) X(KdaDecay) X(KdaBeta)  \
    X(KdaCEnd) X(KdaKpHi) X(KdaKpLo) X(KdaKcHi) X(KdaKcLo) X(KdaVvHi) X(KdaVvLo) X(KdaQeHi) X(KdaQeLo)          \
    X(KdaKdHi) X(KdaKdLo) X(KdaQkHi) X(KdaQkLo) X(KdaTMat) X(KdaSHi) X(KdaSLo)

enum Glm5ArenaBuf : int {
#define GLM5_ARENA_ENUM(n) kGab##n,
    GLM5_ARENA_BUFS(GLM5_ARENA_ENUM)
#undef GLM5_ARENA_ENUM
    kGabCount
};

struct Glm5ArenaGeo {
    int H = 0, dense_intermediate = 0, moe_intermediate = 0, routed_experts = 0, experts_per_token = 0;
    int index_heads = 0, index_head_dim = 0, index_topk = 0, index_kpool = 0;
    int linear_num_heads = 0, linear_qkv_dim = 0, linear_head_dim = 0;
    int q_lora_rank = 0, kv_lora_rank = 0, attention_heads = 0, qk_head_dim = 0, v_head_dim = 0;
    int max_seq_len = 0;
    int rows = 0;                 // arena rows (M, or kSmallRows for the decode arena)
    int hc = 4;
    int layer_strip_rows = 2048, kda_strip_rows = 512, ix_tile_rows = 64;
    int batch_pairs_cap = 248;    // batched decode pairs (kSmallRows * topk)
    int moe_max_pairs = 4096, moe_max_dec = 512, strip_item_cap = 1;
    bool exl3 = false, kda_chunk = false, hc_xmx = false, grouped = false, has_sparse_layers = false;
    Glm5ArenaMode mode = Glm5ArenaMode::Safe;
};

struct Glm5ArenaRegion {
    const char* name = "";
    size_t bytes = 0;
    uint32_t phases = 0;   // live mask (Compact); 0 for zero-byte/unused
    bool pooled = false;   // Compact: may share bytes with a mask-disjoint region
    size_t offset = 0;     // offset inside its pool (device or loan)
    bool in_loan = false;
};

struct Glm5ArenaPlan {
    Glm5ArenaRegion regions[kGabCount];
    size_t dev_bytes = 0;    // device pool size
    size_t loan_bytes = 0;   // loan pool size
    size_t total_bytes() const { return dev_bytes + loan_bytes; }
    size_t unique_bytes = 0; // sum of every region's size (no aliasing)
};

inline Glm5ArenaPlan glm5_plan_arena(const Glm5ArenaGeo& g, size_t dev_budget) {
    auto al = [](size_t v) { return (v + 255u) / 256u * 256u; };
    constexpr uint32_t kDedicated = ~0u;
    Glm5ArenaPlan plan;
    const int H = g.H;
    const int M = g.rows;
    const int hc = g.hc;
    const int qd = g.linear_qkv_dim;
    const int topk = g.experts_per_token;
    const int R = std::min(M, g.layer_strip_rows);
    const int kg = g.index_kpool > 0 ? g.index_topk / g.index_kpool : 0;
    const int ix_rows = std::min(g.ix_tile_rows, std::max(1, M));
    const bool prefill = M > 31;
    const bool compact = g.mode == Glm5ArenaMode::Compact;
    const int max_exl3_k = std::max({H, g.dense_intermediate, g.moe_intermediate, g.q_lora_rank, g.kv_lora_rank,
                                     qd, g.attention_heads * g.v_head_dim, g.attention_heads * g.qk_head_dim});
    const int big1_elems = std::max({3 * qd, g.attention_heads * g.qk_head_dim, g.attention_heads * 512,
                                     g.dense_intermediate, g.moe_intermediate, qd, g.linear_head_dim});
    const int big2_elems = std::max({3 * qd, g.attention_heads * g.v_head_dim, g.dense_intermediate,
                                     g.moe_intermediate, g.index_heads * g.index_head_dim, qd});
    const int big3_elems = std::max({3 * qd, g.attention_heads * 512, g.dense_intermediate, g.moe_intermediate,
                                     qd, g.attention_heads * g.v_head_dim});
    const int nch = ((g.linear_num_heads * g.kda_strip_rows + 63) / 64);
    const size_t pre_tab_cap = 12u * (size_t)M * (size_t)topk + 16u * (size_t)g.routed_experts + 1024u;
    auto set = [&](int id, const char* name, size_t bytes, uint32_t phases, bool pooled) {
        Glm5ArenaRegion& r = plan.regions[id];
        r.name = name;
        r.bytes = bytes < 64 ? (bytes ? 64 : 0) : bytes;
        r.phases = r.bytes ? (pooled && compact ? phases : kDedicated) : 0;
        r.pooled = pooled && compact && r.bytes != 0;
    };
    auto push = [&](int id, const char* name, size_t bytes) { set(id, name, bytes, 0, false); };
    // chunk-resident / dedicated
    push(kGabIds, "ids", (size_t)M * 4);
    push(kGabPositions, "positions", (size_t)M * 4);
    push(kGabXhc, "x_hc", (size_t)M * hc * H * 2);
    push(kGabX2, "x2", (size_t)M * H * 2);
    push(kGabX4, "x4", (size_t)M * H * 2);
    push(kGabHcPre, "hc_pre", (size_t)M * hc * 4);
    push(kGabHcPost, "hc_post", (size_t)M * hc * 4);
    push(kGabHcComb, "hc_comb", (size_t)M * hc * hc * 4);
    push(kGabX3, "x3", (size_t)R * H * 2);
    push(kGabGenOut, "gen_out", (M > 31 && !g.grouped && g.has_sparse_layers) ? (size_t)M * H * 2 : 0);
    // pooled projection scratch
    const uint32_t p_wide = kGalAttnProj | kGalKda | kGalIndexer | kGalAttnEpi | kGalFfn | kGalShared;
    set(kGabBig1, "big1", (size_t)R * (size_t)big1_elems * 2, p_wide, true);
    set(kGabBig2, "big2", (size_t)R * (size_t)big2_elems * 2, p_wide, true);
    set(kGabBig3, "big3", (size_t)R * (size_t)big3_elems * 2, p_wide, true);
    set(kGabX1, "x1", (size_t)R * H * 2,
        kGalHcAttn | kGalAttnProj | kGalKda | kGalIndexer | kGalAttnEpi | kGalHcFfn | kGalFfn, true);
    set(kGabRouteLogits, "route_logits", (size_t)M * g.routed_experts * 4, kGalRouter, true);
    set(kGabRouteIds, "route_ids", (size_t)M * topk * 4, kGalRouter | kGalShared | kGalRouted, true);
    set(kGabRouteW, "route_w", (size_t)M * topk * 4, kGalRouter | kGalShared | kGalRouted, true);
    set(kGabMoeAcc, "moe_acc", (size_t)M * H * 4, kGalRouted, true);
    set(kGabTopkGroups, "topk_groups", (size_t)R * (size_t)kg * 4, kGalIndexer, true);
    set(kGabTopkPhys, "topk_phys", (size_t)R * (size_t)(kg * g.index_kpool + g.index_kpool - 1) * 4, kGalIndexer, true);
    set(kGabIxScore, "ix_score", (size_t)ix_rows * ((size_t)g.max_seq_len / (size_t)std::max(1, g.index_kpool) + 2) * 4,
        kGalIndexer, true);
    set(kGabIxQt, "ix_qt", prefill ? (size_t)g.ix_tile_rows * (size_t)g.index_heads * (size_t)g.index_head_dim * 2 : 0,
        kGalIndexer, true);
    set(kGabGateF32, "gate_f32", (size_t)R * (size_t)g.index_head_dim * 4, kGalIndexer, true);
    // EXL3 dense/expert linear scratch is used by every projection launched through launch_linear: attention QKV/o,
    // KDA qkv/f/b/g/o, FFN and shared-expert strips.
    const uint32_t p_exl3 = kGalAttnProj | kGalKda | kGalIndexer | kGalAttnEpi | kGalFfn | kGalShared;
    set(kGabExl3A, "exl3_a", (size_t)R * (size_t)max_exl3_k * 2, p_exl3, true);
    set(kGabExl3DpStrip, "exl3_dp_strip", (g.exl3 && prefill) ? (12u << 20) + 4096 : 0, p_exl3, true);
    if (g.exl3 && (max_exl3_k % 128 == 0)) {
        const size_t n_blk = (size_t)(max_exl3_k / 128);
        set(kGabExl3Xi8, "exl3_xi8", (size_t)R * (size_t)max_exl3_k, p_exl3, true);
        set(kGabExl3Sx, "exl3_sx", (size_t)R * n_blk * 4, p_exl3, true);
        set(kGabExl3Xhat, "exl3_xhat", (size_t)R * n_blk * 4, p_exl3, true);
    }
    // batched decode scratch (only reachable at M <= 31; never allocated in the Compact prefill arena)
    const bool batched = !compact && g.exl3 && (H % 128 == 0) && (g.moe_intermediate % 128 == 0);
    const size_t P = (size_t)g.batch_pairs_cap;
    const size_t I = (size_t)g.moe_intermediate;
    push(kGabMoeAG, "moe_a_g", batched ? P * (size_t)H * 2 : 0);
    push(kGabMoeAU, "moe_a_u", batched ? P * (size_t)H * 2 : 0);
    push(kGabMoeGp, "moe_gp", batched ? P * I * 2 : 0);
    push(kGabMoeUp, "moe_up", batched ? P * I * 2 : 0);
    push(kGabMoeAD, "moe_a_d", batched ? P * I * 2 : 0);
    push(kGabMoeYp, "moe_yp", batched ? (P + 1u) * (size_t)H * 2 : 0);
    push(kGabMoeTok, "moe_tok", batched ? P * 4 : 0);
    push(kGabMoePw, "moe_pw", batched ? P * 4 : 0);
    push(kGabMoeOrd, "moe_ord", batched ? P * 4 : 0);
    push(kGabMoePslot, "moe_pslot", batched ? P * 4 : 0);
    push(kGabMoeGrp, "moe_grp", batched ? P * 3 * 4 : 0);
    if (g.grouped) {
        const size_t mq = (size_t)g.moe_max_pairs, md = (size_t)g.moe_max_dec;
        const size_t mnp = mq;
        const size_t a8_half = al(mq * (size_t)H);
        const size_t q8 = std::max(mnp * (size_t)H * 2, 2 * a8_half);
        const size_t sx_half = al(mq * (size_t)(H / 128) * 4);
        const size_t sx = 2 * sx_half;
        const size_t xh_half = al(mq * 4);
        const size_t xh = 2 * xh_half;
        const size_t gp = mnp * I * 2;
        const size_t up = mnp * I * 2;
        const size_t a8d = mq * I;
        const size_t sxd = mq * (I / 128) * 4;
        const size_t xhd = mq * 4;
        // pre_a_g is EXL3-only decode-row scratch; the FP8 grouped path reuses it as the
        // [pair, I] BF16 SwiGLU activation slab.
        const size_t ag = g.exl3 ? md * (size_t)H * 2 : mnp * I * 2;
        const size_t au = md * (size_t)H * 2;
        const size_t ad = md * I * 2;
        // EXL3 uses pre_wq as the dequantized weight-strip cache; the FP8 grouped path reuses the
        // same region as the [pair, H] BF16 down-projection slab, which is far smaller.
        const size_t wq = g.exl3 ? (size_t)g.strip_item_cap * (size_t)H * I
                                 : (size_t)g.moe_max_pairs * (size_t)H * 2;
        set(kGabPreQ8, "pre_q8", q8, kGalRouted, true);
        set(kGabPreSx, "pre_sx", sx, kGalRouted, true);
        set(kGabPreXh, "pre_xh", xh, kGalRouted, true);
        set(kGabPreGp, "pre_gp", gp, kGalRouted, true);
        set(kGabPreUp, "pre_up", up, kGalRouted, true);
        set(kGabPreA8d, "pre_a8d", a8d, kGalRouted, true);
        set(kGabPreSxd, "pre_sxd", sxd, kGalRouted, true);
        set(kGabPreXhd, "pre_xhd", xhd, kGalRouted, true);
        set(kGabPreAG, "pre_a_g", ag, kGalRouted, true);
        set(kGabPreAU, "pre_a_u", au, kGalRouted, true);
        set(kGabPreAD, "pre_a_d", ad, kGalRouted, true);
        set(kGabPreWq, "pre_wq", wq, kGalRouted, true);
        const size_t Pmax = (size_t)M * (size_t)topk;
        set(kGabPreTok, "pre_tok", Pmax * 4, kGalRouted, true);
        set(kGabPrePw, "pre_pw", Pmax * 4, kGalRouted, true);
        set(kGabPreOrd, "pre_ord", Pmax * 4, kGalRouted, true);
        set(kGabPreTab, "pre_tab", pre_tab_cap * 4, kGalRouted, true);
    }
    set(kGabHcSplit, "hc_split", (size_t)16 * 32 * 25 * 4, kGalHcAttn | kGalHcFfn, true);
    if (g.hc_xmx) {
        const size_t D = (size_t)hc * (size_t)H;
        // hoisted out of the wide-chunk strip loop (one split of the layer's immutable fn matrix, read at the start
        // of every attention strip and every FFN strip): must stay intact across the attention phases in between.
        push(kGabHcFnHi, "hc_fn_hi", 32 * D * 2);
        push(kGabHcFnLo, "hc_fn_lo", 32 * D * 2);
        set(kGabHcMixes, "hc_mixes", (size_t)R * 32 * 4, kGalHcAttn | kGalHcFfn, true);
        set(kGabHcSq, "hc_sq", (size_t)R * 4, kGalHcAttn | kGalHcFfn, true);
    }
    if (g.linear_num_heads > 0) {
        const size_t kda_l = (size_t)std::min(M, g.kda_strip_rows) * (size_t)g.linear_num_heads;
        set(kGabKdaQhat, "kda_qhat", kda_l * 128 * 4, kGalKda, true);
        set(kGabKdaKhat, "kda_khat", kda_l * 128 * 4, kGalKda, true);
        set(kGabKdaDecay, "kda_decay", kda_l * 128 * 4, kGalKda, true);
        set(kGabKdaBeta, "kda_beta", kda_l * 4, kGalKda, true);
        if (g.kda_chunk) {
            set(kGabKdaCEnd, "kda_c_end", (size_t)nch * 128 * 4, kGalKda, true);
            const size_t tile = (size_t)nch * 64 * 128 * 2;
            set(kGabKdaKpHi, "kda_kp_hi", tile, kGalKda, true);
            set(kGabKdaKpLo, "kda_kp_lo", tile, kGalKda, true);
            set(kGabKdaKcHi, "kda_kc_hi", tile, kGalKda, true);
            set(kGabKdaKcLo, "kda_kc_lo", tile, kGalKda, true);
            set(kGabKdaVvHi, "kda_vv_hi", tile, kGalKda, true);
            set(kGabKdaVvLo, "kda_vv_lo", tile, kGalKda, true);
            set(kGabKdaQeHi, "kda_qe_hi", tile, kGalKda, true);
            set(kGabKdaQeLo, "kda_qe_lo", tile, kGalKda, true);
            set(kGabKdaKdHi, "kda_kd_hi", (size_t)nch * 128 * 64 * 2, kGalKda, true);
            set(kGabKdaKdLo, "kda_kd_lo", (size_t)nch * 128 * 64 * 2, kGalKda, true);
            set(kGabKdaQkHi, "kda_qk_hi", (size_t)nch * 64 * 64 * 2, kGalKda, true);
            set(kGabKdaQkLo, "kda_qk_lo", (size_t)nch * 64 * 64 * 2, kGalKda, true);
            set(kGabKdaTMat, "kda_t_mat", (size_t)nch * 64 * 64 * 4, kGalKda, true);
            // Wave 4A keeps the KDA recurrence state 100% in SLM: the kernels take these pointers but never
            // dereference them (`(void)s_hi; (void)s_lo;`). Keep 64-byte dummies instead of two 2 MiB images.
            set(kGabKdaSHi, "kda_s_hi", 64, kGalKda, true);
            set(kGabKdaSLo, "kda_s_lo", 64, kGalKda, true);
        }
    }
    // Round sizes and accumulate the un-aliased footprint.
    for (int i = 0; i < kGabCount; ++i) {
        Glm5ArenaRegion& r = plan.regions[i];
        if (r.bytes) r.bytes = al(r.bytes);
        plan.unique_bytes += r.bytes;
        // dedicated regions conflict with everything
        if (r.bytes && (!r.pooled || !compact)) r.phases = kDedicated;
    }

    // Packer: lowest offset that clears every mask-overlapping placement (first fit over forbidden intervals).
    auto pack = [&](const std::vector<int>& ids, bool alias, std::vector<size_t>* out_off) -> size_t {
        std::vector<int> order = ids;
        if (alias) {
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                if (plan.regions[a].bytes != plan.regions[b].bytes) return plan.regions[a].bytes > plan.regions[b].bytes;
                return a < b;
            });
        }
        struct Placed { size_t off, bytes; uint32_t mask; };
        std::vector<Placed> placed;
        size_t end = 0;
        std::vector<std::pair<size_t, size_t>> forb;
        for (int id : order) {
            Glm5ArenaRegion& r = plan.regions[id];
            if (r.bytes == 0) {
                if (out_off) (*out_off)[(size_t)id] = 0;
                continue;
            }
            size_t off = 0;
            if (alias) {
                forb.clear();
                for (const Placed& p : placed)
                    if (p.mask & r.phases) forb.push_back({p.off, p.off + p.bytes});
                std::sort(forb.begin(), forb.end());
                for (const auto& f : forb) {
                    if (f.first >= off + r.bytes) break;
                    if (f.second > off) off = al(f.second);
                }
                const size_t padded = al(r.bytes);
                placed.push_back({off, padded, r.phases});
                end = std::max(end, off + padded);
            } else {
                off = end;
                end += al(r.bytes);
            }
            if (out_off) (*out_off)[(size_t)id] = off;
        }
        return end;
    };

    if (!compact) {
        // Safe mode: legacy sequential allocation, each region to the device pool while it fits, else loan.
        size_t dev_used = 0, loan_used = 0;
        for (int i = 0; i < kGabCount; ++i) {
            Glm5ArenaRegion& r = plan.regions[i];
            if (r.bytes == 0) continue;
            const size_t sz = al(r.bytes);
            if (dev_budget != (size_t)-1 && (dev_used > dev_budget || sz > dev_budget - dev_used)) {
                r.offset = loan_used;
                r.in_loan = true;
                loan_used += sz;
            } else {
                r.offset = dev_used;
                r.in_loan = false;
                dev_used += sz;
            }
        }
        plan.dev_bytes = dev_used;
        plan.loan_bytes = loan_used;
        return plan;
    }

    // Compact mode: if the fully aliased layout fits the device budget, keep it whole; else split the regions into
    // a device set and a loan set (largest first, each packed independently with the same mask-disjoint aliasing).
    std::vector<int> all_ids;
    for (int i = 0; i < kGabCount; ++i) if (plan.regions[i].bytes) all_ids.push_back(i);
    const size_t full = pack(all_ids, true, nullptr);
    if (dev_budget == (size_t)-1 || full <= dev_budget) {
        std::vector<size_t> off((size_t)kGabCount, 0);
        pack(all_ids, true, &off);
        for (int i : all_ids) {
            Glm5ArenaRegion& r = plan.regions[i];
            r.offset = off[(size_t)i];
            r.in_loan = false;
        }
        plan.dev_bytes = full;
        plan.loan_bytes = 0;
        return plan;
    }
    std::vector<int> by_size = all_ids;
    std::sort(by_size.begin(), by_size.end(), [&](int a, int b) {
        if (plan.regions[a].bytes != plan.regions[b].bytes) return plan.regions[a].bytes > plan.regions[b].bytes;
        return a < b;
    });
    std::vector<int> dev_set, loan_set;
    for (int id : by_size) {
        dev_set.push_back(id);
        if (pack(dev_set, true, nullptr) <= dev_budget) continue;
        dev_set.pop_back();
        loan_set.push_back(id);
    }
    // Anything that did not fit the device set goes to the loan, even when smaller than the largest loaned one.
    // (The loop above already routes each rejected region to the loan.)
    std::vector<size_t> dev_off((size_t)kGabCount, 0), loan_off((size_t)kGabCount, 0);
    plan.dev_bytes = pack(dev_set, true, &dev_off);
    plan.loan_bytes = pack(loan_set, true, &loan_off);
    for (int i : dev_set) {
        plan.regions[i].offset = dev_off[(size_t)i];
        plan.regions[i].in_loan = false;
    }
    for (int i : loan_set) {
        plan.regions[i].offset = loan_off[(size_t)i];
        plan.regions[i].in_loan = true;
    }
    return plan;
}

// CPU reference oracle used by the GPU-free suites. The functions mirror the rounding-independent
// fp32 math of the Xe2 kernels; every input/output vector is fp32 and row-major.

// Layer-N NextN draft block, CPU references (fp32; the Xe2 path rounds to BF16 between stages).
// Input stage for position p: out[H] = eh_proj[H,2H] @ concat(rmsnorm(emb) * enorm_w, rmsnorm(h) * hnorm_w), where
// emb is the embedding of the token that FOLLOWS position p and h the backbone's collapsed pre-norm hidden state of p.
// rmsnorm(x) = x * rsqrt(mean(x^2) + eps); the weight multiplies afterwards, exactly as the dsv41 rmsnorm kernel.
void glm5_mtp_input_reference(const float* emb, const float* h, const float* enorm_w, const float* hnorm_w,
                              const float* eh_proj, int H, float eps, float* out);
// Head: logits[V] = lm_head[V,H] @ (rmsnorm(x) * head_norm_w) -- shared_head.norm, then the backbone's lm_head.
void glm5_mtp_head_reference(const float* x, const float* head_norm_w, const float* lm_head, int H, int V, float eps,
                             float* logits);

// One KDA recurrence step for one head. q/k/v/gate have head_dim elements; state is
// [head_dim(value) rows, head_dim(key) cols]. beta uses sigmoid(b_raw), q/k are L2-normalized,
// q is additionally scaled by 1/sqrt(head_dim), and the HF negative log-decay becomes exp(lower_bound*sigmoid(exp(A_log)*g)) (g must already include dt_bias).
void glm5_kda_step_reference(const float* q, const float* k, const float* v, const float* g,
                             float b_raw, float A_log, float lower_bound, int head_dim,
                             float* state, float* out);

// mHC pre/post/comb calculation for one token. x is [hc*H], fn [(2+hc)*hc,hc*H],
// base [(2+hc)*hc], scale [3]. pre/post [hc], comb [hc,hc] (row-major, as written by the GPU kernel).
void glm5_hc_mix_reference(const float* x, const float* fn, const float* base, const float* scale,
                           int H, int hc, int sinkhorn_iters, float norm_eps, float hc_eps,
                           float* pre, float* post, float* comb);

// sigmoid/noaux_tc router selection. Returns ids in descending biased-score order and normalized weights.
void glm5_router_topk_reference(const float* logits, const float* bias, int E, int topk,
                                float route_scale, int* ids, float* weights);

// Compress one complete 4-token indexer group. keys/gates are [4,index_dim], ape [4,index_dim].
void glm5_index_compress4_reference(const float* keys, const float* gates, const float* ape,
                                    int index_dim, float* out_key);

// Expand compressed-group selections into physical token ids and append the unfinished tail.
// pos is the absolute query position; out has kg*group+group-1 entries.
void glm5_index_expand_reference(const int* groups, int kg, int group, int pos, int* out);

// Compact 516 B GPU top-64 + exp-mass transfer record written by glm5_topk64_mass_s2:
// 64 descending (val, idx) pairs (val[0] = max finite logit, ties by smaller token id) + total exp-mass
// (negative encodes row_has_nan = true so the full row is read cleanly on fallback).
struct Glm5Top64Packed {
    static constexpr int K = 64;
    static constexpr int kChunks = 128; // matches GpuTop64Mass::kMassWorkGroups
    static constexpr int kWords = 129;  // 64 val + 64 idx + 1 mass/nan
    float val[K];
    int32_t idx[K];
    float mass;
};
static_assert(sizeof(Glm5Top64Packed) == 516, "Glm5Top64Packed must be exactly 516 bytes");

inline void glm5_unpack_top64_mass(const Glm5Top64Packed& src, GpuTop64Mass& dst) noexcept {
    static_assert(Glm5Top64Packed::K == GpuTop64Mass::K, "top-64 width mismatch");
    std::memcpy(dst.val, src.val, sizeof(dst.val));
    std::memcpy(dst.idx, src.idx, sizeof(dst.idx));
    dst.row_has_nan = (src.mass < 0.0f) || std::isnan(src.mass);
    dst.mass = dst.row_has_nan ? 0.0f : src.mass;
}

// Whether a SamplingParams configuration is eligible for the certified GPU top-64 + exp-mass path
// (either exact top_k in 1..64 or certified nucleus top_p < 1.0 without penalties/logprobs/grammar/suppress).
inline bool glm5_can_use_gpu_topk64(const SamplingParams& sp, bool structured_active = false) noexcept {
    if (structured_active || sp.suppressed_token_id >= 0) return false;
    return sp.uses_gpu_topk() || Sampler::nucleus_from_topk_ok(sp);
}

// Whether the 64 GPU top-k pairs hold the exact unfiltered/pre-top-p support needed by
// Sampler::sample_topk_with_probs / Sampler::verify_draft_token_dist_topk.
inline bool glm5_top64_exact_support(const GpuTop64Mass& g, int V, const SamplingParams& sp) noexcept {
    if (g.row_has_nan || sp.temperature <= 0.0f || sp.has_penalties() || sp.reports_logprobs() ||
        sp.suppressed_token_id >= 0) {
        return false;
    }
    if (sp.top_k > 0 && sp.top_k <= GpuTop64Mass::K) {
        const int need = (V < sp.top_k) ? V : sp.top_k;
        for (int i = 0; i < need; ++i) {
            if (!std::isfinite(g.val[i])) return false;
        }
        return true;
    }
    if (sp.top_k == 0 && sp.min_p > 0.0f && sp.min_p <= 1.0f && std::isfinite(g.val[0])) {
        const float mx = g.val[0];
        const float threshold = std::max(mx - 30.0f * sp.temperature, mx + sp.temperature * std::log(sp.min_p));
        return V <= GpuTop64Mass::K || (std::isfinite(g.val[GpuTop64Mass::K - 1]) && g.val[GpuTop64Mass::K - 1] < threshold);
    }
    return false;
}

// Certified single-token sampling from a GpuTop64Mass record; returns false without touching Sampler RNG
// when full-row fallback is required (NaN, overflow beyond top-64, penalties/grammar/logprobs).
inline bool glm5_try_sample_top64(const GpuTop64Mass& g, int V, Sampler& sampler,
                                  const SamplingParams& sp, int& out_token, bool structured_active = false) {
    if (!glm5_can_use_gpu_topk64(sp, structured_active) || g.row_has_nan) return false;
    if (sp.uses_gpu_topk()) {
        if (!glm5_top64_exact_support(g, V, sp)) return false;
        const int k = (V < GpuTop64Mass::K) ? V : GpuTop64Mass::K;
        out_token = sampler.sample_from_topk(g.val, g.idx, k, sp);
        return true;
    }
    if (Sampler::nucleus_from_topk_ok(sp)) {
        return sampler.sample_nucleus_from_topk(g, V, sp, out_token);
    }
    return false;
}

// Default minimum row count for GLM-5.3 absorbed-MLA XMX (glm5_mla_{qback,vproj}_xmx_bf16).
// #199: keep serial M=1, MTP verify M=2..16 and SoloSpec on the identical non-XMX FP32-FMA path by
// default (kMaxVerify + 1 = 17). Opt in to the +9.6% M=1..16 sliced/DPAS XMX path with
// XE_GLM5_MLA_XMX_MIN_M=1 for diagnostics/benchmarks.
inline constexpr int kGlm5MlaXmxDefaultMinM = 17;
inline constexpr int kGlm5MlaXmxSliceRows = 8;

struct Glm5MlaSlice {
    int m_off = 0;
    int m_sub = 0;
};

struct Glm5MlaXmxDispatchPlan {
    bool use_xmx = false;
    bool sliced = false;
    int n_slices = 0;
    Glm5MlaSlice slices[2]{};
};

// Pure-CPU MLA XMX dispatch planner shared by Glm5NextModel and CPU unit tests.
// When single_pass_m16 is true (VNNI-prepacked kv_b kernels), M = 9..16 execute in one launch
// with two 8-row DPAS accumulators (reading kv_b once instead of twice, bit-identical to sliced M <= 8).
inline constexpr Glm5MlaXmxDispatchPlan glm5_plan_mla_xmx(int M, int min_m, int max_verify,
                                                          bool enabled, bool has_kernels,
                                                          bool single_pass_m16 = false) noexcept {
    Glm5MlaXmxDispatchPlan plan{};
    if (!enabled || !has_kernels || M < 1 || M < min_m) return plan;
    plan.use_xmx = true;
    if (M <= max_verify) {
        if (single_pass_m16 && M <= 16) {
            plan.sliced = false;
            plan.n_slices = 1;
            plan.slices[0] = Glm5MlaSlice{0, M};
            return plan;
        }
        plan.sliced = true;
        int off = 0;
        while (off < M && plan.n_slices < 2) {
            const int sub = (M - off) < kGlm5MlaXmxSliceRows ? (M - off) : kGlm5MlaXmxSliceRows;
            plan.slices[plan.n_slices++] = Glm5MlaSlice{off, sub};
            off += sub;
        }
    }
    return plan;
}

// Pack one layer's BF16 kv_b_proj [H*512, 512] into exact-same-size VNNI layout [H, 131072] uint32:
//   wk_vnni[h][nb=0..31][kb=0..15][t=0..7][lane=0..15] from kv_b[h, k0+2t..k0+2t+1, n] (K=256, N=512).
//   wv_vnni[h][nb=0..15][kb=0..31][t=0..7][lane=0..15] from kv_b[h, 256+n, k0+2t..k0+2t+1] (N=256, K=512).
inline void glm5_pack_kv_b_vnni(const uint16_t* kv_b, int H, uint32_t* out) noexcept {
    for (int h = 0; h < H; ++h) {
        const uint16_t* src_h = kv_b + static_cast<size_t>(h) * 512u * 512u;
        uint32_t* wk_out = out + static_cast<size_t>(h) * 131072u;
        for (int nb = 0; nb < 32; ++nb) {
            const int n0 = nb * 16;
            for (int kb = 0; kb < 16; ++kb) {
                const int k0 = kb * 16;
                uint32_t* dst = wk_out + (static_cast<size_t>(nb) * 16u + static_cast<size_t>(kb)) * 128u;
                for (int t = 0; t < 8; ++t) {
                    const uint16_t* row_lo = src_h + static_cast<size_t>(k0 + 2 * t) * 512u + n0;
                    const uint16_t* row_hi = row_lo + 512u;
                    for (int lane = 0; lane < 16; ++lane) {
                        dst[t * 16 + lane] = static_cast<uint32_t>(row_lo[lane]) |
                                             (static_cast<uint32_t>(row_hi[lane]) << 16);
                    }
                }
            }
        }
        uint32_t* wv_out = wk_out + 65536u;
        const uint16_t* wv_src = src_h + 256u * 512u;
        for (int nb = 0; nb < 16; ++nb) {
            const int n0 = nb * 16;
            for (int kb = 0; kb < 32; ++kb) {
                const int k0 = kb * 16;
                uint32_t* dst = wv_out + (static_cast<size_t>(nb) * 32u + static_cast<size_t>(kb)) * 128u;
                for (int lane = 0; lane < 16; ++lane) {
                    const uint16_t* row = wv_src + static_cast<size_t>(n0 + lane) * 512u + k0;
                    for (int t = 0; t < 8; ++t) {
                        dst[t * 16 + lane] = static_cast<uint32_t>(row[2 * t]) |
                                             (static_cast<uint32_t>(row[2 * t + 1]) << 16);
                    }
                }
            }
        }
    }
}

} // namespace xe2
