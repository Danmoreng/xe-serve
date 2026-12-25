// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once

#include "muse_dflash_l2_head.hpp"

namespace xe2 {

// Opt-in (XE_MUSE_DFLASH_W4_HEAD=1) full-vocab (TP-sharded) INT4-g128 draft LM head for EXL3 targets:
//   Repacks ONLY [v_off .. v_off + v_local) from EXL3 lm_head directly into tiled [v_local/16, K/128, 16, 16]
//   GPU buffers (681.3 MiB on 1x B70, 341.0 MiB/card on 2x B70 TP2; 0 MiB persistent host RAM, 0 vocab misses,
//   0 dirty-ring syncs), runs muse_xedraft_v2_head_w4_top16_m16 + mg_top64_merge_pairs_f32 inside the
//   recorded DFlash-2 propose graph. Verification still uses exact 6-bpw EXL3 target lm_head (lossless!).
//   OFF by default: exact 6-bpw EXL3 head retains better draft logit ranking on 1x/2x B70 real T=1.0 mixed.
struct MuseDFlashW4FullHead {
    bool ready = false;
    int v_off = 0;
    int v_local = 0;
    int K = 0;
    int ng = 0;
    int n_chunks = 0;

    ze_module_handle_t mod = nullptr;
    ze_kernel_handle_t k_m8 = nullptr;
    ze_kernel_handle_t k_m16 = nullptr;

    void* d_w = nullptr;
    void* d_sc = nullptr;
    void* d_part_val = nullptr;
    void* d_part_idx = nullptr;
    size_t w_bytes = 0;
    size_t sc_bytes = 0;
    size_t part_bytes = 0;
    uint64_t calls = 0;

    void destroy(L0Runtime* rt) noexcept {
        if (!rt) return;
        auto free_dev = [&](void*& p, size_t& b) {
            if (p) { try { rt->free_device(p, b); } catch (...) {} p = nullptr; b = 0; }
        };
        free_dev(d_w, w_bytes);
        free_dev(d_sc, sc_bytes);
        free_dev(d_part_val, part_bytes);
        size_t pi_b = (d_part_idx != nullptr) ? (16ULL * (size_t)n_chunks * 16ULL * sizeof(int32_t)) : 0;
        free_dev(d_part_idx, pi_b);
        ready = false;
    }

    size_t active_weight_bytes() const noexcept {
        return w_bytes + sc_bytes;
    }

    bool init(L0Runtime& rt, const std::string& kernel_dir, const std::string& model_dir,
              const MuseGlimmerConfig& cfg, const Exl3Config* exl3_cfg,
              int v_off_in, int v_local_in) {
        if (const char* on_env = std::getenv("XE_MUSE_DFLASH_W4_HEAD");
            !on_env || on_env[0] == '\0' || std::strcmp(on_env, "0") == 0) {
            return false;
        }
        if (cfg.quant_format != MuseQuantFormat::EXL3_MUL1 || exl3_cfg == nullptr) return false;
        if (v_local_in <= 0 || (v_local_in % 16) != 0 || (v_off_in % 128) != 0) return false;
        if (cfg.hidden_size <= 0 || (cfg.hidden_size % 128) != 0) return false;
        // Guard smaller-VRAM cards (< 16 GiB) so we never risk OOM on 12 GB SKUs.
        if (rt.total_vram_bytes_ > 0 && rt.total_vram_bytes_ < (16ULL << 30)) return false;

        v_off = v_off_in;
        v_local = v_local_in;
        K = cfg.hidden_size;
        ng = K >> 7;
        n_chunks = (v_local + 127) >> 7;

        const auto t0 = std::chrono::steady_clock::now();
        try {
            mod = rt.load_module(kernel_dir, "xedraft_v2_l2_head",
                                 "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
            k_m8 = rt.get_kernel(mod, "muse_xedraft_v2_head_w4_top16_m8");
            k_m16 = rt.get_kernel(mod, "muse_xedraft_v2_head_w4_top16_m16");

            SafetensorsStore st;
            st.open_dir(model_dir);
            SafetensorsStore::H2DStream stream(rt);
            std::string pfx = (st.has("model.language_model.embed_tokens.weight") ||
                               st.has("model.language_model.embed_tokens.weight_packed"))
                                  ? "model.language_model."
                                  : "model.";
            std::string lm_base = "lm_head";
            if (!(st.has("lm_head.trellis") || st.has("lm_head.qweight"))) {
                lm_base = pfx + "embed_tokens";
            }
            if (!(st.has(lm_base + ".trellis") || st.has(lm_base + ".qweight"))) {
                st.drop_pages();
                return false;
            }
            const auto& meta = exl3_cfg->require_exl3_mul1(lm_base);
            const TensorView& tv_tr = st.has(lm_base + ".trellis") ? st.get(lm_base + ".trellis")
                                                                   : st.get(lm_base + ".qweight");
            const TensorView& tv_suh = st.get(lm_base + ".suh");
            const TensorView& tv_svh = st.get(lm_base + ".svh");
            const int stored_k = tv_suh.shape.empty() ? 0 : (int)tv_suh.shape[0];
            const int stored_n = tv_svh.shape.empty() ? 0 : (int)tv_svh.shape[0];
            if (stored_k != K || stored_n < v_off + v_local || (stored_n & 127) != 0) {
                st.drop_pages();
                return false;
            }

            std::vector<uint16_t> raw_tr(tv_tr.nbytes / 2);
            stream.read_host(st, tv_tr, raw_tr.data());
            std::vector<uint16_t> suh_u16(tv_suh.nbytes / 2), svh_u16(tv_svh.nbytes / 2);
            stream.read_host(st, tv_suh, suh_u16.data());
            stream.read_host(st, tv_svh, svh_u16.data());
            st.drop_pages();

            std::vector<float> suh((size_t)K), svh((size_t)stored_n);
            for (int k = 0; k < K; ++k) suh[(size_t)k] = MuseDFlashL2Head::f16_to_f32(suh_u16[(size_t)k]);
            for (int n = 0; n < stored_n; ++n) svh[(size_t)n] = MuseDFlashL2Head::f16_to_f32(svh_u16[(size_t)n]);

            const auto& lut = exl3_mul1_lut();
            const auto win = exl3_make_bit_windows(meta.bits2);
            const int n_kblk = K / 128;
            const int full_tn = stored_n / 16;
            const int nw16 = 8 * meta.bits2;
            const int nwords = 4 * meta.bits2;
            const int nb_begin = v_off / 128;
            const int nb_count = (v_local + 127) / 128;

            const size_t st_w_elems = (size_t)v_local * (size_t)(K / 8);
            const size_t st_sc_elems = (size_t)v_local * (size_t)ng;
            std::vector<uint32_t> st_w(st_w_elems, 0u);
            std::vector<float> st_sc(st_sc_elems, 0.0f);

            auto worker = [&](int idx0, int idx1) {
                alignas(64) float tile128[128 * 128];
                std::vector<float> w_stripe(128u * (size_t)K);
                std::vector<uint32_t> row_w((size_t)(K / 8));
                std::vector<float> row_sc((size_t)ng);
                for (int bi = idx0; bi < idx1; ++bi) {
                    const int nb = nb_begin + bi;
                    const int local_n0 = bi * 128;
                    const int global_n0 = nb * 128;
                    const int valid_n = std::min(128, v_local - local_n0);
                    if (valid_n <= 0) break;
                    const float* sv_blk = svh.data() + global_n0;
                    for (int kb = 0; kb < n_kblk; ++kb) {
                        const int k0 = kb * 128;
                        const float* su_blk = suh.data() + k0;
                        for (int kt = 0; kt < 8; ++kt) {
                            const size_t tr_row = (size_t)(kb * 8 + kt) * (size_t)full_tn + (size_t)(nb * 8);
                            for (int nt = 0; nt < 8; ++nt) {
                                const uint16_t* tsrc = raw_tr.data() + (tr_row + (size_t)nt) * (size_t)nw16;
                                exl3_decode_tile16_fast(tsrc, nwords, win, lut,
                                                        tile128 + (size_t)(kt * 16) * 128u + (size_t)(nt * 16), 128u);
                            }
                        }
                        for (int len = 1; len < 128; len <<= 1) {
                            for (int i = 0; i < 128; i += 2 * len) {
                                for (int j = 0; j < len; ++j) {
                                    float* r0 = tile128 + (size_t)(i + j) * 128u;
                                    float* r1 = tile128 + (size_t)(i + j + len) * 128u;
                                    for (int c = 0; c < 128; ++c) {
                                        const float a = r0[c], b = r1[c];
                                        r0[c] = a + b;
                                        r1[c] = a - b;
                                    }
                                }
                            }
                        }
                        for (int k = 0; k < 128; ++k) {
                            float* row = tile128 + (size_t)k * 128u;
                            const float su = su_blk[k] * kExl3InvSqrt128;
                            for (int c = 0; c < 128; ++c) row[c] *= su;
                            exl3_fwht_inplace(row, 128);
                            for (int c = 0; c < valid_n; ++c) {
                                w_stripe[(size_t)c * (size_t)K + (size_t)(k0 + k)] = row[c] * sv_blk[c];
                            }
                        }
                    }
                    for (int c = 0; c < valid_n; ++c) {
                        MuseDFlashL2Head::quantize_row_w4_g128(
                            w_stripe.data() + (size_t)c * (size_t)K, K, row_w.data(), row_sc.data());
                        const int slot_local = local_n0 + c;
                        const int blk16 = slot_local >> 4;
                        const int sub = slot_local & 15;
                        for (int g = 0; g < ng; ++g) {
                            const size_t grp = (size_t)blk16 * (size_t)ng + (size_t)g;
                            st_sc[grp * 16 + (size_t)sub] = row_sc[(size_t)g];
                            for (int j = 0; j < 16; ++j) {
                                st_w[grp * 256 + (size_t)j * 16 + (size_t)sub] = row_w[(size_t)g * 16 + (size_t)j];
                            }
                        }
                    }
                }
            };

            const int hw = (int)std::thread::hardware_concurrency();
            const int nt = std::max(1, std::min({16, hw > 0 ? hw : 4, nb_count}));
            std::vector<std::thread> threads;
            threads.reserve((size_t)(nt - 1));
            for (int t = 1; t < nt; ++t) {
                threads.emplace_back([&, t] { worker((t * nb_count) / nt, ((t + 1) * nb_count) / nt); });
            }
            worker(0, nb_count / nt);
            for (auto& th : threads) th.join();

            w_bytes = st_w_elems * sizeof(uint32_t);
            sc_bytes = st_sc_elems * sizeof(float);
            part_bytes = 16ULL * (size_t)n_chunks * 16ULL * sizeof(float);
            d_w = rt.alloc_device(w_bytes, 64);
            d_sc = rt.alloc_device(sc_bytes, 64);
            d_part_val = rt.alloc_device(part_bytes, 64);
            d_part_idx = rt.alloc_device(16ULL * (size_t)n_chunks * 16ULL * sizeof(int32_t), 64);
            {
                L0Runtime::DmaUnwindGuard guard(rt);
                rt.h2d(d_w, st_w.data(), w_bytes); // h2d-batch-synced
                rt.h2d(d_sc, st_sc.data(), sc_bytes); // h2d-batch-synced
                rt.sync();
            }
            const double init_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const double gpu_mib = (double)(w_bytes + sc_bytes + 2ULL * part_bytes) / (1024.0 * 1024.0);
            std::fprintf(stderr,
                         "[MuseDFlashW4Head] ON: shard=[%d..%d) (%d rows, %d chunks, %.1f MiB GPU, 0 MiB host, init=%.0fms)\n",
                         v_off, v_off + v_local, v_local, n_chunks, gpu_mib, init_ms);
            ready = true;
            return true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[MuseDFlashW4Head] fallback to exact lm_head (%s)\n", e.what());
            destroy(&rt);
            return false;
        }
    }

    void enqueue_top64(L0Runtime& rt, ze_kernel_handle_t k_merge_pairs, void* h_mask, int M,
                       void* d_out_ids, void* d_out_vals, float out_mult, float softcap) {
        ze_kernel_handle_t kh = (M <= 8) ? k_m8 : k_m16;
        const int n_pairs = n_chunks * 16;
        rt.ts_project(M, -1, "df_lm_head_w4", [&] { return active_weight_bytes(); }, [&] {
            rt.launch(kh, (uint32_t)n_chunks, 1u, 1u, 128u, 1u, 1u,
                      h_mask, d_w, d_sc, d_w, d_sc,
                      d_part_val, d_part_idx, M, v_local, 0, K);
            rt.launch(k_merge_pairs, (uint32_t)M, 1u, 1u, 256u, 1u, 1u,
                      d_part_val, d_part_idx, d_out_ids, d_out_vals, M, n_pairs, out_mult, softcap);
        });
        ++calls;
    }
};

} // namespace xe2
