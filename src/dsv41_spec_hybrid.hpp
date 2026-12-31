// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// DeepSeek-V4.1 speculative decode: longer drafts from the drafters the session already has. Host arithmetic only (no
// device, no kernel); DeepseekV41Model::dspark_propose() and run_dsv41_session() (src/main.cpp) use it.
//
// Exactness. Every token any of these drafters proposes is still verified by one target pass over
// [pending token, d_0 .. d_{K-1}] (greedy: the argmax of each row; sampled: Leviathan rejection against the proposal
// distribution, a point mass q = 1 for the n-gram / echo tokens). A draft is a function of history only: committed
// tokens and rows of EARLIER verify passes, never of the pass that verifies it. So they change how many tokens one step
// verifies, never which tokens are emitted: greedy stays token-identical to serial decode (ndiff = 0).
//
//   1. Chained DSpark blocks (XE_DSPARK_CHAIN, default 1 when --dspark > dspark_block_size). The DSpark head drafts one
//      block of B tokens. When every token of the block passed the confidence gate and the running product of the head's
//      acceptance probabilities is still >= XE_DSPARK_CHAIN_CUM (default 0.45), another block is drafted from the last
//      draft token. The window ring of each MTP layer holds the previous block's draft KV for those positions while the
//      next block runs, and is restored afterwards. At most ceil(15 / B) blocks, never more than 15 drafts.
//   2. Echo memory + token recycling (XE_DSV41_SOLOSPEC_EXT, default 1): the SoloSpec echo memory (context n-gram of
//      orders 1, 2, 3, 4, 6, 8 -> the target's next token) learned from the prompt and from EVERY verify row, accepted
//      or rejected, plus the Jacobi carry (the target's token on the row right after a rejected draft). Used for
//        - a long exact match (order >= 4) that drafts more than a DSpark block (0 ms draft),
//        - tail extension after a DSpark block every token of which passed the gate (order >= 3, after the
//          XE_DSV41_SUFFIX_HYBRID suffix index),
//        - recycling when the DSpark gate stopped before 2 drafts (a chain of >= 3 tokens, carry first).
#include "drafter.hpp"

#include <algorithm>
#include <array>
#include "env_num.hpp"
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

// 15 drafts and the pending token fill the 16 exact verify rows (DeepseekV41Model::kMaxVerify).
inline constexpr int kDsDsparkMaxK = 15;
inline constexpr float kDsDsparkChainCumDefault = 0.45f;

// --dspark range for deepseek_v41 (0 = off). Fails closed outside 0..15.
inline void ds_dspark_check_k(int k) {
    if (k < 0 || k > kDsDsparkMaxK)
        throw std::runtime_error("Fail-closed: deepseek_v41 --dspark must be in 0.." + std::to_string(kDsDsparkMaxK) +
                                 " (got " + std::to_string(k) + ")");
}

// Maximum verify rows (1 + drafts) one hybrid suffix / echo step may use. With offloaded routed experts extra rows
// beyond one DSpark block read cold NVMe experts in a single dependent step (measured S=12: 350 experts, 2.35 s), so the
// cap is 1 + dspark_k unless XE_DSV41_SOLOSPEC_MAX_VERIFY (whole number in [1, max_verify_cap]) raises it. When every
// routed expert is resident, the cap is max_verify_cap. Returns the number of drafts allowed (rows - 1).
inline int ds_solo_max_verify(bool offloading, int dspark_k, int max_verify_cap, const char* env) {
    ds_dspark_check_k(dspark_k);
    if (max_verify_cap < 1 || max_verify_cap > kDsDsparkMaxK + 1)
        throw std::invalid_argument("ds_solo_max_verify: max_verify_cap must be in 1.." + std::to_string(kDsDsparkMaxK + 1));
    int rows = offloading ? std::min(max_verify_cap, dspark_k + 1) : max_verify_cap;
    if (env != nullptr && env[0] != '\0') {
        char* end = nullptr;
        const bool digits = env[0] >= '0' && env[0] <= '9';
        const long v = digits ? std::strtol(env, &end, 10) : 0;
        if (!digits || *end != '\0' || v < 1 || v > max_verify_cap)
            throw std::runtime_error(std::string("Fail-closed: XE_DSV41_SOLOSPEC_MAX_VERIFY must be a whole number in [1, ") +
                                     std::to_string(max_verify_cap) + "] (got '" + env + "')");
        rows = (int)v;
    }
    return rows - 1;
}

// A 0/1 switch: unset or empty keeps `dflt`; anything but "0" and "1" fails closed.
inline bool ds_env_switch(const char* name, const char* value, bool dflt) {
    return env_01_value(name, value, dflt);
}

// A finite number in [lo, hi]; unset or empty keeps `dflt`.
inline float ds_env_unit(const char* name, const char* value, float dflt, float lo, float hi) {
    if (value == nullptr || value[0] == '\0') return dflt;
    char* end = nullptr;
    const float v = std::strtof(value, &end);
    if (end == value || *end != '\0' || !std::isfinite(v) || v < lo || v > hi)
        throw std::runtime_error(std::string("Fail-closed: ") + name + " must be a number in [" + std::to_string(lo) +
                                 ", " + std::to_string(hi) + "] (got '" + value + "')");
    return v;
}

struct DsDsparkChain {
    bool on = false;                            // more than one DSpark block may run in one proposal
    float min_cum = kDsDsparkChainCumDefault;   // a further block needs the running acceptance product >= this
};

// XE_DSPARK_CHAIN (0|1, default 1) and XE_DSPARK_CHAIN_CUM ([0, 1], default 0.45). Chaining is on only when the
// requested draft length exceeds one block. Both variables are parsed (and fail closed) even when it is off.
inline DsDsparkChain ds_dspark_chain_resolve(const char* chain_env, const char* cum_env, int draft_k, int block) {
    DsDsparkChain c;
    const bool want = ds_env_switch("XE_DSPARK_CHAIN", chain_env, true);
    c.min_cum = ds_env_unit("XE_DSPARK_CHAIN_CUM", cum_env, kDsDsparkChainCumDefault, 0.0f, 1.0f);
    c.on = want && block > 0 && draft_k > block;
    return c;
}

// Draft tokens block `blk` (0-based, blk >= 1) of a chained proposal may add, 0 = stop. drafted: tokens drafted by
// blocks 0..blk-1, every one of them full (blk * block); cum: the gate's running product over them (conf_known: the
// checkpoint has the confidence head, so cum is measured). The block's anchor sits at pos_next + blk * block, its rows
// end at pos_next + (blk + 1) * block - 1, and the window ring holds the draft KV of every earlier block.
inline int ds_dspark_chain_next(const DsDsparkChain& c, int draft_k, int block, int blk, int drafted, bool conf_known,
                                double cum, int pos_next, int max_seq, int window) {
    if (!c.on || block <= 0 || blk < 1 || drafted != blk * block) return 0;
    const int k = std::min(draft_k, kDsDsparkMaxK);
    if (drafted >= k) return 0;
    if (!conf_known || !(cum >= (double)c.min_cum)) return 0;
    if ((long long)pos_next + (long long)(blk + 1) * block > (long long)max_seq) return 0;
    if ((long long)(blk + 1) * block > (long long)window) return 0;
    return std::min(block, k - drafted);
}

// Most draft rows of one chained proposal (the ring backup / draft KV scratch of each MTP layer).
inline int ds_dspark_chain_rows(int block) {
    if (block <= 0) return 0;
    return (kDsDsparkMaxK + block - 1) / block * block;
}

// What one dspark_propose() call did (read by the session for the hybrid drafters and the decode summary).
struct DsDsparkProposeInfo {
    int blocks = 0;            // DSpark blocks run (0: none, e.g. at the end of the context)
    int drafted = 0;           // tokens drafted
    bool gate_stopped = false; // the confidence gate refused a token (else every requested token was drafted, or the
                               // chain rule ended the proposal on a block boundary)
    bool conf_known = false;   // the confidence head was read for every drafted token
    double cum = 1.0;          // running acceptance product of the drafted tokens (conf_known)
};

// SoloSpec echo memory for DeepSeek-V4.1 (the form of src/solospec.hpp without trees or a cost model): context
// n-gram -> the target's next token, orders 1, 2, 3, 4, 6, 8, learned from the prompt and from every verify row. The
// newest answer for a context replaces an older one. Host RAM: 6 tables x 2^table_bits x 16 B (6 MiB at 16 bits).
class DsEchoMemory {
public:
    static constexpr int kOrders = 6;
    static constexpr std::array<int, kOrders> kOrder{1, 2, 3, 4, 6, 8};
    static constexpr int kMaxOrder = 8;
    static constexpr int kMaxExt = 32;
    static constexpr int kPromptWindow = 32768;

    struct Chain {
        int n = 0;
        int min_order = 0;   // shortest context order a token of the chain came from (0: the carry led it)
        bool carry = false;  // the first token is the carry
        std::array<int, kDsDsparkMaxK> tok{};
    };

    explicit DsEchoMemory(int table_bits = 16) : bits_(std::clamp(table_bits, 8, 24)), tab_((size_t)kOrders << bits_) {}

    void reset() {
        std::fill(tab_.begin(), tab_.end(), Entry{});
        tail_len_ = 0;
        carry_ = -1;
    }

    // The prompt's (context, next prompt token) pairs over its last kPromptWindow tokens, then its tail.
    void ingest_prompt(const int* toks, int n) {
        const int start = std::max(0, n - kPromptWindow);
        for (int i = start; i + 1 < n; ++i) learn(toks + i + 1, i + 1 - start, toks[i + 1]);
        for (int i = std::max(start, n - kMaxOrder); i < n; ++i) push_tail(toks[i]);
    }

    // A token joins the committed stream.
    void commit(int tok) { push_tail(tok); }

    // One target row on the committed stream (a serial step): the target's token after the committed tail + `tok`.
    void learn_serial(int tok, int target) {
        int ctx[kMaxOrder + 1];
        int len = copy_tail(ctx);
        ctx[len++] = tok;
        learn(ctx + len, len, target);
    }

    // One verify pass. in[0 .. rows) = [pending token, d_0 .. d_{rows-2}] on top of the committed tail; row_tgt[i]: the
    // target's token (argmax) after in[0 .. i]. Every row is learned: an accepted row is the committed path, a rejected
    // row is still the target's answer for the context it saw (echo).
    void learn_pass(const int* in, int rows, const int* row_tgt) {
        rows = std::clamp(rows, 0, kMaxExt);
        int ctx[kMaxOrder + kMaxExt];
        const int t = copy_tail(ctx);
        for (int i = 0; i < rows; ++i) {
            ctx[t + i] = in[i];
            learn(ctx + t + i + 1, t + i + 1, row_tgt[i]);
        }
    }

    // Carry (Jacobi): the target's token on the row right after the first rejected draft, or -1.
    void set_carry(int tok) { carry_ = tok; }
    int carry() const { return carry_; }

    // Up to cap tokens after (committed tail + ext[0 .. ext_len)), each from the longest context of order >= min_order
    // the memory holds. use_carry: the carry may lead the chain when no context of that order matches. Reads only.
    Chain propose(const int* ext, int ext_len, int cap, int min_order, bool use_carry) const {
        Chain ch;
        cap = std::clamp(cap, 0, kDsDsparkMaxK);
        ext_len = std::clamp(ext_len, 0, kMaxExt);
        int ctx[kMaxOrder + kMaxExt + kDsDsparkMaxK];
        int len = copy_tail(ctx);
        for (int i = 0; i < ext_len; ++i) ctx[len++] = ext[i];
        ch.min_order = 1 << 30;
        for (int n = 0; n < cap; ++n) {
            int order = 0;
            int tok = predict(ctx + len, len, min_order, order);
            if (tok < 0 && n == 0 && use_carry && carry_ >= 0) {
                tok = carry_;
                order = 0;
                ch.carry = true;
            }
            if (tok < 0) break;
            ch.tok[(size_t)n] = tok;
            ch.min_order = std::min(ch.min_order, order);
            ctx[len++] = tok;
            ch.n = n + 1;
        }
        if (ch.n == 0) ch.min_order = 0;
        return ch;
    }

private:
    struct Entry {
        uint64_t key = 0;   // 0 = empty
        int tok = -1;
        int pad = 0;
    };

    static uint64_t key_of(const int* end, int n, int order_idx) {
        uint64_t h = 0x9E3779B97F4A7C15ULL * (uint64_t)(order_idx + 1);
        for (int i = -n; i < 0; ++i) {
            h ^= (uint64_t)(uint32_t)end[i];
            h *= 0x100000001B3ULL;
            h ^= h >> 32;
        }
        h ^= h >> 29;
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 32;
        return h != 0 ? h : 1;
    }
    size_t slot_of(int order_idx, uint64_t key) const { return ((size_t)order_idx << bits_) + (size_t)(key >> (64 - bits_)); }

    int predict(const int* end, int len, int min_order, int& order) const {
        for (int o = kOrders - 1; o >= 0; --o) {
            const int ord = kOrder[(size_t)o];
            if (ord > len || ord < min_order) continue;
            const uint64_t key = key_of(end, ord, o);
            const Entry& e = tab_[slot_of(o, key)];
            if (e.key == key && e.tok >= 0) {
                order = ord;
                return e.tok;
            }
        }
        return -1;
    }
    void learn(const int* end, int len, int next) {
        for (int o = 0; o < kOrders && kOrder[(size_t)o] <= len; ++o) {
            const uint64_t key = key_of(end, kOrder[(size_t)o], o);
            tab_[slot_of(o, key)] = Entry{key, next, 0};
        }
    }
    void push_tail(int tok) {
        if (tail_len_ == kMaxOrder) {
            std::memmove(tail_, tail_ + 1, (kMaxOrder - 1) * sizeof(int));
            --tail_len_;
        }
        tail_[tail_len_++] = tok;
    }
    int copy_tail(int* ctx) const {
        std::memcpy(ctx, tail_, (size_t)tail_len_ * sizeof(int));
        return tail_len_;
    }

    int bits_;
    std::vector<Entry> tab_;
    int tail_[kMaxOrder] = {};
    int tail_len_ = 0;
    int carry_ = -1;
};

// Where a step's drafts came from (decode summary).
enum class DsDraftSrc : uint8_t { DSpark, Suffix, Echo };

// Priority 1: a long exact continuation that beats one DSpark block, from the suffix index (match >= 4 tokens), else
// the echo memory (every token from a context of order >= 4). Returns the token count (0: none), > block only.
inline int ds_hybrid_long_match(const SuffixDrafter* suf, const DsEchoMemory* mem, int tok, int cap, int block,
                                int* out, DsDraftSrc& src) {
    cap = std::min(cap, kDsDsparkMaxK);
    if (cap <= block) return 0;
    if (suf) {
        const SuffixMatch sm = suf->match_tail(&tok, 1, cap, /*min_match_n=*/4);
        if (sm.match_len >= 4 && sm.num_draft > block) {
            const int n = std::min(sm.num_draft, cap);
            for (int j = 0; j < n; ++j) out[j] = sm.tokens[(size_t)j];
            src = DsDraftSrc::Suffix;
            return n;
        }
    }
    if (mem) {
        const DsEchoMemory::Chain ch = mem->propose(&tok, 1, cap, /*min_order=*/4, /*use_carry=*/false);
        if (ch.n > block) {
            for (int j = 0; j < ch.n; ++j) out[j] = ch.tok[(size_t)j];
            src = DsDraftSrc::Echo;
            return ch.n;
        }
    }
    return 0;
}

// Priority 2: tokens to append after a DSpark proposal [tok, d_0 .. d_{k-1}] whose every token passed the gate: the
// suffix index (match >= 3 tokens over the drafted tail), else the echo memory (contexts of order >= 3). At most cap.
inline int ds_hybrid_tail_extend(const SuffixDrafter* suf, const DsEchoMemory* mem, int tok, const int* drafts, int k,
                                 int cap, int* out, DsDraftSrc& src) {
    cap = std::min(cap, kDsDsparkMaxK);
    if (cap <= 0 || k < 0 || k >= kDsDsparkMaxK) return 0;
    int ext[1 + kDsDsparkMaxK];
    ext[0] = tok;
    for (int j = 0; j < k; ++j) ext[1 + j] = drafts[j];
    if (suf) {
        const SuffixMatch sm = suf->match_tail(ext, 1 + k, cap, /*min_match_n=*/3);
        if (sm.match_len >= 3 && sm.num_draft > 0) {
            const int n = std::min(sm.num_draft, cap);
            for (int j = 0; j < n; ++j) out[j] = sm.tokens[(size_t)j];
            src = DsDraftSrc::Suffix;
            return n;
        }
    }
    if (mem) {
        const DsEchoMemory::Chain ch = mem->propose(ext, 1 + k, cap, /*min_order=*/3, /*use_carry=*/false);
        if (ch.n > 0) {
            for (int j = 0; j < ch.n; ++j) out[j] = ch.tok[(size_t)j];
            src = DsDraftSrc::Echo;
            return ch.n;
        }
    }
    return 0;
}

// Priority 3 (recycling): when the DSpark gate stopped before 2 drafts, a chain of >= 3 tokens from the verify-row
// memory (the carry may lead it; every later token from a context of order >= 3). Returns the count, 0 or >= 3.
inline int ds_hybrid_recycle(const DsEchoMemory* mem, int tok, int cap, int* out) {
    if (!mem) return 0;
    const DsEchoMemory::Chain ch = mem->propose(&tok, 1, std::min(cap, kDsDsparkMaxK), /*min_order=*/3, /*use_carry=*/true);
    if (ch.n < 3) return 0;
    for (int j = 0; j < ch.n; ++j) out[j] = ch.tok[(size_t)j];
    return ch.n;
}

} // namespace xe2
