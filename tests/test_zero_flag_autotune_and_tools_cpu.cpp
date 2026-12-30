// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only regression:
//   1. Zero-flag auto-tune recommendations across all 12 engine families + unknown model_type:
//      no Qwen4-only flags leak into engines that reject them.
//   2. A malformed sibling tool call preserves already-parsed valid tool calls and is surfaced
//      as content instead of wiping the turn (fail-closed only when zero valid calls remain).
//   3. GPU logit filter capability policy and double-buffered upload/launch slot bookkeeping.

#include "../src/auto_profile.hpp"
#include "../src/gpu_sampler_filter.hpp"
#include "../src/http_server.cpp"
#include "../src/platform_process.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <string_view>
#include <vector>
#include <unistd.h>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
    } else {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++g_fail;
    }
}

using namespace xe2;
using namespace xe2::hwpolicy;

std::vector<std::string> split_ws(const std::string& s) {
    std::vector<std::string> out;
    std::size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n')) ++i;
        if (i >= s.size()) break;
        std::size_t j = i;
        while (j < s.size() && s[j] != ' ' && s[j] != '\t' && s[j] != '\n') ++j;
        out.push_back(s.substr(i, j - i));
        i = j;
    }
    return out;
}

bool has_token(const std::vector<std::string>& t, const std::string& flag) {
    for (const auto& x : t) if (x == flag) return true;
    return false;
}

bool has_token_value(const std::vector<std::string>& t, const std::string& flag, const std::string& value) {
    for (std::size_t i = 0; i + 1 < t.size(); ++i)
        if (t[i] == flag && t[i + 1] == value) return true;
    return false;
}

bool contains(const std::string& hay, const std::string& needle) {
    return hay.find(needle) != std::string::npos;
}

Topology make_topology(int gpus = 1, uint64_t vram_gib = 32, uint64_t ram_gib = 64) {
    Topology t;
    t.cpu.isa = CpuIsa::Avx2Fma;
    t.cpu.physical_cores = 8;
    t.cpu.logical_cores = 16;
    t.cpu.l3_bytes = 96ULL << 20;
    t.mem.total = ram_gib << 30;
    t.mem.available = (ram_gib - 8) << 30;
    t.mem.budget = t.mem.available;
    t.gpu.count = gpus;
    t.gpu.arch = vram_gib >= 28 ? "bmg_g31" : "bmg_g21";
    t.gpu.vram_bytes = vram_gib << 30;
    t.gpu.pcie_gt_s = 32.0;
    t.gpu.pcie_width = 16;
    t.gpu.bcs_copy_engine = true;
    t.storage.kind = StorageKind::Nvme;
    t.storage.nvme_gen = 4;
    t.storage.nvme_width = 4;
    return t;
}

ModelProfile make_profile(const std::string& model_type, ModelFormat fmt = ModelFormat::Exl3Mul1) {
    ModelProfile m;
    m.model_type = model_type;
    m.format = fmt;
    m.moe = false;
    m.weights_bytes = 16ULL << 30;
    return m;
}

void test_family_engine_mapping() {
    const std::vector<std::string> non_other = {
        "qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text", "qwen4", "qwen4_text",
        "qwen3_5", "qwen3_5_text", "qwen3_next",
        "llama", "qwen3",
        "gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text",
        "deepseek_v41", "deepseek_v41_text",
        "glm5_next", "glm5_next_text",
        "hy_v4_flash", "hy_v4_flash_text",
        "nemochonk", "nemochonk_text", "mistral5", "mistral_large5",
        "muse_glimmer", "muse_glimmer_text",
        "nemotron_h", "nemotron_h_cascade3",
        "lfm3",
        "inkling2", "inkling2_loop",
    };
    for (const auto& mt : non_other) {
        check(engine_from_model_type(mt) != Engine::Other, "engine_from_model_type maps " + mt);
    }
    check(engine_from_model_type("not_a_real_family") == Engine::Other, "unknown model_type maps to Engine::Other");
}

void test_zero_flag_recommendations() {
    const Topology t1 = make_topology(1, 32, 64);
    const Topology t2 = make_topology(2, 32, 128);

    // Qwen4 MoE keeps its hardware-mapped matrix.
    {
        const ModelProfile m = make_profile("qwen4_moe");
        const Recommendation r = recommend(t1, m, resolve_cpu_cold(CpuColdRequest::Off, t1, m));
        check(r.profile == "qwen4-32gb", "Qwen4 MoE keeps qwen4-32gb profile");
        const auto tok = split_ws(r.command);
        check(has_token_value(tok, "--kv-quant", "int8") && has_token_value(tok, "--max-seq", "262144") &&
                  has_token_value(tok, "--prefill-layer-slice", "2"),
              "Qwen4 MoE still receives its validated hardware flags");
        check(r.command.rfind("xe-serve serve --model <model-dir>", 0) == 0, "Qwen4 command prefix");
    }

    struct Family {
        const char* model_type;
        const char* profile;
        std::vector<const char*> allowed_flags;
    };
    const std::vector<Family> families = {
        {"qwen4", "qwen4-dense-default", {"--max-seq"}},
        {"qwen3_5", "qwen3-hybrid-default", {"--kv-quant", "--max-seq"}},
        {"qwen3_next", "qwen3-hybrid-default", {"--max-seq"}},
        {"qwen3_next_text", "qwen3-hybrid-default", {"--max-seq"}},
        {"llama", "llama-dense-default", {"--kv-quant", "--max-seq"}},
        {"qwen3", "llama-dense-default", {"--kv-quant", "--max-seq"}},
        {"gemma4", "gemma4-default", {"--max-seq"}},
        {"gemma4_text", "gemma4-default", {"--max-seq"}},
        {"nemotron_h", "nemotron-h-default", {"--max-seq"}},
        {"nemotron_h_cascade3", "nemotron-h-default", {"--max-seq"}},
        {"lfm3", "lfm3-single-gpu", {"--max-seq"}},
        {"hy_v4_flash", "hy41-default", {"--max-seq"}},
        {"inkling2", "inkling2-default", {"--max-seq"}},
        {"inkling2_loop", "inkling2-default", {"--max-seq"}},
    };
    for (const Family& f : families) {
        const ModelProfile m = make_profile(f.model_type);
        const Recommendation r = recommend(t1, m, resolve_cpu_cold(CpuColdRequest::Off, t1, m));
        check(r.profile == f.profile, std::string(f.model_type) + " picks " + f.profile + " (got " + r.profile + ")");
        check(r.command.rfind("xe-serve serve --model <model-dir>", 0) == 0,
              std::string(f.model_type) + " command prefix");
        check(r.command.find("/home/") == std::string::npos, std::string(f.model_type) + " command has no host paths");
        const auto tok = split_ws(r.command);
        check(tok.size() >= 4 && tok[0] == "xe-serve" && tok[1] == "serve" && tok[2] == "--model" &&
                  tok[3] == "<model-dir>",
              std::string(f.model_type) + " base command tokens");
        std::set<std::string> allowed;
        for (const char* a : f.allowed_flags) allowed.insert(a);
        // Every flag after the base tokens must be in the family allow-list (with a small set of value tokens).
        std::set<std::string> values = {"int8", "131072", "65536", "32768"};
        bool only_allowed = true;
        for (std::size_t i = 4; i < tok.size(); ++i) {
            if (!tok[i].empty() && tok[i][0] == '-' && tok[i].rfind("--", 0) == 0) {
                if (!allowed.count(tok[i])) only_allowed = false;
            } else if (!values.count(tok[i])) {
                only_allowed = false;
            }
        }
        check(only_allowed, std::string(f.model_type) + " emits only engine-compatible flags: " + r.command);
        // Explicitly forbid the Qwen4-35B-A3B MoE-only defaults on every non-Qwen4 family here.
        for (const char* bad : {"--max-concurrent", "--mtp-k", "--prefill-layer-slice", "--moe-cache-slots",
                                "--dflash", "--dflash-k", "--tp", "--pp", "--ep", "--moe-host-gb", "--moe-cpu-cold"}) {
            check(!has_token(tok, bad), std::string(f.model_type) + " omits " + bad);
        }
        if (r.profile == "lfm3-single-gpu" || r.profile == "gemma4-default" || r.profile == "nemotron-h-default" ||
            r.profile == "hy41-default" || r.profile == "inkling2-default") {
            check(!has_token(tok, "--kv-quant"), std::string(f.model_type) + " omits --kv-quant (engine accepts BF16 only)");
        }
        if (std::string(f.model_type).rfind("qwen3_next", 0) == 0) {
            check(!has_token(tok, "--kv-quant"), std::string(f.model_type) + " omits --kv-quant int8 (main.cpp rejects it)");
        }
        // The autoprofile plan must preserve the same safe flags (minus placeholders).
        const auto plan = xe2::autoprofile::plan_from_recommendation(r, {"xe-serve", "serve", "--model", "/models/x"});
        const std::vector<std::string> defaults = {"--max-seq", "131072", "65536", "32768", "--kv-quant", "int8"};
        for (const auto& a : plan.applied_args) {
            bool ok = false;
            for (const auto& d : defaults) if (a == d) ok = true;
            check(ok, std::string(f.model_type) + " autoprofile applies only safe default tokens (got " + a + ")");
        }
    }

    // Existing tuned families must not receive Qwen4-only incompatible flags.
    {
        const ModelProfile m = make_profile("muse_glimmer", ModelFormat::Int4);
        const Recommendation r = recommend(t1, m, resolve_cpu_cold(CpuColdRequest::Off, t1, m));
        const auto tok = split_ws(r.command);
        check(r.profile == "muse-glimmer-15-32gb", "Muse profile unchanged");
        check(has_token_value(tok, "--kv-quant", "int4"), "Muse gets int4 KV");
        check(!has_token_value(tok, "--kv-quant", "int8") && !has_token(tok, "--mtp-k") &&
                  !has_token(tok, "--max-concurrent") && !has_token(tok, "--prefill-layer-slice") &&
                  !has_token(tok, "--moe-cache-slots"),
              "Muse omits Qwen4-only incompatible flags");
    }
    {
        ModelProfile m = make_profile("nemochonk", ModelFormat::Mxfp4);
        m.moe = true;
        const Recommendation r = recommend(t2, m, resolve_cpu_cold(CpuColdRequest::Off, t2, m));
        const auto tok = split_ws(r.command);
        check(r.profile == "nemochonk-nano-95b", "NemoChonk profile unchanged");
        check(!has_token(tok, "--kv-quant") && !has_token(tok, "--max-concurrent") &&
                  !has_token(tok, "--prefill-layer-slice") && !has_token(tok, "--dflash"),
              "NemoChonk omits Qwen4-only incompatible flags");
    }
    {
        ModelProfile m = make_profile("deepseek_v41");
        m.moe = true;
        m.embedded_mtp = false;
        const Recommendation r = recommend(t2, m, resolve_cpu_cold(CpuColdRequest::Off, t2, m));
        const auto tok = split_ws(r.command);
        check(r.profile == "giant-moe-deepseek-v41", "DeepSeek profile unchanged");
        check(!has_token(tok, "--kv-quant") && !has_token(tok, "--max-concurrent") &&
                  !has_token(tok, "--mtp-k") && !has_token(tok, "--prefill-layer-slice") &&
                  !has_token(tok, "--moe-cache-slots"),
              "DeepSeek omits Qwen4-only incompatible flags");
        check(has_token(tok, "--moe-host-gb") && has_token_value(tok, "--max-seq", "131072"),
              "DeepSeek keeps validated host/max-seq flags");
        check(!has_token(tok, "--dspark"), "DeepSeek without embedded_mtp omits --dspark");
        m.embedded_mtp = true;
        const Recommendation r_mtp = recommend(t2, m, resolve_cpu_cold(CpuColdRequest::Off, t2, m));
        check(has_token_value(split_ws(r_mtp.command), "--dspark", "5"),
              "DeepSeek with embedded_mtp keeps --dspark 5");
    }
    {
        ModelProfile m = make_profile("glm5_next");
        m.moe = true;
        const Recommendation r = recommend(t2, m, resolve_cpu_cold(CpuColdRequest::Off, t2, m));
        const auto tok = split_ws(r.command);
        check(r.profile == "giant-moe-glm-flash", "GLM profile unchanged");
        check(has_token(tok, "--moe-host-gb"), "glm5_next keeps --moe-host-gb");
        check(!has_token(tok, "--kv-quant") && !has_token(tok, "--max-concurrent") &&
                  !has_token(tok, "--mtp-k") && !has_token(tok, "--prefill-layer-slice") &&
                  !has_token(tok, "--moe-cache-slots") && !has_token(tok, "--dflash"),
              "GLM omits Qwen4-only incompatible flags");
    }
    {
        ModelProfile m = make_profile("glm4");
        m.moe = true;
        const Recommendation r = recommend(t2, m, resolve_cpu_cold(CpuColdRequest::Off, t2, m));
        check(r.profile == "generic-failsafe", "non-glm5_next glm* falls back to generic-failsafe");
        check(!has_token(split_ws(r.command), "--moe-host-gb"), "glm4 never emits rejected --moe-host-gb");
    }

    // Unknown model_type: conservative fail-safe, zero injected flags.
    {
        const ModelProfile m = make_profile("brand_new_arch");
        const Recommendation r = recommend(t1, m, resolve_cpu_cold(CpuColdRequest::Off, t1, m));
        check(r.profile == "generic-failsafe", "unknown model_type uses generic-failsafe profile");
        check(r.command == "xe-serve serve --model <model-dir>",
              "unknown model_type command injects zero flags (got " + r.command + ")");
        check(!r.notes.empty(), "unknown model_type explains the fail-safe default");
    }
}

// ---- main.cpp launch-flag contract sweep -----------------------------------------------------------

struct EmittedFlag {
    std::string name;
    std::string value;
    bool has_value = false;
    bool placeholder = false;
};

bool is_placeholder_token(const std::string& v) {
    return v.size() >= 2 && v.front() == '<' && v.back() == '>';
}

bool parse_emitted_flags(const std::vector<std::string>& tokens, size_t start,
                         std::vector<EmittedFlag>& out, std::string& err) {
    static const std::set<std::string> no_value = {"--no-vision"};
    static const std::set<std::string> optional_value = {"--dflash"};
    auto is_flag = [](const std::string& s) {
        return s.size() >= 2 && s[0] == '-' && s[1] == '-';
    };
    for (size_t i = start; i < tokens.size();) {
        const std::string& f = tokens[i];
        if (!is_flag(f)) { err = "stray non-flag token '" + f + "'"; return false; }
        EmittedFlag ef;
        ef.name = f;
        if (no_value.count(f)) {
            out.push_back(std::move(ef));
            ++i;
            continue;
        }
        if (optional_value.count(f)) {
            if (i + 1 < tokens.size() && !is_flag(tokens[i + 1])) {
                ef.has_value = true;
                ef.value = tokens[i + 1];
                ef.placeholder = is_placeholder_token(ef.value);
                i += 2;
            } else {
                ++i;
            }
            out.push_back(std::move(ef));
            continue;
        }
        if (i + 1 >= tokens.size() || is_flag(tokens[i + 1])) {
            err = "flag '" + f + "' is missing its value";
            return false;
        }
        ef.has_value = true;
        ef.value = tokens[i + 1];
        ef.placeholder = is_placeholder_token(ef.value);
        out.push_back(std::move(ef));
        i += 2;
    }
    return true;
}

// Mirrors the per-family validation in src/main.cpp for flags emitted by recommend().
std::string main_flag_rejection(const ModelProfile& m, const std::vector<std::string>& tokens, size_t start = 0) {
    const std::string mt = canonical_model_family(m.model_type);
    std::vector<EmittedFlag> flags;
    std::string perr;
    if (!parse_emitted_flags(tokens, start, flags, perr)) return perr;
    auto get = [&](const char* name) -> const EmittedFlag* {
        for (const auto& f : flags) if (f.name == name) return &f;
        return nullptr;
    };
    auto has = [&](const char* name) { return get(name) != nullptr; };
    auto parse_int_val = [](const std::string& v, long long& out) {
        if (v.empty()) return false;
        char* end = nullptr;
        errno = 0;
        const long long x = std::strtoll(v.c_str(), &end, 10);
        if (errno != 0 || !end || *end != '\0') return false;
        out = x;
        return true;
    };

    const bool qwen4_dense_type = (mt == "qwen4" || mt == "qwen4_text");
    const bool qwen4_moe_type = (mt == "qwen4_moe" || mt == "qwen4_moe_text" || mt == "qwen4_exp" ||
                                 mt == "qwen4_exp_text" || qwen4_dense_type);
    const bool qwen4_full_type = (mt == "qwen4_moe" || mt == "qwen4_moe_text" || mt == "qwen4" ||
                                  mt == "qwen4_exp" || mt == "qwen4_exp_text");
    const bool dsv41_type = (mt == "deepseek_v41" || mt == "deepseek_v41_text");
    const bool glm5_type = (mt == "glm5_next" || mt == "glm5_next_text");
    const bool nemochonk_type = (mt == "nemochonk");
    const bool muse_glimmer_type = (mt == "muse_glimmer" || mt == "muse_glimmer_text");
    const bool hy41_type = (mt == "hy_v4_flash" || mt == "hy_v4_flash_text");
    const bool qwen3_hybrid_type = (mt == "qwen3_5" || mt == "qwen3_5_text");
    const bool llama_dense_type = (mt == "llama" || mt == "qwen3");
    const bool gemma4_type = (mt == "gemma4" || mt == "gemma4_text");
    const bool dense_batch_model = (mt == "llama" || mt == "qwen3" || mt == "qwen3_5" ||
                                    mt == "qwen3_5_text" || mt == "inkling2_loop" || mt == "gemma4");

    long long tp = 1, pp = 1, ep = 1, max_concurrent = 1, mtp_k = 0, dflash_k = 0, dspark_k = 0;
    long long max_seq = 0;
    bool pp_auto = false;
    auto read_num = [&](const char* name, long long& out) -> bool {
        const EmittedFlag* f = get(name);
        if (!f) return true;
        if (f->placeholder) return true;
        return parse_int_val(f->value, out);
    };
    if (!read_num("--tp", tp)) return "--tp is not an integer";
    if (!read_num("--ep", ep)) return "--ep is not an integer";
    if (!read_num("--max-concurrent", max_concurrent)) return "--max-concurrent is not an integer";
    if (!read_num("--mtp-k", mtp_k)) return "--mtp-k is not an integer";
    if (!read_num("--dflash-k", dflash_k)) return "--dflash-k is not an integer";
    if (!read_num("--dspark", dspark_k)) return "--dspark is not an integer";
    if (const EmittedFlag* ppf = get("--pp")) {
        if (!ppf->placeholder && ppf->value == "auto") pp_auto = true;
        else if (!ppf->placeholder && !parse_int_val(ppf->value, pp)) return "--pp is neither N nor auto";
    }
    if (const EmittedFlag* ms = get("--max-seq")) {
        if (!ms->placeholder && !parse_int_val(ms->value, max_seq)) return "--max-seq is not an integer";
    }

    if (const EmittedFlag* kv = get("--kv-quant")) {
        if (!kv->placeholder) {
            const std::string& v = kv->value;
            if (qwen3_hybrid_type) {
                if (v != "int8" && v != "bf16") return "--kv-quant " + v + " rejected on Qwen3 hybrid";
            } else if (llama_dense_type) {
                if (v != "int8" && v != "bf16") return "--kv-quant " + v + " rejected on Llama/Qwen3 dense";
            } else if (muse_glimmer_type) {
                if (v != "int4" && v != "bf16") return "--kv-quant " + v + " rejected on Muse Glimmer";
            } else if (v != "bf16" && !qwen4_moe_type) {
                return "--kv-quant " + v + " rejected on model_type=" + mt;
            }
        }
    }
    if (has("--max-seq")) {
        if (max_seq <= 0) return "--max-seq must be > 0";
        if (mt == "lfm3" && max_seq > 262144) return "LFM3 --max-seq must be <= 262144";
        if ((mt == "nemotron_h" || mt == "nemotron_h_cascade3") && m.max_position_embeddings > 0 &&
            max_seq > m.max_position_embeddings)
            return "nemotron_h --max-seq exceeds max_position_embeddings";
    }
    if (const EmittedFlag* hg = get("--moe-host-gb")) {
        if (!hg->placeholder) {
            const bool allowed = (qwen4_moe_type && mt != "gemma4") || dsv41_type || glm5_type ||
                                 nemochonk_type || hy41_type;
            if (!allowed) return "--moe-host-gb rejected on model_type=" + mt;
            if (qwen4_moe_type) {
                const EmittedFlag* slots = get("--moe-cache-slots");
                if (!slots || (!slots->placeholder && slots->value == "off"))
                    return "Qwen4 --moe-host-gb needs --moe-cache-slots";
            }
        }
    }
    if (has("--moe-cache-slots")) {
        if (!qwen4_moe_type) return "--moe-cache-slots rejected on model_type=" + mt;
        if (tp > 1) return "--moe-cache-slots supports --tp 1 only";
    }
    if (const EmittedFlag* cc = get("--moe-cpu-cold")) {
        if (!cc->placeholder && cc->value != "auto" && cc->value != "on" && cc->value != "off")
            return "--moe-cpu-cold must be auto|on|off";
    }
    if (tp > 1) {
        const bool allowed = qwen4_moe_type || muse_glimmer_type || nemochonk_type || qwen3_hybrid_type;
        if (!allowed) return "--tp > 1 rejected on model_type=" + mt;
        if ((muse_glimmer_type || nemochonk_type) && tp > 2) return "--tp > 2 rejected on " + mt;
    }
    if (has("--tp-collective-dtype")) {
        if (!qwen4_full_type) return "--tp-collective-dtype is Qwen4 only";
        if (tp <= 1) return "--tp-collective-dtype needs --tp > 1";
    }
    if (ep > 1) {
        const bool allowed = (qwen4_moe_type && !qwen4_dense_type) || dsv41_type || glm5_type || nemochonk_type;
        if (!allowed) return "--ep > 1 rejected on model_type=" + mt;
        if (qwen4_moe_type && max_concurrent > 1) return "Qwen4 --ep 2 supports --max-concurrent 1 only";
        if (qwen4_moe_type && has("--moe-cache-slots")) return "Qwen4 --ep 2 excludes --moe-cache-slots";
        if (tp > 1) return "--ep cannot combine with --tp > 1";
        if (pp_auto || pp > 1) return "--ep cannot combine with --pp";
    }
    if (pp_auto && tp > 1) return "--pp auto cannot combine with --tp > 1";
    if (pp > 1 && tp > 1) return "--pp > 1 cannot combine with --tp > 1";
    if (pp_auto && ep > 1) return "--pp auto cannot combine with --ep > 1";
    if (max_concurrent > 1) {
        const bool allowed = qwen4_full_type || dense_batch_model || muse_glimmer_type ||
                             nemochonk_type || dsv41_type || mt == "nemotron_h";
        if (!allowed) return "--max-concurrent > 1 rejected on model_type=" + mt;
        if (max_concurrent > 32) return "--max-concurrent must be <= 32";
        if (muse_glimmer_type && (pp_auto || pp > 1)) return "Muse batching cannot combine with --pp";
        if (dsv41_type && (pp > 1 || pp_auto || ep > 1 || (has("--dspark") && dspark_k > 0)))
            return "deepseek_v41 --max-concurrent > 1 requires single GPU and no --dspark";
        if (max_concurrent > 8 && has("--moe-cache-slots"))
            return "--max-concurrent > 8 cannot combine with --moe-cache-slots";
    }
    if (const EmittedFlag* slice = get("--prefill-layer-slice")) {
        long long n = 0;
        if (!slice->placeholder && !parse_int_val(slice->value, n)) return "--prefill-layer-slice is not an integer";
        if (n != 0) {
            if (!qwen4_full_type) return "--prefill-layer-slice is Qwen4 only";
            if (pp > 1 || pp_auto) return "--prefill-layer-slice cannot combine with --pp";
            if (tp > 1) return "--prefill-layer-slice requires --tp 1";
        }
    }
    if (const EmittedFlag* chunk = get("--prefill-chunk")) {
        long long n = 0;
        if (!chunk->placeholder && !parse_int_val(chunk->value, n)) return "--prefill-chunk is not an integer";
        if (n > 8192 && !(dsv41_type || glm5_type || nemochonk_type))
            return "--prefill-chunk > 8192 rejected on model_type=" + mt;
    }
    if (has("--dflash")) {
        const bool allowed = qwen4_full_type || gemma4_type || muse_glimmer_type ||
                             mt == "nemotron_h" || mt == "lfm3";
        if (!allowed) return "--dflash rejected on model_type=" + mt;
    }
    if (has("--dflash-k")) {
        if (!has("--dflash")) return "--dflash-k needs --dflash";
        if (dflash_k < 1 || dflash_k > 15) return "--dflash-k must be in 1..15";
    }
    if (has("--mtp-k")) {
        if (mtp_k < 0 || mtp_k > 7) return "--mtp-k must be in 0..7";
        if (mtp_k > 0) {
            const bool allowed = qwen4_full_type || nemochonk_type || glm5_type || qwen3_hybrid_type || dsv41_type;
            if (!allowed) return "--mtp-k rejected on model_type=" + mt;
            if (muse_glimmer_type) return "Muse Glimmer rejects --mtp-k";
        }
    }
    if (has("--dspark")) {
        if (dspark_k < 0) return "--dspark must be >= 0";
        const bool allowed = dsv41_type || mt == "inkling2_loop";
        if (!allowed) return "--dspark is DeepSeek-V4.1 / Inkling-2-Mini only";
        if (dsv41_type) {
            if (dspark_k > 15) return "--dspark must be <= 15 on DeepSeek-V4.1";
            if (dspark_k > 0 && !m.embedded_mtp) return "deepseek_v41 --dspark requires mtp.* DSpark weights";
            if (dspark_k > 0 && max_concurrent > 1) return "deepseek_v41 --dspark cannot combine with --max-concurrent > 1";
        } else if (dspark_k > 7) {
            return "--dspark must be <= 7 on Inkling-2-Mini";
        }
    }
    if (has("--mtp-weights")) {
        if (!qwen4_moe_type && !qwen3_hybrid_type && !glm5_type)
            return "--mtp-weights rejected on model_type=" + mt;
    }
    if (has("--moe-hot-profile")) {
        if (!qwen4_moe_type && !dsv41_type && !glm5_type && !nemochonk_type && !hy41_type)
            return "--moe-hot-profile rejected on model_type=" + mt;
    }
    if (const EmittedFlag* ng = get("--ngram-residency")) {
        if (!ng->placeholder && ng->value != "auto" && ng->value != "ram" && ng->value != "nvme" && ng->value != "mmap")
            return "--ngram-residency must be auto|ram|nvme|mmap";
    }
    if (has("--ngram-table")) {
        if (!qwen4_moe_type) return "--ngram-table rejected on model_type=" + mt;
    }
    if (const EmittedFlag* ct = get("--compact-threshold")) {
        if (!ct->placeholder) {
            char* end = nullptr;
            const double v = std::strtod(ct->value.c_str(), &end);
            if (!end || *end != '\0' || !(v >= 0.0 && v <= 1.0))
                return "--compact-threshold must be in [0, 1]";
        }
    }
    if (const EmittedFlag* en = get("--engram-dir")) {
        (void)en;
        if (!dsv41_type && !glm5_type && !nemochonk_type && !hy41_type)
            return "--engram-dir rejected on model_type=" + mt;
    }
    if (has("--prefix-cache-mb")) {
        const EmittedFlag* pc = get("--prefix-cache-mb");
        long long n = 0;
        if (!pc->placeholder && (!parse_int_val(pc->value, n) || n < 0))
            return "--prefix-cache-mb must be a non-negative integer";
    }
    return {};
}

void test_main_flag_contract_sweep() {
    const std::vector<std::string> all_model_types = {
        "qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text", "qwen4", "qwen4_text",
        "qwen3_5", "qwen3_5_text", "qwen3_next", "qwen3_next_text",
        "deepseek_v41", "deepseek_v41_text", "glm5_next", "glm5_next_text", "glm4", "glm5",
        "nemochonk", "nemochonk_text", "mistral5", "mistral_large5",
        "muse_glimmer", "muse_glimmer_text",
        "gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text",
        "nemotron_h", "nemotron_h_cascade3", "lfm3", "hy_v4_flash", "hy_v4_flash_text",
        "llama", "qwen3", "inkling2", "inkling2_loop", "unknown_new_arch",
    };
    const std::vector<std::pair<int, uint64_t>> rigs = {{1, 32}, {2, 32}, {2, 12}};
    for (const auto& mt : all_model_types) {
        for (const auto& [gpus, vram] : rigs) {
            for (bool mtp : {false, true}) {
                const Topology t = make_topology(gpus, vram, 64);
                ModelProfile m = make_profile(mt);
                m.moe = true;
                m.embedded_mtp = mtp;
                if (mt == "nemotron_h" || mt == "nemotron_h_cascade3") m.max_position_embeddings = 32768;
                const Recommendation r = recommend(t, m, resolve_cpu_cold(CpuColdRequest::Off, t, m));
                const auto tok = split_ws(r.command);
                const bool base_ok = tok.size() >= 4 && tok[0] == "xe-serve" && tok[1] == "serve" &&
                                     tok[2] == "--model" && tok[3] == "<model-dir>";
                check(base_ok, mt + " sweep command prefix");
                if (!base_ok) continue;
                const std::string why = main_flag_rejection(m, tok, 4);
                check(why.empty(), mt + " @" + std::to_string(gpus) + "x" + std::to_string(vram) +
                                       " emits only main.cpp-valid flags: " + why + " :: " + r.command);
                const auto plan = xe2::autoprofile::plan_from_recommendation(
                    r, {"xe-serve", "serve", "--model", "/models/x"});
                for (const auto& a : plan.applied_args) {
                    check(!is_placeholder_token(a), mt + " autoprofile skips placeholder token " + a);
                }
                const std::string plan_why = main_flag_rejection(m, plan.applied_args, 0);
                check(plan_why.empty(), mt + " @" + std::to_string(gpus) + "x" + std::to_string(vram) +
                                            " autoprofile emits only main.cpp-valid flags: " + plan_why);
            }
        }
    }

    // Explicit review regressions:
    {
        const Topology t = make_topology(1, 32, 64);
        for (const char* mt : {"qwen3_next", "qwen3_next_text"}) {
            ModelProfile m = make_profile(mt);
            const auto r = recommend(t, m, resolve_cpu_cold(CpuColdRequest::Off, t, m));
            check(!has_token(split_ws(r.command), "--kv-quant"),
                  std::string(mt) + " does not emit rejected --kv-quant int8");
        }
        ModelProfile m = make_profile("qwen4_moe_text");
        const auto r = recommend(t, m, resolve_cpu_cold(CpuColdRequest::Off, t, m));
        const auto tok = split_ws(r.command);
        check(r.profile == "qwen4-32gb" && has_token_value(tok, "--max-concurrent", "4") &&
                  has_token_value(tok, "--prefill-layer-slice", "2"),
              "qwen4_moe_text keeps its tuned Qwen4 flags");
        check(main_flag_rejection(m, tok, 4).empty(), "qwen4_moe_text flags are accepted by main.cpp");
    }
    {
        const Topology t12 = make_topology(2, 12, 64);
        ModelProfile m = make_profile("nemotron_h");
        m.max_position_embeddings = 32768;
        const auto r = recommend(t12, m, resolve_cpu_cold(CpuColdRequest::Off, t12, m));
        const auto tok = split_ws(r.command);
        check(has_token_value(tok, "--max-seq", "32768"),
              "nemotron_h on 2x12 GB clamps --max-seq to max_position_embeddings (got " + r.command + ")");
        check(main_flag_rejection(m, tok, 4).empty(), "nemotron_h clamped command is accepted");
    }
    {
        const Topology t = make_topology(2, 32, 128);
        ModelProfile m = make_profile("liam_fake");
        const auto r = recommend(t, m, resolve_cpu_cold(CpuColdRequest::Off, t, m));
        check(r.profile == "generic-failsafe" && r.command == "xe-serve serve --model <model-dir>",
              "unknown sweep model_type stays generic-failsafe");
    }
}

// ---- malformed sibling tool-call recovery ----------------------------------------------------------

Tokenizer make_byte_tokenizer() {
    std::vector<int> bs, cs;
    for (int b = 33; b <= 126; ++b) bs.push_back(b);
    for (int b = 161; b <= 172; ++b) bs.push_back(b);
    for (int b = 174; b <= 255; ++b) bs.push_back(b);
    cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b)
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) { bs.push_back(b); cs.push_back(256 + n++); }
    std::string vocab;
    for (size_t i = 0; i < cs.size(); ++i) {
        std::string ch;
        json_append_utf8(ch, (uint32_t)cs[i]);
        vocab += (i ? "," : "") + json_escape(ch) + ":" + std::to_string(i);
    }
    const auto dir = std::filesystem::temp_directory_path() /
                     ("xe-zero-flag-tools-" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "tokenizer.json")
        << "{\"model\":{\"type\":\"BPE\",\"vocab\":{" << vocab << "},\"merges\":[]},\"added_tokens\":["
        << "{\"id\":248045,\"content\":\"<|im_start|>\",\"special\":true},"
        << "{\"id\":248046,\"content\":\"<|im_end|>\",\"special\":true},"
        << "{\"id\":248068,\"content\":\"<think>\",\"special\":true},"
        << "{\"id\":248069,\"content\":\"</think>\",\"special\":true}]}";
    Tokenizer tok;
    const bool ok = tok.load(dir.string());
    std::filesystem::remove_all(dir);
    check(ok, "fixture: byte tokenizer loads");
    return tok;
}

GenResult run_nemochonk_tool_turn(const Tokenizer& tok, const std::string& output) {
    HttpServerConfig cfg;
    cfg.model_family = "nemochonk";
    cfg.max_seq = 1 << 16;
    cfg.default_thinking = false;
    PreparedChat p;
    p.is_chat = true;
    p.tools_enabled = true;
    p.tool_schemas["edit"] = {};
    p.prompt_reasoning = PromptReasoning::None;
    p.greq.prompt_ids = {1, 2};
    p.greq.max_tokens = 64;
    p.greq.sampling.temperature = 0.0f;
    p.greq.stop_on_eos = true;
    p.greq.thinking_close_id = -1;
    p.greq.thinking_tool_call_id = -1;
    const std::vector<int32_t> script = tok.encode(output, /*add_bos=*/false, /*allow_special=*/false);
    GenerateFn gen = [&](const GenerateRequest&, TokenCallback cb) {
        GenerateStats st;
        st.prompt_tokens = 2;
        for (int32_t t : script) {
            if (!cb(t, nullptr)) break;
            ++st.completion_tokens;
        }
        st.finish_reason = "stop";
        return st;
    };
    xe2::HttpMetricsRegistry metrics;
    return run_generation(cfg, tok, gen, p, /*cfd=*/-1, GenSink{}, metrics);
}

void test_malformed_sibling_preserves_valid_calls() {
    const Tokenizer tok = make_byte_tokenizer();
    // Valid call followed by a truncated/malformed sibling call.
    {
        const std::string output =
            "before [TOOL_CALLS]edit[ARGS]{\"path\":\"a.txt\"} [TOOL_CALLS]edit[ARGS]{\"path\":\"b.txt\"";
        const GenResult r = run_nemochonk_tool_turn(tok, output);
        check(!r.failed, "mixed valid+malformed turn is recoverable (not HTTP 500): " + r.error);
        check(r.error_code.empty(), "mixed turn leaves error_code empty");
        check(r.tool_calls.size() == 1, "mixed turn preserves the valid sibling tool call");
        if (r.tool_calls.size() == 1) {
            check(r.tool_calls[0].name == "edit" && contains(r.tool_calls[0].arguments_json, "a.txt"),
                  "preserved tool call keeps its name/arguments");
        }
        check(contains(r.full_content, "before"), "content before the valid call is preserved");
        check(contains(r.full_content, "{\"path\":\"b.txt\""),
              "malformed sibling text is surfaced in content: " + r.full_content);
        check(!contains(r.full_content, "[TOOL_CALLS]") && !contains(r.full_content, "[ARGS]"),
              "malformed sibling content leaks no raw control tokens: " + r.full_content);
    }
    // Malformed closed JSON sibling after a valid call.
    {
        const std::string output =
            "[TOOL_CALLS]edit[ARGS]{\"path\":\"a.txt\"}[TOOL_CALLS]edit[ARGS]{\"path\":\"b.txt\",\"x\":}";
        const GenResult r = run_nemochonk_tool_turn(tok, output);
        check(!r.failed && r.tool_calls.size() == 1, "malformed closed sibling preserves the valid call");
        check(contains(r.full_content, "\"x\":}"), "malformed closed sibling text is surfaced: " + r.full_content);
        check(!contains(r.full_content, "[TOOL_CALLS]") && !contains(r.full_content, "[ARGS]"),
              "closed malformed sibling content leaks no raw control tokens: " + r.full_content);
    }
    // [valid1, bad, valid2] keeps BOTH valid siblings across closed and truncated malformed calls.
    {
        const std::string output =
            "[TOOL_CALLS]edit[ARGS]{\"path\":\"a.txt\"}"
            "[TOOL_CALLS]edit[ARGS]{\"path\":\"b.txt\",\"x\":}"
            "[TOOL_CALLS]edit[ARGS]{\"path\":\"c.txt\"}";
        const GenResult r = run_nemochonk_tool_turn(tok, output);
        check(!r.failed && r.error_code.empty(), "triple with closed malformed middle recovers");
        check(r.tool_calls.size() == 2, "triple preserves BOTH valid siblings (got " +
                                              std::to_string(r.tool_calls.size()) + ")");
        if (r.tool_calls.size() == 2) {
            check(contains(r.tool_calls[0].arguments_json, "a.txt") &&
                      contains(r.tool_calls[1].arguments_json, "c.txt"),
                  "triple preserves valid1 and valid2 arguments");
        }
    }
    {
        const std::string output =
            "[TOOL_CALLS]edit[ARGS]{\"path\":\"a.txt\"}"
            "[TOOL_CALLS]edit[ARGS]{\"path\":\"b.txt\""
            "[TOOL_CALLS]edit[ARGS]{\"path\":\"c.txt\"}";
        const GenResult r = run_nemochonk_tool_turn(tok, output);
        check(!r.failed && r.error_code.empty(), "triple with truncated malformed middle recovers");
        check(r.tool_calls.size() == 2, "truncated-middle triple preserves BOTH valid siblings");
        if (r.tool_calls.size() == 2) {
            check(contains(r.tool_calls[0].arguments_json, "a.txt") &&
                      contains(r.tool_calls[1].arguments_json, "c.txt"),
                  "truncated-middle triple preserves valid1 and valid2 arguments");
        }
    }
    // Zero valid calls + unrecoverable corruption stays fail-closed (no body leak).
    {
        const std::string output = "before [TOOL_CALLS]edit[ARGS]{\"path\":\"b.txt\"";
        const GenResult r = run_nemochonk_tool_turn(tok, output);
        check(r.failed && r.error_code == "invalid_tool_call" && r.tool_calls.empty(),
              "malformed-only turn still fails closed with invalid_tool_call");
        check(!contains(r.full_content, "[TOOL_CALLS]") && !contains(r.full_content, "b.txt"),
              "malformed-only turn keeps the broken frame out of content: " + r.full_content);
    }
    // Parser-level: valid call parsed before malformed sibling is returned with invalid_call()=true
    // and a non-empty invalid_call_text().
    {
        const std::unordered_map<std::string, ToolParamSchema> schemas{{"edit", {}}};
        ToolCallStreamParser parser(schemas, ToolFormat::MistralV15);
        const std::string input =
            "[TOOL_CALLS]edit[ARGS]{\"path\":\"a.txt\"}[TOOL_CALLS]edit[ARGS]{\"path\":\"b.txt\"";
        auto out = parser.push(input);
        auto tail = parser.finish();
        out.calls.insert(out.calls.end(), tail.calls.begin(), tail.calls.end());
        check(parser.invalid_call(), "parser reports invalid_subsequent sibling");
        check(!parser.invalid_call_text().empty() && contains(parser.invalid_call_text(), "b.txt"),
              "parser keeps malformed call text for recovery");
        check(out.calls.size() == 1 && out.calls[0].name == "edit" && contains(out.calls[0].arguments_json, "a.txt"),
              "parser keeps the valid sibling call");
        check(contains(parser.invalid_call_text(), "b.txt"),
              "parser retains the malformed sibling body for recovery");
    }
    // Parser-level [valid1, closed-bad, valid2] keeps both valid calls.
    {
        const std::unordered_map<std::string, ToolParamSchema> schemas{{"edit", {}}};
        ToolCallStreamParser parser(schemas, ToolFormat::MistralV15);
        const std::string input =
            "[TOOL_CALLS]edit[ARGS]{\"path\":\"a.txt\"}"
            "[TOOL_CALLS]edit[ARGS]{\"path\":\"b.txt\",\"x\":}"
            "[TOOL_CALLS]edit[ARGS]{\"path\":\"c.txt\"}";
        auto out = parser.push(input);
        auto tail = parser.finish();
        out.calls.insert(out.calls.end(), tail.calls.begin(), tail.calls.end());
        check(parser.invalid_call() && out.calls.size() == 2,
              "parser preserves both valid siblings around malformed middle");
    }
    // Partial opener cut by a stop sequence must not duplicate [TOOL_CALLS] or leak raw tokens.
    {
        const std::unordered_map<std::string, ToolParamSchema> schemas{{"edit", {}}};
        ToolCallStreamParser parser(schemas, ToolFormat::MistralV15);
        const int open_id = 42;
        parser.use_control_token_ids(open_id, -1);
        const std::string body = "edit[ARGS]{\"path\":\"a.txt\"}";
        const std::string full = "[TOOL_CALLS]" + body;
        parser.note_visible_token(open_id, "[TOOL_CALLS]");
        parser.note_visible_token(-1, body);
        auto first = parser.push(full);
        check(first.calls.size() == 1, "partial-opener fixture parses the first valid call");
        // Stop sequence cuts the next control opener after "[TOOL_".
        parser.note_visible_token(open_id, "[TOOL_CALLS]");
        auto partial = parser.push("[TOOL_");
        check(partial.content.empty() && partial.calls.empty(), "cut opener prefix is held, not emitted");
        auto fin = parser.finish();
        check(fin.content.empty(), "stop-cut partial opener is not surfaced as content: " + fin.content);
        check(parser.invalid_call_text().empty() && !parser.invalid_call(),
              "stop-cut partial opener does not latch an invalid call");
        check(!contains(parser.invalid_call_text(), "[TOOL_CALLS][TOOL_"),
              "stop-cut opener prefix is never duplicated with [TOOL_CALLS]");
    }
}

// ---- GPU filter capability and double-buffer bookkeeping --------------------------------------------

struct CapEngine {
    int l0_ = 0;
    float logits[8]{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
    void* d_logits_ = logits;
    struct { int size = 1; } shard_;
    std::vector<void*> peers_;
    int tp_size_ = 1;
    int tp_rank_ = 0;
    int vocab_local_ = 8;
    struct { int vocab_size = 8; } cfg_{};
    bool softcap = false;
    bool exl3_deferred_softcap() const noexcept { return softcap; }
};

struct PingPongRt {
    using Kernel = const char*;
    int active_cl_ = 1; // immediate command list; recording (active_cl_ != cmdlist_) must be refused
    int cmdlist_ = 1;
    int launches = 0;
    int alloc_count = 0;
    std::vector<std::unique_ptr<std::byte[]>> slabs;
    std::vector<void*> device_allocs;
    std::vector<void*> h2d_dsts;
    Kernel try_get_kernel(int mod, Kernel name) const { return mod == 2 ? name : nullptr; }
    void* alloc_host(size_t n) {
        slabs.push_back(std::make_unique<std::byte[]>(n ? n : 1));
        return slabs.back().get();
    }
    void* alloc_device(size_t n) {
        slabs.push_back(std::make_unique<std::byte[]>(n ? n : 1));
        device_allocs.push_back(slabs.back().get());
        return slabs.back().get();
    }
    void free_host(void*) {}
    void free_device(void*, size_t) {}
    void h2d(void* dst, const void*, size_t) { h2d_dsts.push_back(dst); }
    template <class... Args>
    void launch(Kernel, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const Args&...) {
        ++launches;
    }
};

struct FilterEngine {
    PingPongRt l0_;
    float logits[8]{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
    void* d_logits_ = logits;
    struct { int size = 1; } shard_;
    std::vector<void*> peers_;
    bool softcap = false;
    bool throw_read = false;
    bool exl3_deferred_softcap() const noexcept { return softcap; }
    void read_topk_logits(int, int K, float* out_v, int* out_i) {
        if (throw_read) throw std::runtime_error("injected readback failure");
        for (int k = 0; k < K; ++k) { out_v[k] = -std::numeric_limits<float>::infinity(); out_i[k] = 0; }
        out_v[0] = 42.0f;
        out_i[0] = 3;
    }
    void read_all_logits(float* dst, int) { std::memcpy(dst, logits, sizeof(logits)); }
};

// Minimal engine that exposes tp_size_ > 1 without the required TP membership fields.
struct MissingTpMembersEngine {
    int l0_ = 0;
    float logits[8]{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
    void* d_logits_ = logits;
    int tp_size_ = 2;
};

// Filter mock whose launch_slot() fails after prepare_upload_slot() marks the slot pending.
struct FailingLaunchFilter {
    struct PreparedSlot { int slot = 0; };
    bool pending[2] = {false, false};
    bool fail_launch = true;
    int prepares = 0;
    int launches = 0;
    int releases = 0;
    bool available() const noexcept { return true; }
    int pick_upload_slot() noexcept {
        if (!pending[0]) return 0;
        if (!pending[1]) return 1;
        return -1;
    }
    bool prepare_upload_slot(int slot, const GpuLogitFilterPlan&, GrammarGpuMaskView, PreparedSlot& out) {
        const int s = slot & 1;
        if (pending[s]) return false;
        pending[s] = true;
        out.slot = s;
        ++prepares;
        return true;
    }
    bool launch_slot(void*, int, int, const PreparedSlot&) {
        ++launches;
        return !fail_launch;
    }
    void after_sync_slot(int slot) {
        if (pending[slot & 1]) {
            pending[slot & 1] = false;
            ++releases;
        }
    }
};

void test_gpu_filter_capability_and_double_buffer() {
    SamplingParams sp;
    sp.temperature = 0.0f;
    sp.logit_bias = {{1, 0.5f}};

    CapEngine eng;
    check(engine_can_gpu_filter_logits(eng, sp, true), "single-GPU greedy filter is enabled");
    check(!engine_can_gpu_filter_logits(eng, sp, false), "disabled filter is refused");
    SamplingParams lp = sp;
    lp.logprob_top = 5;
    check(!engine_can_gpu_filter_logits(eng, lp, true), "logprobs preserves host fallback");
    eng.softcap = true;
    check(!engine_can_gpu_filter_logits(eng, sp, true), "deferred softcap preserves host fallback");
    eng.softcap = false;
    eng.shard_.size = 2;
    check(!engine_can_gpu_filter_logits(eng, sp, true), "sharded logits preserve host fallback");
    eng.shard_.size = 1;
    eng.peers_.push_back(&eng);
    check(!engine_can_gpu_filter_logits(eng, sp, true), "TP peers preserve host fallback");
    eng.peers_.clear();
    eng.tp_size_ = 2;
    eng.tp_rank_ = 0;
    eng.vocab_local_ = 8;
    check(engine_can_gpu_filter_logits(eng, sp, true), "tp>1 rank 0 with full logits is allowed");
    eng.tp_rank_ = 1;
    check(!engine_can_gpu_filter_logits(eng, sp, true), "tp rank 1 is refused");
    eng.tp_rank_ = 0;
    eng.vocab_local_ = 4;
    check(!engine_can_gpu_filter_logits(eng, sp, true), "tp sharded vocab is refused");
    eng.vocab_local_ = 8;
    eng.tp_size_ = 1;

    // TP > 1 fails closed unless tp_rank_, vocab_local_ and cfg_.vocab_size are all provable.
    {
        MissingTpMembersEngine bad;
        check(!engine_can_gpu_filter_logits(bad, sp, true),
              "tp>1 without tp_rank_/vocab_local_/cfg_ fails closed");
    }

    // Double-buffer bookkeeping and try_sample on an immediate command list.
    {
        FilterEngine e;
        GpuLogitFilterDevice<PingPongRt, int> dev(e.l0_, 1, 2, 8);
        check(dev.available(), "filter device available");
        const size_t stride = dev.slot_stride_bytes();
        check(stride >= 64 && (stride & 63u) == 0u, "slot stride aligned");
        GpuLogitFilterPlan plan(sp, 8);
        Sampler sampler(sp, {});
        std::set<int> eos;
        std::vector<float> host;
        int fb = 0, tok = -1;
        check(try_sample_gpu_filtered_row(e, &dev, plan, 8, sp, sampler, nullptr, eos, host, fb, tok),
              "try_sample works through the double-buffered path on the immediate command list");
        check(tok == 3, "try_sample returned the engine top token");
        check(!dev.slot_pending(0) && !dev.slot_pending(1), "slot cleared after readback");
        check(e.l0_.h2d_dsts.size() == 1 && e.l0_.h2d_dsts[0] == e.l0_.device_allocs[0],
              "first upload used slot 0");
        check(try_sample_gpu_filtered_row(e, &dev, plan, 8, sp, sampler, nullptr, eos, host, fb, tok),
              "second try_sample succeeds");
        check(e.l0_.h2d_dsts.size() == 2 && e.l0_.h2d_dsts[1] == static_cast<std::byte*>(e.l0_.device_allocs[0]) + stride,
              "second upload ping-ponged to slot 1");
        check(!dev.slot_pending(0) && !dev.slot_pending(1), "second slot cleared after readback");

        // Recorded command-list mode must be rejected before uploading host staging slots.
        e.l0_.active_cl_ = 2; // != cmdlist_ (graph recording)
        const size_t h2d_before = e.l0_.h2d_dsts.size();
        tok = -1;
        check(!try_sample_gpu_filtered_row(e, &dev, plan, 8, sp, sampler, nullptr, eos, host, fb, tok),
              "try_sample refuses active_cl_ != cmdlist_ (recorded command list)");
        check(e.l0_.h2d_dsts.size() == h2d_before && !dev.slot_pending(0) && !dev.slot_pending(1),
              "rejected recorded-list call does not upload or leak slots");
        e.l0_.active_cl_ = e.l0_.cmdlist_;

        // Readback exception must release the pending slot via the RAII guard.
        e.throw_read = true;
        bool threw = false;
        try {
            try_sample_gpu_filtered_row(e, &dev, plan, 8, sp, sampler, nullptr, eos, host, fb, tok);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "readback exception propagates");
        check(!dev.slot_pending(0) && !dev.slot_pending(1),
              "readback exception releases the pending upload slot");
        e.throw_read = false;
        check(try_sample_gpu_filtered_row(e, &dev, plan, 8, sp, sampler, nullptr, eos, host, fb, tok) && tok == 3,
              "subsequent sample succeeds after a readback exception");

        // Direct slot bookkeeping: slot 0 and 1 can both be pending, duplicate slot 0 refused.
        GpuLogitFilterDevice<PingPongRt, int>::PreparedSlot ps0{}, ps1{};
        check(dev.prepare_upload_slot(0, plan, {}, ps0) && dev.slot_pending(0), "prepare slot 0");
        check(!dev.prepare_upload_slot(0, plan, {}, ps1), "pending slot 0 refused");
        check(dev.prepare_upload_slot(1, plan, {}, ps1) && dev.slot_pending(1), "prepare slot 1 while slot 0 pending");
        check(dev.pick_upload_slot() == -1, "pick_upload_slot refuses when both slots pending");
        dev.after_sync_slot(0);
        check(!dev.slot_pending(0) && dev.slot_pending(1), "after_sync_slot clears only slot 0");
        check(dev.pick_upload_slot() == 0, "pick_upload_slot returns freed slot 0");
        dev.after_sync_all();
        check(!dev.slot_pending(0) && !dev.slot_pending(1), "after_sync_all clears both slots");
    }

    // launch_slot() failure after prepare_upload_slot() must release pending_[slot].
    {
        FilterEngine e;
        GpuLogitFilterPlan plan(sp, 8);
        Sampler sampler(sp, {});
        std::set<int> eos;
        std::vector<float> host;
        int fb = 0, tok = -1;
        FailingLaunchFilter filter;
        check(!try_sample_gpu_filtered_row(e, &filter, plan, 8, sp, sampler, nullptr, eos, host, fb, tok),
              "launch_slot failure falls back");
        check(filter.releases == 1 && !filter.pending[0] && !filter.pending[1],
              "launch_slot failure releases the pending slot");
        filter.fail_launch = false;
        check(try_sample_gpu_filtered_row(e, &filter, plan, 8, sp, sampler, nullptr, eos, host, fb, tok) && tok == 3,
              "subsequent call succeeds after launch_slot failure released the slot");
        check(!filter.pending[0] && !filter.pending[1],
              "successful call also releases its slot");
    }
}

// ---- Windows URL allowlist and env-block helpers ----------------------------------------------------

void test_platform_process_helpers() {
    check(xe_is_safe_http_url("http://example.com"), "http URL allowed");
    check(xe_is_safe_http_url("https://example.com/path?q=1#frag"), "https URL allowed");
    check(xe_is_safe_http_url("http://localhost:8000/"), "localhost URL allowed");
    check(!xe_is_safe_http_url(""), "empty URL rejected");
    check(!xe_is_safe_http_url("http://"), "scheme without host rejected");
    check(!xe_is_safe_http_url("https://"), "https scheme without host rejected");
    check(!xe_is_safe_http_url("file:///etc/passwd"), "file:// rejected");
    check(!xe_is_safe_http_url("ms-msdt:/id"), "ms-msdt: rejected");
    check(!xe_is_safe_http_url("javascript:alert(1)"), "javascript: rejected");
    check(!xe_is_safe_http_url("ftp://example.com"), "ftp rejected");
    check(!xe_is_safe_http_url("HTTP://example.com"), "uppercase scheme rejected");
    check(!xe_is_safe_http_url("http://example.com/a b"), "whitespace rejected");
    check(!xe_is_safe_http_url("http://example.com/\nX"), "newline rejected");
    check(!xe_is_safe_http_url("http://example.com/\x01"), "control char rejected");
    check(!xe_is_safe_http_url("http://example.com/\x7f"), "DEL rejected");
    check(!xe_is_safe_http_url("http://example.com/\"x"), "double quote rejected");
    check(!xe_is_safe_http_url("http://example.com/'x"), "single quote rejected");
    check(!xe_is_safe_http_url("http://example.com\\evil"), "backslash rejected");
    check(!xe_is_safe_http_url("http:///path"), "empty authority rejected");
    check(!xe_open_url("file:///etc/passwd"), "xe_open_url rejects file://");
    check(!xe_open_url("ms-msdt:/id"), "xe_open_url rejects ms-msdt:");

    {
        const std::vector<std::pair<std::string, std::string>> base = {
            {"Path", "C:\\old"}, {"HOME", "/h"}, {"Zed", "1"}};
        const std::vector<std::pair<std::string, std::string>> over = {
            {"PATH", "C:\\new"}, {"XE_SERVE_API_KEY", "secret"}, {"home", "/new"}};
        const std::string block = xe_win_merge_env_block(base, over);
        check(block.size() >= 2 && block[block.size() - 1] == '\0' && block[block.size() - 2] == '\0',
              "env block is double-null terminated");
        std::vector<std::string> entries;
        for (size_t pos = 0; pos < block.size();) {
            const size_t end = block.find('\0', pos);
            if (end == std::string::npos || end == pos) break;
            entries.push_back(block.substr(pos, end - pos));
            pos = end + 1;
        }
        check(entries.size() == 4, "env block deduplicated case-insensitive keys (got " +
                                      std::to_string(entries.size()) + ")");
        if (entries.size() == 4) {
            check(entries[0] == "HOME=/new", "env block sorted first HOME override");
            check(entries[1] == "Path=C:\\new", "env block Path override deduplicated case-insensitively");
            check(entries[2] == "XE_SERVE_API_KEY=secret", "env block sorted XE_SERVE_API_KEY");
            check(entries[3] == "Zed=1", "env block sorted last");
        }
    }
    {
        const std::string empty = xe_win_merge_env_block({}, {});
        check(empty.size() == 2 && empty[0] == '\0' && empty[1] == '\0',
              "empty env block is double-null terminated");
        const std::string dup = xe_win_merge_env_block({{"Foo", "1"}, {"FOO", "2"}}, {});
        std::vector<std::string> entries;
        for (size_t pos = 0; pos < dup.size();) {
            const size_t end = dup.find('\0', pos);
            if (end == std::string::npos || end == pos) break;
            entries.push_back(dup.substr(pos, end - pos));
            pos = end + 1;
        }
        check(entries.size() == 1 && entries[0] == "Foo=2", "duplicate base env keys collapse case-insensitively");
    }
}

}  // namespace

int main() {
    test_family_engine_mapping();
    test_zero_flag_recommendations();
    test_main_flag_contract_sweep();
    test_malformed_sibling_preserves_valid_calls();
    test_gpu_filter_capability_and_double_buffer();
    test_platform_process_helpers();
    std::printf("test_zero_flag_autotune_and_tools_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
