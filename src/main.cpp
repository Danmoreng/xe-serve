#include "drafter.hpp"
#include "gemma4_model.hpp"
#include "http_server.hpp"
#include "inkling2_dspark.hpp"
#include "inkling2_model.hpp"
#include "json_mini.hpp"
#include "llama_model.hpp"
#include "qwen3_hybrid_model.hpp"
#include "qwen3_dflash2.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

static std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            size_t idx = 0;
            int v = std::stoi(item, &idx);
            if (idx != item.size()) throw std::runtime_error("Invalid token id in CSV: " + item);
            out.push_back(v);
        }
    }
    return out;
}

static std::string resolve_kernel_dir(const std::string& requested, bool explicit_flag) {
    if (explicit_flag) {
        if (!fs::is_directory(requested)) {
            throw std::runtime_error("Explicit --kernels directory does not exist: " + requested);
        }
        return requested;
    }
    if (fs::is_directory("kernels")) return "kernels";
    char exe_buf[4096];
    ssize_t len = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (len > 0) {
        exe_buf[len] = '\0';
        fs::path exe_dir = fs::path(exe_buf).parent_path();
        fs::path c1 = exe_dir / "kernels";
        if (fs::is_directory(c1)) return c1.string();
        fs::path c2 = exe_dir.parent_path() / "kernels";
        if (fs::is_directory(c2)) return c2.string();
    }
    throw std::runtime_error("Cannot find kernels/ directory (pass --kernels <dir>)");
}

static std::string default_model_name(const std::string& model_dir) {
    fs::path p(model_dir);
    std::string name = p.filename().string();
    if (name.empty()) name = p.parent_path().filename().string();
    return name.empty() ? "local-model" : name;
}

static std::string detect_model_type(const std::string& model_dir) {
    if (model_dir.size() >= 5) {
        std::string ext = model_dir.substr(model_dir.size() - 5);
        for (char& ch : ext) ch = (char)std::tolower((unsigned char)ch);
        if (ext == ".gguf") {
        throw std::runtime_error(
            "GGUF files are not supported by xe-serve (fail-closed DNR-014). "
            "xe-serve runs native XeBit (XeBit4 / XeBit3.6m / XeBit3) checkpoints for Qwen3.5/3.8, Gemma-4-26B-A4B, and Llama/Nanbeige, "
            "plus native NVFP4/MXFP8 Inkling-2-Mini. For GGUF models, use llama.cpp (SYCL/Vulkan).");
        }
    }
    if (!fs::is_directory(model_dir)) {
        throw std::runtime_error("Model path is not a directory: " + model_dir +
                                 " (pass a HuggingFace-style XeBit or Inkling-2 checkpoint directory containing config.json)");
    }
    std::string cfg_path = model_dir + "/config.json";
    std::ifstream ifs(cfg_path);
    if (!ifs) {
        throw std::runtime_error("Cannot open " + cfg_path +
                                 " (xe-serve expects a native XeBit or Inkling-2 checkpoint directory; GGUF/AWQ/EXL2/raw BF16 are not supported)");
    }
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal j = JsonParser::parse(txt);
    if (!j.has("model_type") || j.at("model_type").type != JsonVal::String) {
        throw std::runtime_error("Missing string model_type in " + cfg_path);
    }
    return j.at("model_type").as_str();
}

static std::set<int> load_eos_ids(const std::string& model_dir, const std::string& model_type) {
    std::set<int> eos = (model_type == "inkling2_loop") ? std::set<int>{200006} : std::set<int>{1, 106, 50};
    auto try_file = [&](const std::string& path) -> bool {
        std::ifstream ifs(path);
        if (!ifs) return false;
        try {
            std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            JsonVal j = JsonParser::parse(txt);
            if (j.has("eos_token_id")) {
                eos.clear();
                const auto& v = j.at("eos_token_id");
                if (v.type == JsonVal::Array) {
                    for (const auto& e : v.arr) eos.insert((int)e.as_int());
                } else if (v.type == JsonVal::Number) {
                    eos.insert((int)v.as_int());
                }
                return !eos.empty();
            }
        } catch (...) {}
        return false;
    };
    if (!try_file(model_dir + "/generation_config.json")) {
        try_file(model_dir + "/config.json");
    }
    return eos;
}

static xe2::SamplingParams load_model_card_sampling(const std::string& model_dir) {
    xe2::SamplingParams sp;
    std::string path = model_dir + "/generation_config.json";
    std::ifstream ifs(path);
    if (!ifs) { std::fprintf(stderr, "[sampling] Notice: no generation_config.json found; defaulting to greedy unless --temp is set.\n"); return sp; }
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal j = JsonParser::parse(txt); // Fail-closed on malformed JSON
    bool do_sample = j.has("do_sample") ? j.at("do_sample").as_bool() : false; // HF default
    if (do_sample) {
        sp.temperature = j.has("temperature") ? (float)j.at("temperature").as_double() : 1.0f;
        sp.top_p = j.has("top_p") ? (float)j.at("top_p").as_double() : 1.0f;
        sp.top_k = j.has("top_k") ? (int)j.at("top_k").as_int() : 0;
    } else {
        sp.temperature = 0.0f;
    }
    return sp;
}

struct SessionIO {
    TokenCallback on_token = nullptr;
    GenerateStats* stats = nullptr;
    bool quiet = false;
    bool print_tokens = true;
};

static void emit_token_if_cb(const SessionIO& io, int tid, bool& hit_eos, bool is_eos_tok, bool stop_on_eos) {
    if (stop_on_eos && is_eos_tok) {
        hit_eos = true;
        return;
    }
    if (io.on_token) {
        if (!io.on_token(tid)) hit_eos = true;
    }
}

static void fill_stats(const SessionIO& io, int n_prompt, int n_gen,
                       double prefill_ms, double dec_ms, bool hit_eos,
                       int drafted, int accepted) {
    if (!io.stats) return;
    io.stats->prompt_tokens = n_prompt;
    io.stats->completion_tokens = n_gen;
    io.stats->prefill_ms = prefill_ms;
    io.stats->decode_ms = dec_ms;
    io.stats->finish_reason = hit_eos ? "stop" : "length";
    io.stats->spec_drafted = drafted;
    io.stats->spec_accepted = accepted;
}

static int run_gemma4_session(xe2::Gemma4Engine& engine,
                              const std::vector<int>& prompt,
                              int prefill_chunk,
                              int max_tokens,
                              int suffix_k,
                              bool stop_on_eos,
                              const std::set<int>& eos_ids,
                              const xe2::SamplingParams& sp,
                              const std::string& dump_logits_path,
                              const SessionIO& io = {}) {
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    const bool do_sample = (sp.temperature > 0.0f);
    xe2::Sampler sampler(sp.seed);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if (do_sample || !dump_logits_path.empty()) {
        logits_host.resize((size_t)std::max(1, suffix_k + 1) * vocab_size);
    }

    int pos = 0;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    std::vector<int> prefill_out_toks(std::max(prefill_chunk, 16));
    while (pos < n_prompt) {
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        bool need_logits = is_last && (do_sample || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? prefill_out_toks.data() : nullptr,
                             is_last,
                             need_logits ? logits_host.data() : nullptr,
                             false);
        if (is_last) {
            first_tok = do_sample ? sampler.sample_one(logits_host.data(), vocab_size, sp)
                                  : prefill_out_toks[chunk - 1];
        }
        pos += chunk;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab_size, dump_logits_path.c_str());
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    xe2::SuffixDrafter drafter(2, 5);
    drafter.ingest(prompt.data(), prompt.size());
    drafter.ingest(&first_tok, 1);

    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    do_sample ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos);

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k_limit = std::min(suffix_k, remaining - 1);
        k_limit = std::min(k_limit, std::max(0, engine.max_seq_ - pos - 2));
        xe2::DraftTree tree;
        if (k_limit > 0) tree = drafter.propose(k_limit);
        int k = tree.num_draft;
        if (k > 0) {
            std::vector<int> v_toks(1 + k), v_pos(1 + k), next_toks(1 + k);
            v_toks[0] = cur_tok;
            v_pos[0] = pos;
            for (int i = 0; i < k; ++i) {
                v_toks[1 + i] = tree.tokens[1 + i];
                v_pos[1 + i] = pos + 1 + i;
            }
            engine.forward_batch(v_toks.data(), v_pos.data(), 1 + k, next_toks.data(), true, nullptr, false);
            int n_acc = 0;
            int bonus = 0;
            if (!do_sample) {
                for (int i = 0; i < k; ++i) {
                    if (next_toks[i] == tree.tokens[1 + i]) ++n_acc;
                    else break;
                }
                bonus = next_toks[n_acc];
            } else if (sp.top_k > 0 && sp.top_k <= 64) {
                float tk_v[8 * 64];
                int   tk_i[8 * 64];
                engine.read_topk_logits(1 + k, sp.top_k, tk_v, tk_i);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    int repl = 0;
                    if (sampler.verify_draft_token_topk(tk_v + (size_t)i * sp.top_k, tk_i + (size_t)i * sp.top_k,
                                                        sp.top_k, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_from_topk(tk_v + (size_t)k * sp.top_k, tk_i + (size_t)k * sp.top_k, sp.top_k, sp);
                }
            } else {
                engine.read_all_logits(logits_host.data(), 1 + k);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    const float* row = logits_host.data() + (size_t)i * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token(row, vocab_size, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
                }
            }
            decode_steps += 1;
            total_drafted += k;
            total_accepted += n_acc;
            for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
                int t = tree.tokens[1 + i];
                gen.push_back(t);
                drafter.ingest(&t, 1);
                emit_token_if_cb(io, t, hit_eos, is_eos(t), stop_on_eos);
                if (hit_eos) break;
            }
            if (!hit_eos && (int)gen.size() < max_tokens) {
                gen.push_back(bonus);
                drafter.ingest(&bonus, 1);
                emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
            }
            pos += 1 + n_acc;
            cur_tok = bonus;
        } else {
            int next_tok = 0;
            bool gpu_tk = do_sample && (sp.top_k > 0 && sp.top_k <= 64);
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                 (do_sample && !gpu_tk) ? logits_host.data() : nullptr, false);
            if (gpu_tk) {
                float tk_v[64];
                int   tk_i[64];
                engine.read_topk_logits(1, sp.top_k, tk_v, tk_i);
                next_tok = sampler.sample_from_topk(tk_v, tk_i, sp.top_k, sp);
            } else if (do_sample) {
                next_tok = sampler.sample_one(logits_host.data(), vocab_size, sp);
            }
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            drafter.ingest(&next_tok, 1);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos);
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [suffix-draft: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f]",
                        total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps));
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

static int run_llama_session(xe2::LlamaDenseEngine& engine,
                             const std::vector<int>& prompt,
                             int prefill_chunk,
                             int max_tokens,
                             int suffix_k,
                             bool stop_on_eos,
                             const std::set<int>& eos_ids,
                             const xe2::SamplingParams& sp,
                             const std::string& dump_logits_path,
                             const SessionIO& io = {}) {
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    const bool do_sample = (sp.temperature > 0.0f);
    xe2::Sampler sampler(sp.seed);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if (do_sample || !dump_logits_path.empty()) {
        logits_host.resize((size_t)std::max(1, suffix_k + 1) * vocab_size);
    }

    int pos = 0;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    std::vector<int> prefill_out_toks(std::max(prefill_chunk, 16));
    while (pos < n_prompt) {
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        bool need_logits = is_last && (do_sample || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? prefill_out_toks.data() : nullptr,
                             is_last,
                             need_logits ? logits_host.data() : nullptr);
        if (is_last) {
            first_tok = do_sample ? sampler.sample_one(logits_host.data(), vocab_size, sp)
                                  : prefill_out_toks[chunk - 1];
        }
        pos += chunk;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab_size, dump_logits_path.c_str());
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    xe2::SuffixDrafter drafter(2, 5);
    drafter.ingest(prompt.data(), prompt.size());
    drafter.ingest(&first_tok, 1);

    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    do_sample ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos);

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k_limit = std::min(suffix_k, remaining - 1);
        k_limit = std::min(k_limit, std::max(0, engine.max_seq_ - pos - 2));
        xe2::DraftTree tree;
        if (k_limit > 0) tree = drafter.propose(k_limit);
        int k = tree.num_draft;
        if (k > 0) {
            std::vector<int> v_toks(1 + k), v_pos(1 + k), next_toks(1 + k);
            v_toks[0] = cur_tok;
            v_pos[0] = pos;
            for (int i = 0; i < k; ++i) {
                v_toks[1 + i] = tree.tokens[1 + i];
                v_pos[1 + i] = pos + 1 + i;
            }
            engine.forward_batch(v_toks.data(), v_pos.data(), 1 + k, next_toks.data(), true, nullptr);
            int n_acc = 0;
            int bonus = 0;
            if (!do_sample) {
                for (int i = 0; i < k; ++i) {
                    if (next_toks[i] == tree.tokens[1 + i]) ++n_acc;
                    else break;
                }
                bonus = next_toks[n_acc];
            } else if (sp.top_k > 0 && sp.top_k <= 64) {
                float tk_v[8 * 64];
                int   tk_i[8 * 64];
                engine.read_topk_logits(1 + k, sp.top_k, tk_v, tk_i);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    int repl = 0;
                    if (sampler.verify_draft_token_topk(tk_v + (size_t)i * sp.top_k, tk_i + (size_t)i * sp.top_k,
                                                        sp.top_k, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_from_topk(tk_v + (size_t)k * sp.top_k, tk_i + (size_t)k * sp.top_k, sp.top_k, sp);
                }
            } else {
                engine.read_all_logits(logits_host.data(), 1 + k);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    const float* row = logits_host.data() + (size_t)i * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token(row, vocab_size, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
                }
            }
            decode_steps += 1;
            total_drafted += k;
            total_accepted += n_acc;
            for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
                int t = tree.tokens[1 + i];
                gen.push_back(t);
                drafter.ingest(&t, 1);
                emit_token_if_cb(io, t, hit_eos, is_eos(t), stop_on_eos);
                if (hit_eos) break;
            }
            if (!hit_eos && (int)gen.size() < max_tokens) {
                gen.push_back(bonus);
                drafter.ingest(&bonus, 1);
                emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
            }
            pos += 1 + n_acc;
            cur_tok = bonus;
        } else {
            int next_tok = 0;
            bool gpu_tk = do_sample && (sp.top_k > 0 && sp.top_k <= 64);
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                 (do_sample && !gpu_tk) ? logits_host.data() : nullptr);
            if (gpu_tk) {
                float tk_v[64];
                int   tk_i[64];
                engine.read_topk_logits(1, sp.top_k, tk_v, tk_i);
                next_tok = sampler.sample_from_topk(tk_v, tk_i, sp.top_k, sp);
            } else if (do_sample) {
                next_tok = sampler.sample_one(logits_host.data(), vocab_size, sp);
            }
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            drafter.ingest(&next_tok, 1);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos);
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [suffix-draft: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f]",
                        total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps));
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

static int run_qwen3_hybrid_session(xe2::Qwen3HybridEngine& engine,
                                    const std::vector<int>& prompt,
                                    int prefill_chunk,
                                    int max_tokens,
                                    int suffix_k,
                                    bool stop_on_eos,
                                    const std::set<int>& eos_ids,
                                    const xe2::SamplingParams& sp,
                                    const std::string& dump_logits_path,
                                    const SessionIO& io = {}) {
    engine.reset_state();
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    const bool do_sample = (sp.temperature > 0.0f);
    xe2::Sampler sampler(sp.seed);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if (do_sample || !dump_logits_path.empty()) {
        logits_host.resize((size_t)std::max(1, suffix_k + 1) * vocab_size);
    }

    int pos = 0;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    std::vector<int> prefill_out_toks(std::max(prefill_chunk, 16));
    while (pos < n_prompt) {
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        bool need_logits = is_last && (do_sample || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? prefill_out_toks.data() : nullptr,
                             is_last,
                             need_logits ? logits_host.data() : nullptr,
                             false);
        if (is_last) {
            first_tok = do_sample ? sampler.sample_one(logits_host.data(), vocab_size, sp)
                                  : prefill_out_toks[chunk - 1];
        }
        pos += chunk;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab_size, dump_logits_path.c_str());
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    xe2::SuffixDrafter drafter(2, 5);
    drafter.ingest(prompt.data(), prompt.size());
    drafter.ingest(&first_tok, 1);

    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    do_sample ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos);

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k_limit = std::min(suffix_k, remaining - 1);
        k_limit = std::min(k_limit, std::max(0, engine.max_seq_ - pos - 2));
        xe2::DraftTree tree;
        if (k_limit > 0) tree = drafter.propose(k_limit);
        int k = tree.num_draft;
        if (k > 0) {
            std::vector<int> v_toks(1 + k), v_pos(1 + k), next_toks(1 + k);
            v_toks[0] = cur_tok;
            v_pos[0] = pos;
            for (int i = 0; i < k; ++i) {
                v_toks[1 + i] = tree.tokens[1 + i];
                v_pos[1 + i] = pos + 1 + i;
            }
            engine.forward_batch(v_toks.data(), v_pos.data(), 1 + k, next_toks.data(), true, nullptr, true);
            int n_acc = 0;
            int bonus = 0;
            if (!do_sample) {
                for (int i = 0; i < k; ++i) {
                    if (next_toks[i] == tree.tokens[1 + i]) ++n_acc;
                    else break;
                }
                bonus = next_toks[n_acc];
            } else if (sp.top_k > 0 && sp.top_k <= 64) {
                float tk_v[8 * 64];
                int   tk_i[8 * 64];
                engine.read_topk_logits(1 + k, sp.top_k, tk_v, tk_i);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    int repl = 0;
                    if (sampler.verify_draft_token_topk(tk_v + (size_t)i * sp.top_k, tk_i + (size_t)i * sp.top_k,
                                                        sp.top_k, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_from_topk(tk_v + (size_t)k * sp.top_k, tk_i + (size_t)k * sp.top_k, sp.top_k, sp);
                }
            } else {
                engine.read_all_logits(logits_host.data(), 1 + k);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    const float* row = logits_host.data() + (size_t)i * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token(row, vocab_size, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
                }
            }
            engine.commit_gdn_state(pos, 1 + n_acc);

            decode_steps += 1;
            total_drafted += k;
            total_accepted += n_acc;
            for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
                int t = tree.tokens[1 + i];
                gen.push_back(t);
                drafter.ingest(&t, 1);
                emit_token_if_cb(io, t, hit_eos, is_eos(t), stop_on_eos);
                if (hit_eos) break;
            }
            if (!hit_eos && (int)gen.size() < max_tokens) {
                gen.push_back(bonus);
                drafter.ingest(&bonus, 1);
                emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
            }
            pos += 1 + n_acc;
            cur_tok = bonus;
        } else {
            int next_tok = 0;
            bool gpu_tk = do_sample && (sp.top_k > 0 && sp.top_k <= 64);
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                 (do_sample && !gpu_tk) ? logits_host.data() : nullptr, false);
            if (gpu_tk) {
                float tk_v[64];
                int   tk_i[64];
                engine.read_topk_logits(1, sp.top_k, tk_v, tk_i);
                next_tok = sampler.sample_from_topk(tk_v, tk_i, sp.top_k, sp);
            } else if (do_sample) {
                next_tok = sampler.sample_one(logits_host.data(), vocab_size, sp);
            }
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            drafter.ingest(&next_tok, 1);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos);
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [suffix-draft: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f]",
                        total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps));
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}


static int run_qwen3_dflash2_session(xe2::Qwen3HybridEngine& engine,
                                     xe2::Qwen3DFlash2Drafter& dflash2,
                                     const std::vector<int>& prompt,
                                     int prefill_chunk,
                                     int max_tokens,
                                     int draft_k,
                                     bool stop_on_eos,
                                     const std::set<int>& eos_ids,
                                     const xe2::SamplingParams& sp,
                                     const std::string& dump_logits_path,
                                     const SessionIO& io = {}) {
    engine.reset_state();
    dflash2.reset_state();
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    const bool do_sample = (sp.temperature > 0.0f);
    const bool use_gpu_topk = do_sample && (sp.top_k > 0 && sp.top_k <= 64);
    const int top_k_df = dflash2.cfg_.selector_top_k;
    xe2::Sampler sampler(sp.seed);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if ((do_sample && !use_gpu_topk) || !dump_logits_path.empty()) {
        logits_host.resize((size_t)(1 + draft_k) * vocab_size);
    }
    std::vector<float> tk_val(8ULL * 64);
    std::vector<int>   tk_idx(8ULL * 64);

    int pos = 0;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    int ingest_start = std::max(0, n_prompt - dflash2.cfg_.sliding_window);
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));

    while (pos < n_prompt) {
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        std::vector<int> out_toks(chunk, 0);
        bool need_full_logits = is_last && ((do_sample && !use_gpu_topk) || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? out_toks.data() : nullptr, is_last,
                             need_full_logits ? logits_host.data() : nullptr,
                             false);
        if (pos + chunk > ingest_start) {
            dflash2.ingest_context(pos, chunk);
        }
        if (is_last) {
            if (!do_sample) {
                first_tok = out_toks[chunk - 1];
            } else if (use_gpu_topk) {
                engine.read_topk_logits(1, sp.top_k, tk_val.data(), tk_idx.data());
                first_tok = sampler.sample_from_topk(tk_val.data(), tk_idx.data(), sp.top_k, sp);
            } else {
                first_tok = sampler.sample_one(logits_host.data(), vocab_size, sp);
            }
        }
        pos += chunk;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    do_sample ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    double draft_ms = 0.0, verify_ms = 0.0, sample_ms = 0.0, commit_ms = 0.0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos);

    int draft_toks[8];
    int verify_toks[8];
    int verify_pos[8];
    int next_toks[8];
    std::vector<int>   q_ids(8ULL * top_k_df);
    std::vector<float> q_probs(8ULL * top_k_df);

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k = std::min(draft_k, std::min(dflash2.cfg_.block_size - 1, remaining - 1));
        if (pos + 1 + k >= engine.max_seq_) {
            k = std::max(0, engine.max_seq_ - pos - 2);
        }

        if (k <= 0) {
            auto tv0 = std::chrono::steady_clock::now();
            int next_tok = 0;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                 (do_sample && !use_gpu_topk) ? logits_host.data() : nullptr, false);
            auto tv1 = std::chrono::steady_clock::now();
            verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();
            if (do_sample) {
                if (use_gpu_topk) {
                    engine.read_topk_logits(1, sp.top_k, tk_val.data(), tk_idx.data());
                    next_tok = sampler.sample_from_topk(tk_val.data(), tk_idx.data(), sp.top_k, sp);
                } else {
                    next_tok = sampler.sample_one(logits_host.data(), vocab_size, sp);
                }
            }
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos);
            continue;
        }

        auto td0 = std::chrono::steady_clock::now();
        dflash2.propose(cur_tok, pos, k, sp, sampler, draft_toks,
                        do_sample ? q_ids.data() : nullptr,
                        do_sample ? q_probs.data() : nullptr);
        auto td1 = std::chrono::steady_clock::now();
        draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

        verify_toks[0] = cur_tok;
        verify_pos[0] = pos;
        for (int i = 0; i < k; ++i) {
            verify_toks[1 + i] = draft_toks[i];
            verify_pos[1 + i] = pos + 1 + i;
        }

        auto tv0 = std::chrono::steady_clock::now();
        engine.forward_batch(verify_toks, verify_pos, 1 + k, next_toks, true, nullptr, true);
        auto tv1 = std::chrono::steady_clock::now();
        verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();

        int n_acc = 0;
        int bonus = 0;
        if (!do_sample) {
            for (int i = 0; i < k; ++i) {
                if (next_toks[i] == draft_toks[i]) ++n_acc;
                else break;
            }
            bonus = next_toks[n_acc];
        } else {
            auto ts0 = std::chrono::steady_clock::now();
            bool rejected = false;
            if (use_gpu_topk) {
                engine.read_topk_logits(1 + k, sp.top_k, tk_val.data(), tk_idx.data());
                for (int i = 0; i < k; ++i) {
                    int repl = 0;
                    if (sampler.verify_draft_token_dist_topk(
                            tk_val.data() + i * sp.top_k, tk_idx.data() + i * sp.top_k, sp.top_k,
                            draft_toks[i],
                            q_ids.data() + i * top_k_df, q_probs.data() + i * top_k_df, top_k_df,
                            sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_from_topk(
                        tk_val.data() + k * sp.top_k, tk_idx.data() + k * sp.top_k, sp.top_k, sp);
                }
            } else {
                engine.read_all_logits(logits_host.data(), 1 + k);
                for (int i = 0; i < k; ++i) {
                    const float* row = logits_host.data() + (size_t)i * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token_dist(
                            row, vocab_size, draft_toks[i],
                            q_ids.data() + i * top_k_df, q_probs.data() + i * top_k_df, top_k_df,
                            sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
                }
            }
            auto ts1 = std::chrono::steady_clock::now();
            sample_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        }

        decode_steps += 1;
        total_drafted += k;
        total_accepted += n_acc;

        int n_commit = n_acc + 1;
        auto tc0 = std::chrono::steady_clock::now();
        engine.commit_gdn_state(pos, n_commit);
        dflash2.ingest_context(pos, n_commit);
        auto tc1 = std::chrono::steady_clock::now();
        commit_ms += std::chrono::duration<double, std::milli>(tc1 - tc0).count();

        for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
            gen.push_back(draft_toks[i]);
            emit_token_if_cb(io, draft_toks[i], hit_eos, is_eos(draft_toks[i]), stop_on_eos);
            if (hit_eos) break;
        }
        if (!hit_eos && (int)gen.size() < max_tokens) {
            gen.push_back(bonus);
            emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
        }
        pos += n_commit;
        cur_tok = bonus;
    }

    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [dflash2-K%d: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f | draft=%.2fms verify=%.2fms sample=%.2fms commit=%.2fms]",
                        draft_k, total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps),
                        draft_ms / std::max(1, decode_steps),
                        verify_ms / std::max(1, decode_steps),
                        sample_ms / std::max(1, decode_steps),
                        commit_ms / std::max(1, decode_steps));
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

static int run_inkling2_session(xe2::Inkling2Engine& engine,
                                const std::vector<int>& prompt,
                                int prefill_chunk,
                                int max_tokens,
                                int suffix_k,
                                bool stop_on_eos,
                                const std::set<int>& eos_ids,
                                const xe2::SamplingParams& sp,
                                const std::string& dump_logits_path,
                                const SessionIO& io = {}) {
    engine.reset_state();
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.unpadded_vocab_size;
    const bool do_sample = (sp.temperature > 0.0f);
    xe2::Sampler sampler(sp.seed);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if (do_sample || !dump_logits_path.empty()) {
        logits_host.resize((size_t)std::max(1, suffix_k + 1) * vocab_size);
    }

    int pos = 0;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    while (pos < n_prompt) {
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        int out_tok = 0;
        bool need_logits = is_last && (do_sample || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? &out_tok : nullptr, false,
                             need_logits ? logits_host.data() : nullptr,
                             false, false);
        if (is_last) {
            first_tok = do_sample ? sampler.sample_one(logits_host.data(), vocab_size, sp) : out_tok;
        }
        pos += chunk;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab_size, dump_logits_path.c_str());
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    xe2::SuffixDrafter drafter(2, 5);
    drafter.ingest(prompt.data(), prompt.size());
    drafter.ingest(&first_tok, 1);

    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    do_sample ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos);

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k_limit = std::min(suffix_k, remaining - 1);
        k_limit = std::min(k_limit, std::max(0, engine.max_seq_ - pos - 2));
        xe2::DraftTree tree;
        if (k_limit > 0) tree = drafter.propose(k_limit);
        int k = tree.num_draft;
        if (k > 0) {
            std::vector<int> v_toks(1 + k), v_pos(1 + k), next_toks(1 + k);
            v_toks[0] = cur_tok;
            v_pos[0] = pos;
            for (int i = 0; i < k; ++i) {
                v_toks[1 + i] = tree.tokens[1 + i];
                v_pos[1 + i] = pos + 1 + i;
            }
            engine.forward_batch(v_toks.data(), v_pos.data(), 1 + k, next_toks.data(), true, nullptr, true, false);
            int n_acc = 0;
            int bonus = 0;
            if (!do_sample) {
                for (int i = 0; i < k; ++i) {
                    if (next_toks[i] == tree.tokens[1 + i]) ++n_acc;
                    else break;
                }
                bonus = next_toks[n_acc];
            } else {
                engine.read_all_logits(logits_host.data(), 1 + k);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    const float* row = logits_host.data() + (size_t)i * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token(row, vocab_size, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
                }
            }
            decode_steps += 1;
            total_drafted += k;
            total_accepted += n_acc;
            for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
                int t = tree.tokens[1 + i];
                gen.push_back(t);
                drafter.ingest(&t, 1);
                emit_token_if_cb(io, t, hit_eos, is_eos(t), stop_on_eos);
                if (hit_eos) break;
            }
            if (!hit_eos && (int)gen.size() < max_tokens) {
                gen.push_back(bonus);
                drafter.ingest(&bonus, 1);
                emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
            }
            pos += 1 + n_acc;
            cur_tok = bonus;
        } else {
            int next_tok = 0;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, false,
                                 do_sample ? logits_host.data() : nullptr, false, false);
            if (do_sample) next_tok = sampler.sample_one(logits_host.data(), vocab_size, sp);
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            drafter.ingest(&next_tok, 1);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos);
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [suffix-draft: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f]",
                        total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps));
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

static int run_inkling2_dspark_session(xe2::Inkling2Engine& engine,
                                       xe2::Inkling2DSparkDrafter& dspark,
                                       const std::vector<int>& prompt,
                                       int prefill_chunk,
                                       int max_tokens,
                                       int dspark_k,
                                       bool stop_on_eos,
                                       const std::set<int>& eos_ids,
                                       const xe2::SamplingParams& sp,
                                       const std::string& dump_logits_path,
                                       const SessionIO& io = {}) {
    engine.reset_state();
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.unpadded_vocab_size;
    const bool do_sample = (sp.temperature > 0.0f);
    xe2::Sampler sampler(sp.seed);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if (do_sample || !dump_logits_path.empty()) {
        logits_host.resize((size_t)(1 + dspark_k) * vocab_size);
    }

    int pos = 0;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    while (pos < n_prompt) {
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        int out_tok = 0;
        bool need_logits = is_last && (do_sample || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? &out_tok : nullptr, false,
                             need_logits ? logits_host.data() : nullptr,
                             false, true);
        dspark.ingest_taps(chunk, pos);
        if (is_last) {
            first_tok = do_sample ? sampler.sample_one(logits_host.data(), vocab_size, sp) : out_tok;
        }
        pos += chunk;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab_size, dump_logits_path.c_str());
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    do_sample ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    double draft_ms = 0.0, verify_ms = 0.0, sample_ms = 0.0, ingest_ms = 0.0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos);

    int draft_toks[8];
    int verify_toks[8];
    int verify_pos[8];
    int next_toks[8];

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k = std::min(dspark_k, std::min(7, remaining - 1));
        if (pos + 1 + k >= engine.max_seq_) {
            k = std::max(0, engine.max_seq_ - pos - 2);
        }

        if (k <= 0) {
            auto tv0 = std::chrono::steady_clock::now();
            int next_tok = 0;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, false,
                                 do_sample ? logits_host.data() : nullptr, false, false);
            auto tv1 = std::chrono::steady_clock::now();
            verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();
            if (do_sample) next_tok = sampler.sample_one(logits_host.data(), vocab_size, sp);
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos);
            continue;
        }

        std::vector<int>   q_ids[8];
        std::vector<float> q_probs[8];
        auto td0 = std::chrono::steady_clock::now();
        if (!do_sample) {
            dspark.propose(cur_tok, pos, k, draft_toks);
        } else {
            dspark.propose_sampled(cur_tok, pos, k, sp, sampler, draft_toks, q_ids, q_probs);
        }
        auto td1 = std::chrono::steady_clock::now();
        draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

        verify_toks[0] = cur_tok;
        verify_pos[0] = pos;
        for (int i = 0; i < k; ++i) {
            verify_toks[1 + i] = draft_toks[i];
            verify_pos[1 + i] = pos + 1 + i;
        }

        auto tv0 = std::chrono::steady_clock::now();
        engine.forward_batch(verify_toks, verify_pos, 1 + k, next_toks, true, nullptr, true, true);
        auto tv1 = std::chrono::steady_clock::now();
        verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();

        int n_acc = 0;
        int bonus = 0;
        if (!do_sample) {
            for (int i = 0; i < k; ++i) {
                if (next_toks[i] == draft_toks[i]) ++n_acc;
                else break;
            }
            bonus = next_toks[n_acc];
        } else {
            auto ts0 = std::chrono::steady_clock::now();
            engine.read_all_logits(logits_host.data(), 1 + k);
            bool rejected = false;
            for (int i = 0; i < k; ++i) {
                const float* row = logits_host.data() + (size_t)i * vocab_size;
                int repl = 0;
                if (sampler.verify_draft_token_dist(row, vocab_size, draft_toks[i],
                                                    q_ids[i].data(), q_probs[i].data(), (int)q_ids[i].size(),
                                                    sp, repl)) {
                    ++n_acc;
                } else {
                    bonus = repl;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
            }
            auto ts1 = std::chrono::steady_clock::now();
            sample_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        }
        decode_steps += 1;
        total_drafted += k;
        total_accepted += n_acc;

        for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
            gen.push_back(draft_toks[i]);
            emit_token_if_cb(io, draft_toks[i], hit_eos, is_eos(draft_toks[i]), stop_on_eos);
            if (hit_eos) break;
        }
        if (!hit_eos && (int)gen.size() < max_tokens) {
            gen.push_back(bonus);
            emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
        }

        if (!hit_eos && (int)gen.size() < max_tokens) {
            auto ti0 = std::chrono::steady_clock::now();
            dspark.ingest_taps(1 + n_acc, pos);
            auto ti1 = std::chrono::steady_clock::now();
            ingest_ms += std::chrono::duration<double, std::milli>(ti1 - ti0).count();
        }
        pos += 1 + n_acc;
        cur_tok = bonus;
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [dspark-K%d: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f | draft=%.2fms verify=%.2fms sample=%.2fms ingest=%.2fms]",
                        dspark_k, total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps),
                        draft_ms / std::max(1, decode_steps),
                        verify_ms / std::max(1, decode_steps),
                        sample_ms / std::max(1, decode_steps),
                        ingest_ms / std::max(1, decode_steps));
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

static void print_usage() {
    std::fprintf(stderr,
        "xe-serve 0.2.0 — Native Intel Xe2 Level-Zero Inference Engine\n\n"
        "Usage:\n"
        "  xe-serve --list-devices\n"
        "  xe-serve [serve] --model <dir> [--serve] [--host 127.0.0.1] [--port 8000] [--served-model-name <id>]\n"
        "           [--kernels <dir>] [--device 0] [--max-seq 32768] [--kv-dtype bf16|bf16-shared|int8-shared]\n"
        "           [--dflash2 <drafter_dir> [--dflash2-lmhead <c_int4.safetensors>] [--draft-k 1..7]]\n"
        "           [--dspark 1..7] [--suffix-draft 1..7] [--prefill-chunk 64|128] [--no-think]\n"
        "           [--chat <text> [--system <text>] | --prompt <text> | --prompt-ids <csv> | --prompt-file <path>]\n"
        "           [--max-tokens 128] [--greedy | --temp T --top-p P --top-k K --seed S]\n"
        "           [--cors-origin <origin>] [--force-spirv] [--stop-on-eos] [--version]\n\n"
        "Supported models (fail-closed DNR-014):\n"
        "  - Qwen3.5 / Qwen3.8 Hybrid (XeBit4, XeBit3.6m, XeBit3) + optional --dflash2\n"
        "  - Inkling-2-Mini (native NVFP4 / MXFP8) + built-in --dspark 1..7\n"
        "  - Gemma-4-26B-A4B (XeBit4) + optional --suffix-draft 1..7\n"
        "  - Nanbeige4.3-33B / Llama dense (XeBit4) + optional --suffix-draft 1..7\n");
}

static int run_main(int argc, char** argv) {
    std::string model_dir;
    std::string kernel_dir;
    std::string kv_dtype_str = "bf16";
    std::string prompt_csv;
    std::string prompt_file;
    std::string prompt_text;
    std::string chat_text;
    std::string system_text;
    std::string dump_logits_path;
    std::string dflash2_dir;
    std::string dflash2_lmhead_path;
    std::string served_model_name;
    std::string host = "127.0.0.1";
    std::string cors_origin;
    bool explicit_kernels = false;
    int port = 8000;
    int device_idx = 0;
    int max_seq = 32768;
    int max_tokens = 128;
    int suffix_k = 0;
    int dspark_k = 0;
    int draft_k = 7;
    bool set_draft_k = false;
    int bench_depth = 0;
    int prefill_chunk = 0;
    bool serve_mode = false;
    bool no_graph = false;
    bool verify_w4a8 = false;
    bool dpas_m1 = false;
    bool force_spirv = false;
    bool stop_on_eos = false;
    bool force_greedy = false;
    bool enable_thinking = true;
    bool set_temp = false, set_top_p = false, set_top_k = false;
    float cli_temp = 0.0f, cli_top_p = 1.0f;
    int cli_top_k = 0;
    uint64_t seed = 42;

    auto parse_int = [](const std::string& flag, const std::string& s) -> int {
        size_t idx = 0;
        int v = std::stoi(s, &idx);
        if (idx != s.size()) throw std::runtime_error("Invalid integer for " + flag + ": " + s);
        return v;
    };
    auto parse_u64 = [](const std::string& flag, const std::string& s) -> uint64_t {
        size_t idx = 0;
        uint64_t v = std::stoull(s, &idx);
        if (idx != s.size()) throw std::runtime_error("Invalid unsigned integer for " + flag + ": " + s);
        return v;
    };
    auto parse_f32 = [](const std::string& flag, const std::string& s) -> float {
        size_t idx = 0;
        float v = std::stof(s, &idx);
        if (idx != s.size()) throw std::runtime_error("Invalid float for " + flag + ": " + s);
        return v;
    };
    auto next_val = [&](const std::string& flag, int& i) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
        return argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--version" || a == "-V") { std::printf("xe-serve 0.2.0\n"); return 0; }
        else if (a == "--list-devices") { xe2::L0Runtime::list_devices(); return 0; }
        else if (a == "--cors-origin") cors_origin = next_val(a, i);
        else if (a == "serve" && i == 1) serve_mode = true;
        else if (a == "--serve") serve_mode = true;
        else if (a == "--host") host = next_val(a, i);
        else if (a == "--port") port = parse_int(a, next_val(a, i));
        else if (a == "--served-model-name") served_model_name = next_val(a, i);
        else if (a == "--model") model_dir = next_val(a, i);
        else if (a == "--kernels") { kernel_dir = next_val(a, i); explicit_kernels = true; }
        else if (a == "--device") device_idx = parse_int(a, next_val(a, i));
        else if (a == "--max-seq") max_seq = parse_int(a, next_val(a, i));
        else if (a == "--max-tokens") max_tokens = parse_int(a, next_val(a, i));
        else if (a == "--suffix-draft") suffix_k = parse_int(a, next_val(a, i));
        else if (a == "--dspark") dspark_k = parse_int(a, next_val(a, i));
        else if (a == "--dflash2") dflash2_dir = next_val(a, i);
        else if (a == "--dflash2-lmhead") dflash2_lmhead_path = next_val(a, i);
        else if (a == "--draft-k") { draft_k = parse_int(a, next_val(a, i)); set_draft_k = true; }
        else if (a == "--verify-w4a8") verify_w4a8 = true;
        else if (a == "--dpas-m1") dpas_m1 = true;
        else if (a == "--bench-depth") bench_depth = parse_int(a, next_val(a, i));
        else if (a == "--prefill-chunk") prefill_chunk = parse_int(a, next_val(a, i));
        else if (a == "--kv-dtype") kv_dtype_str = next_val(a, i);
        else if (a == "--prompt-ids") prompt_csv = next_val(a, i);
        else if (a == "--prompt-file") prompt_file = next_val(a, i);
        else if (a == "--prompt") prompt_text = next_val(a, i);
        else if (a == "--chat") { chat_text = next_val(a, i); if (chat_text.rfind("--", 0) == 0) throw std::runtime_error("--chat expects a prompt string, got flag '" + chat_text + "'. Put flags like --no-think before --chat."); }
        else if (a == "--system") system_text = next_val(a, i);
        else if (a == "--no-think") enable_thinking = false;
        else if (a == "--dump-logits") dump_logits_path = next_val(a, i);
        else if (a == "--temp") { cli_temp = parse_f32(a, next_val(a, i)); set_temp = true; }
        else if (a == "--top-p") { cli_top_p = parse_f32(a, next_val(a, i)); set_top_p = true; }
        else if (a == "--top-k") { cli_top_k = parse_int(a, next_val(a, i)); set_top_k = true; }
        else if (a == "--seed") seed = parse_u64(a, next_val(a, i));
        else if (a == "--greedy") force_greedy = true;
        else if (a == "--no-graph") no_graph = true;
        else if (a == "--force-spirv") force_spirv = true;
        else if (a == "--stop-on-eos") stop_on_eos = true;
        else throw std::runtime_error("Unknown CLI flag: " + a);
    }

    if (device_idx < 0) throw std::runtime_error("--device must be >= 0");
    if (max_seq <= 0) throw std::runtime_error("--max-seq must be > 0");
    if (max_tokens <= 0) throw std::runtime_error("--max-tokens must be > 0");
    if (port <= 0 || port > 65535) throw std::runtime_error("--port must be in 1..65535");
    if (suffix_k < 0) throw std::runtime_error("--suffix-draft must be >= 0");
    if (dspark_k < 0) throw std::runtime_error("--dspark must be >= 0");
    if (bench_depth < 0) throw std::runtime_error("--bench-depth must be >= 0");
    if (prefill_chunk < 0 || prefill_chunk > 128) throw std::runtime_error("--prefill-chunk must be in 0..128 (0 = auto)");
    if (model_dir.empty()) { print_usage(); return 1; }

    kernel_dir = resolve_kernel_dir(kernel_dir, explicit_kernels);
    std::string model_type = detect_model_type(model_dir);

    if (model_type == "inkling2_loop" && suffix_k > 13) {
        std::fprintf(stderr, "Inkling-2-Mini supports --suffix-draft <= 13 (got %d)\n", suffix_k);
        return 1;
    }
    if (model_type == "inkling2_loop" && dspark_k > 7) {
        std::fprintf(stderr, "Inkling-2-Mini DSpark supports --dspark 1..7 (got %d)\n", dspark_k);
        return 1;
    }
    if (model_type != "qwen3_5" && model_type != "qwen3_5_text" && !dflash2_dir.empty()) {
        std::fprintf(stderr, "Error: --dflash2 is currently supported on Qwen3.5/Qwen3.8 hybrid models (got model_type=%s)\n", model_type.c_str());
        return 1;
    }
    if (model_type != "inkling2_loop" && dspark_k > 0) {
        std::fprintf(stderr, "Error: --dspark is only supported on Inkling-2-Mini (got model_type=%s)\n", model_type.c_str());
        return 1;
    }
    if (model_type != "inkling2_loop" && suffix_k > 7) {
        std::fprintf(stderr, "Model supports --suffix-draft <= 7 (got %d)\n", suffix_k);
        return 1;
    }
    if (!dflash2_lmhead_path.empty() && dflash2_dir.empty()) {
        std::fprintf(stderr, "Error: --dflash2-lmhead requires --dflash2 <drafter_dir>\n");
        return 1;
    }
    if (set_draft_k && dflash2_dir.empty()) {
        std::fprintf(stderr, "Error: --draft-k requires --dflash2 <drafter_dir>\n");
        return 1;
    }
    if (!dflash2_dir.empty() && suffix_k > 0) {
        std::fprintf(stderr, "Error: --dflash2 and --suffix-draft cannot be combined\n");
        return 1;
    }
    if (dspark_k > 0 && suffix_k > 0) {
        std::fprintf(stderr, "Error: --dspark and --suffix-draft cannot be combined\n");
        return 1;
    }
    if (draft_k < 1 || draft_k > 7) {
        std::fprintf(stderr, "Error: --draft-k must be in 1..7 (got %d)\n", draft_k);
        return 1;
    }
    if (!dflash2_dir.empty()) {
        if (!fs::is_directory(dflash2_dir) || !fs::is_regular_file(fs::path(dflash2_dir) / "config.json")) {
            std::fprintf(stderr, "Error: --dflash2 directory does not exist or is missing config.json: %s\n", dflash2_dir.c_str());
            return 1;
        }
    }
    if (!dflash2_lmhead_path.empty() && !fs::is_regular_file(dflash2_lmhead_path)) {
        std::fprintf(stderr, "Error: --dflash2-lmhead file does not exist: %s\n", dflash2_lmhead_path.c_str());
        return 1;
    }
    if (serve_mode && (!chat_text.empty() || !prompt_text.empty() || !prompt_csv.empty() || !prompt_file.empty())) {
        std::fprintf(stderr, "Error: --serve / serve cannot be combined with CLI prompt flags (--chat, --prompt, --prompt-ids, --prompt-file)\n");
        return 1;
    }

    // Load native C++ tokenizer when needed (--serve, --chat, or --prompt)
    Tokenizer tok;
    const bool text_mode = !chat_text.empty() || !prompt_text.empty();
    if (serve_mode || text_mode) {
        auto tt0 = std::chrono::steady_clock::now();
        if (!tok.load(model_dir)) {
            std::fprintf(stderr, "Error: failed to load %s/tokenizer.json\n", model_dir.c_str());
            return 1;
        }
        auto tt1 = std::chrono::steady_clock::now();
        double tms = std::chrono::duration<double, std::milli>(tt1 - tt0).count();
        std::printf("[tokenizer] Loaded %zu tokens in %.1f ms\n", tok.vocab_size(), tms);
    }

    std::vector<int> prompt;
    if (!serve_mode) {
        if (!chat_text.empty()) {
            std::vector<ChatMessage> msgs;
            if (!system_text.empty()) msgs.push_back({"system", system_text});
            msgs.push_back({"user", chat_text});
            bool default_think = (model_type != "gemma4") ? enable_thinking : false;
            std::string formatted = tok.apply_chat_template(model_type, msgs, true, default_think);
            prompt = tok.encode(formatted, false);
            stop_on_eos = true;
        } else if (!prompt_text.empty()) {
            prompt = tok.encode(prompt_text, false);
        } else {
            if (!prompt_file.empty()) {
                std::ifstream pfs(prompt_file);
                if (!pfs) { std::fprintf(stderr, "Error: cannot open --prompt-file %s\n", prompt_file.c_str()); return 1; }
                prompt_csv.assign((std::istreambuf_iterator<char>(pfs)), std::istreambuf_iterator<char>());
            }
            prompt = prompt_csv.empty() ? std::vector<int>{2, 105, 2364, 107} : parse_csv_ints(prompt_csv);
        }
        if (prompt.empty()) { std::fprintf(stderr, "Error: prompt cannot be empty\n"); return 1; }
        if (bench_depth > 0) {
            std::vector<int> rep;
            rep.reserve(bench_depth);
            for (int i = 0; i < bench_depth; ++i) rep.push_back(prompt[i % prompt.size()]);
            prompt = std::move(rep);
        }
        if ((int)prompt.size() >= max_seq) {
            std::fprintf(stderr, "Error: prompt length %zu >= max_seq %d\n", prompt.size(), max_seq);
            return 1;
        }
    }

    xe2::SamplingParams sp = load_model_card_sampling(model_dir);
    sp.seed = seed;
    if (force_greedy) { sp.temperature = 0.0f; sp.top_p = 1.0f; sp.top_k = 0; }
    else {
        if (set_temp) sp.temperature = cli_temp;
        if (set_top_p) sp.top_p = cli_top_p;
        if (set_top_k) sp.top_k = cli_top_k;
    }
    if (sp.temperature < 0.0f) throw std::runtime_error("--temp must be >= 0");
    if (sp.top_p <= 0.0f || sp.top_p > 1.0f) throw std::runtime_error("--top-p must be in (0, 1]");
    if (sp.top_k < 0) throw std::runtime_error("--top-k must be >= 0");

    auto eos_ids = load_eos_ids(model_dir, model_type);
    xe2::L0Runtime l0(device_idx);
    l0.force_spirv_ = force_spirv;

    // Helper for streaming text CLI output (--chat / --prompt)
    auto make_cli_io = [&](Tokenizer::StreamDecoder*& out_dec) -> SessionIO {
        SessionIO io;
        if (text_mode) {
            io.print_tokens = false;
            out_dec = new Tokenizer::StreamDecoder(tok, /*skip_special=*/true);
            io.on_token = [out_dec](int32_t tid) -> bool {
                std::string s = out_dec->push(tid);
                if (!s.empty()) {
                    std::fwrite(s.data(), 1, s.size(), stdout);
                    std::fflush(stdout);
                }
                return true;
            };
        }
        return io;
    };
    auto finish_cli_io = [&](Tokenizer::StreamDecoder* dec) {
        if (dec) {
            std::string tail = dec->finish();
            if (!tail.empty()) std::fwrite(tail.data(), 1, tail.size(), stdout);
            std::printf("\n");
            std::fflush(stdout);
            delete dec;
        }
    };

    auto make_http_cfg = [&]() -> HttpServerConfig {
        HttpServerConfig hc;
        hc.host = host;
        hc.port = port;
        hc.cors_origin = cors_origin;
        hc.model_id = served_model_name.empty() ? default_model_name(model_dir) : served_model_name;
        hc.model_family = model_type;
        hc.device_name = l0.device_name_;
        hc.vram_gib = (double)l0.alloc_device_bytes_ / (1024.0 * 1024.0 * 1024.0);
        hc.max_seq = max_seq;
        hc.default_sampling = sp;
        hc.default_thinking = (model_type != "gemma4") ? enable_thinking : false;
        return hc;
    };

    if (model_type == "inkling2_loop") {
        if (kv_dtype_str != "bf16") {
            std::fprintf(stderr, "Inkling-2-Mini supports --kv-dtype bf16 only (got %s)\n", kv_dtype_str.c_str());
            return 1;
        }
        int chunk = (prefill_chunk > 0) ? prefill_chunk : 64;
        xe2::Inkling2Engine engine(l0, kernel_dir, model_dir, max_seq);
        if (no_graph) engine.use_graph_replay_ = false;

        if (dspark_k > 0) {
            xe2::Inkling2DSparkDrafter dspark(engine, kernel_dir, model_dir);
            if (serve_mode) {
                return run_openai_http_server(make_http_cfg(), tok, [&](const GenerateRequest& req, TokenCallback cb) {
                    GenerateStats st;
                    SessionIO io{cb, &st, true, false};
                    run_inkling2_dspark_session(engine, dspark, req.prompt_ids, chunk, req.max_tokens,
                                                dspark_k, req.stop_on_eos, eos_ids, req.sampling, "", io);
                    return st;
                });
            }
            Tokenizer::StreamDecoder* dec = nullptr;
            SessionIO io = make_cli_io(dec);
            int rc = run_inkling2_dspark_session(engine, dspark, prompt, chunk, max_tokens,
                                                 dspark_k, stop_on_eos, eos_ids, sp, dump_logits_path, io);
            finish_cli_io(dec);
            return rc;
        }
        if (serve_mode) {
            return run_openai_http_server(make_http_cfg(), tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io{cb, &st, true, false};
                run_inkling2_session(engine, req.prompt_ids, chunk, req.max_tokens,
                                     suffix_k, req.stop_on_eos, eos_ids, req.sampling, "", io);
                return st;
            });
        }
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        int rc = run_inkling2_session(engine, prompt, chunk, max_tokens,
                                      suffix_k, stop_on_eos, eos_ids, sp, dump_logits_path, io);
        finish_cli_io(dec);
        return rc;
    }

    if (model_type == "qwen3_5" || model_type == "qwen3_5_text") {
        if (kv_dtype_str != "bf16") {
            std::fprintf(stderr, "Qwen3Hybrid engine currently supports --kv-dtype bf16 only (got %s)\n", kv_dtype_str.c_str());
            return 1;
        }
        int chunk = (prefill_chunk > 0) ? prefill_chunk : 128;
        xe2::Qwen3HybridEngine engine(l0, kernel_dir, model_dir, max_seq);
        if (no_graph) engine.use_graph_replay_ = false;
        if (verify_w4a8) engine.verify_w4a8_ = true;
        if (dpas_m1) engine.use_dpas_m1_ = true;
        if (!dflash2_dir.empty()) {
            if (draft_k < 1 || draft_k > 7) throw std::runtime_error("--draft-k must be in 1..7");
            xe2::Qwen3DFlash2Drafter dflash2(engine, kernel_dir, dflash2_dir, dflash2_lmhead_path);
            if (serve_mode) {
                return run_openai_http_server(make_http_cfg(), tok, [&](const GenerateRequest& req, TokenCallback cb) {
                    GenerateStats st;
                    SessionIO io{cb, &st, true, false};
                    run_qwen3_dflash2_session(engine, dflash2, req.prompt_ids, chunk, req.max_tokens,
                                              draft_k, req.stop_on_eos, eos_ids, req.sampling, "", io);
                    return st;
                });
            }
            Tokenizer::StreamDecoder* dec = nullptr;
            SessionIO io = make_cli_io(dec);
            int rc = run_qwen3_dflash2_session(engine, dflash2, prompt, chunk, max_tokens,
                                               draft_k, stop_on_eos, eos_ids, sp, dump_logits_path, io);
            finish_cli_io(dec);
            return rc;
        }
        if (serve_mode) {
            return run_openai_http_server(make_http_cfg(), tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io{cb, &st, true, false};
                run_qwen3_hybrid_session(engine, req.prompt_ids, chunk, req.max_tokens,
                                         suffix_k, req.stop_on_eos, eos_ids, req.sampling, "", io);
                return st;
            });
        }
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        int rc = run_qwen3_hybrid_session(engine, prompt, chunk, max_tokens,
                                          suffix_k, stop_on_eos, eos_ids, sp, dump_logits_path, io);
        finish_cli_io(dec);
        return rc;
    }

    if (model_type == "llama" || model_type == "qwen3") {
        if (kv_dtype_str != "bf16") {
            std::fprintf(stderr, "Llama/Qwen dense engine currently supports --kv-dtype bf16 only (got %s)\n", kv_dtype_str.c_str());
            return 1;
        }
        int chunk = (prefill_chunk > 0) ? prefill_chunk : 128;
        xe2::LlamaDenseEngine engine(l0, kernel_dir, model_dir, max_seq);
        if (no_graph) engine.use_graph_replay_ = false;
        if (serve_mode) {
            return run_openai_http_server(make_http_cfg(), tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io{cb, &st, true, false};
                run_llama_session(engine, req.prompt_ids, chunk, req.max_tokens,
                                  suffix_k, req.stop_on_eos, eos_ids, req.sampling, "", io);
                return st;
            });
        }
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        int rc = run_llama_session(engine, prompt, chunk, max_tokens,
                                   suffix_k, stop_on_eos, eos_ids, sp, dump_logits_path, io);
        finish_cli_io(dec);
        return rc;
    }

    if (model_type != "gemma4" && model_type != "gemma4_text") {
        throw std::runtime_error(
            "Unsupported model_type '" + model_type + "' (fail-closed DNR-014). "
            "Supported families: qwen3_5 / qwen3_5_text (XeBit4/3.6m/3), inkling2_loop (NVFP4/MXFP8), gemma4 (XeBit4), llama (XeBit4). "
            "For arbitrary BF16/FP8/AWQ/GGUF models, use vLLM XPU or llama.cpp.");
    }
    xe2::KvDtype kv_dtype = xe2::KvDtype::BF16;
    if (kv_dtype_str == "bf16") kv_dtype = xe2::KvDtype::BF16;
    else if (kv_dtype_str == "bf16-shared") kv_dtype = xe2::KvDtype::BF16_SHARED;
    else if (kv_dtype_str == "int8-shared") kv_dtype = xe2::KvDtype::INT8_SHARED;
    else { std::fprintf(stderr, "Unsupported --kv-dtype: %s\n", kv_dtype_str.c_str()); return 1; }
    int chunk = (prefill_chunk > 0) ? prefill_chunk : 128;
    xe2::Gemma4Engine engine(l0, kernel_dir, model_dir, max_seq, kv_dtype);
    if (no_graph) engine.use_graph_replay_ = false;
    if (serve_mode) {
        return run_openai_http_server(make_http_cfg(), tok, [&](const GenerateRequest& req, TokenCallback cb) {
            GenerateStats st;
            SessionIO io{cb, &st, true, false};
            run_gemma4_session(engine, req.prompt_ids, chunk, req.max_tokens,
                               suffix_k, req.stop_on_eos, eos_ids, req.sampling, "", io);
            return st;
        });
    }
    Tokenizer::StreamDecoder* dec = nullptr;
    SessionIO io = make_cli_io(dec);
    int rc = run_gemma4_session(engine, prompt, chunk, max_tokens,
                                suffix_k, stop_on_eos, eos_ids, sp, dump_logits_path, io);
    finish_cli_io(dec);
    return rc;
}

int main(int argc, char** argv) {
    try {
        return run_main(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
