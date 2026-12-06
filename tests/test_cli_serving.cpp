#include "../src/cli_config.hpp"
#include "../src/cli_repl.hpp"
#include "../src/qwen4_prefill_checkpoint.hpp"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unistd.h>

using namespace xe2;

static std::vector<std::string> merge(std::vector<std::string> args) {
    std::vector<char*> raw;
    for (auto& arg : args) raw.push_back(arg.data());
    return merge_cli_config((int)raw.size(), raw.data());
}

int main() {
    const auto dir = std::filesystem::temp_directory_path() / ("xe-cli-" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    auto config = (dir / "options.json").string();
    std::ofstream(config) << R"({
        "max_tokens": 44, "model": "/model", "prefix_cache": false,
        "enable_thinking": false, "bf16_hc": true, "greedy": true
    })";
    auto args = merge({"exe", "repl", "--config", config, "--max-tokens", "24", "--think",
                       "--prefix-cache-mb", "64", "--temp", "0.5"});
    assert((args == std::vector<std::string>{"exe", "repl", "--bf16-hc", "--model", "/model",
            "--max-tokens", "24", "--think", "--prefix-cache-mb", "64", "--temp", "0.5"}));
    assert((merge({"exe", "--config", config, "repl", "--max-tokens", "24", "--think",
                    "--prefix-cache-mb", "64", "--temp", "0.5"}) == args));
    std::ofstream(config) << R"({"chat":true,"max_tokens":5})";
    args = merge({"exe", "--config", config});
    assert((args == std::vector<std::string>{"exe", "--repl", "--max-tokens", "5"}));
    assert((merge({"exe", "--prompt", "--config"}) == std::vector<std::string>{"exe", "--prompt", "--config"}));
    std::ofstream(config) << R"({"max_tokens":5,"dflash_k":3})";
    assert((merge({"exe", "--dflash", "--config", config}) ==
            std::vector<std::string>{"exe", "--dflash-k", "3", "--max-tokens", "5", "--dflash"}));
    assert((merge({"exe", "--config", config, "--dflash", "--dflash-k", "7"}) ==
            std::vector<std::string>{"exe", "--max-tokens", "5", "--dflash", "--dflash-k", "7"}));
    std::ofstream(config) << R"({"dflash":true,"vision":false,"loop":true})";
    assert((merge({"exe", "--config", config}) ==
            std::vector<std::string>{"exe", "--dflash", "--loop", "--no-vision"}));
    assert((merge({"exe", "--config", config, "--vision", "/vision", "--loop-adapter", "/loop"}) ==
            std::vector<std::string>{"exe", "--dflash", "--vision", "/vision", "--loop-adapter", "/loop"}));
    std::ofstream(config) << R"({"dflash":false,"vision":true,"loop":false})";
    assert((merge({"exe", "--config", config, "--no-vision"}) == std::vector<std::string>{"exe", "--no-vision"}));
    std::ofstream(config) << R"({"dflash_model":"/draft","loop_adapter":"/loop"})";
    assert((merge({"exe", "--config", config}) ==
            std::vector<std::string>{"exe", "--dflash-model", "/draft", "--loop-adapter", "/loop"}));
    for (const char* invalid : {R"({"max_tokens":"1"})", R"({"unknown":1})", R"({"think":true,"no_think":true})",
                                R"({"max_tokens":3.5})", R"({"max_tokens":3} garbage)",
                                R"({"vision":true,"no_vision":true})", R"({"loop":true,"loop_adapter":"/loop"})",
                                R"({"dflash":42})"}) {
        std::ofstream(config) << invalid;
        bool rejected = false;
        try { merge({"exe", "--config", config}); } catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }

    std::ofstream(dir / "tokenizer.json") << R"({
        "model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"d":3},"merges":[]}
    })";
    Tokenizer tok;
    assert(tok.load(dir.string()));
    std::filesystem::remove_all(dir);
    assert(parse_repl_command("  /think off \r") == ReplCommand::ThinkOff);
    assert(parse_repl_command("/think maybe") == ReplCommand::Unknown);
    assert(parse_repl_command("regular /clear") == ReplCommand::Text);
    HttpServerConfig cfg;
    cfg.model_family = "llama";
    cfg.max_seq = 4096;
    int turns = 0;
    std::vector<int> lengths;
    std::istringstream input("/think off\na\nb\n/stats\n/clear\nc\n/exit\nd\n");
    std::ostringstream output;
    assert(run_cli_repl(cfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
        ++turns;
        assert(req.max_tokens == 10);
        lengths.push_back(req.prompt_ids.size());
        cb(1, nullptr);
        GenerateStats stats;
        stats.prompt_tokens = req.prompt_ids.size();
        stats.cached_tokens = turns - 1;
        stats.completion_tokens = 1;
        return stats;
    }, "", 10, input, output) == 0);
    assert(turns == 3 && lengths[0] < lengths[1] && lengths[0] == lengths[2]);
    assert(output.str().find("cached=1 generated=1") != std::string::npos);

    Q4PrefixCache cache(true, 4);
    std::vector<int> prompt(8192, 12);
    const Q4PrefillCheckpoint cold(&cache, prompt, 0);
    const Q4PrefillCheckpoint restored(&cache, prompt, 8191);
    const Q4PrefillCheckpoint disabled(nullptr, prompt, 0);
    assert(cold.chunk_size(0, 2048) == 2048);
    assert(cold.chunk_size(6144, 2048) == 2047);
    assert(cold.chunk_size(8191, 2048) == 1);
    assert(restored.chunk_size(6144, 2048) == 2048);
    assert(disabled.chunk_size(6144, 2048) == 2048);

    struct Target {
        int committed = 0;
        int snapshots = 0;
        std::shared_ptr<Q4PrefixEntry> capture_prefix_entry(const std::vector<int>& prefix, bool mtp) {
            assert(prefix.size() == static_cast<size_t>(committed));
            ++snapshots;
            auto entry = std::make_shared<Q4PrefixEntry>();
            entry->tokens = prefix;
            entry->has_mtp = mtp;
            return entry;
        }
    };
    struct Drafter {
        int committed = 0;
        void capture_kv_snapshot(std::vector<std::vector<uint8_t>>& keys,
                                 std::vector<std::vector<uint8_t>>& values) {
            assert(committed == 8191);
            keys = {{1, 2}};
            values = {{3, 4}};
        }
    };

    Target mtp_target;
    for (int pos = 0; pos < (int)prompt.size();) {
        pos += cold.chunk_size(pos, 2048);
        mtp_target.committed = pos;
        cold.save(pos, mtp_target, true);
    }
    const auto mtp_match = cache.find_best(prompt, true, false);
    assert(mtp_target.snapshots == 1 && mtp_match && mtp_match->tokens.size() == prompt.size() - 1);

    Target dflash_target;
    Drafter dflash;
    for (int pos = 0; pos < (int)prompt.size();) {
        // This last prefill chunk could otherwise step over the checkpoint.
        pos += cold.chunk_size(pos, 1024);
        dflash_target.committed = dflash.committed = pos;
        cold.save_dflash(pos, dflash_target, dflash);
    }
    const auto dflash_match = cache.find_best(prompt, false, true);
    assert(dflash_target.snapshots == 1 && dflash_match && dflash_match->tokens.size() == prompt.size() - 1);
    assert(dflash_match->df_k_cache.at(0).at(1) == 2 && dflash_match->df_v_cache.at(0).at(1) == 4);
}
