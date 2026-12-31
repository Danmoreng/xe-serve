// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Lightweight template dumper used by tests/test_muse_glimmer_tokenizer.py.
#include "json_mini.hpp"
#include "tokenizer.hpp"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

void write_synthetic_muse_tokenizer(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    // Minimal byte-level tokenizer.json with exact Muse Glimmer special token IDs.
    std::ofstream ofs(dir / "tokenizer.json", std::ios::binary);
    ofs << R"({
  "normalizer": null,
  "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false},
  "decoder": {"type": "ByteLevel"},
  "added_tokens": [
    {"id": 200000, "content": "<|begin_of_text|>", "special": true, "lstrip": false, "rstrip": false},
    {"id": 200001, "content": "<|eot|>", "special": true, "lstrip": false, "rstrip": false},
    {"id": 200002, "content": "<|start|>", "special": true, "lstrip": false, "rstrip": false},
    {"id": 200003, "content": "<|message|>", "special": true, "lstrip": false, "rstrip": false},
    {"id": 200008, "content": "<|eom|>", "special": true, "lstrip": false, "rstrip": false},
    {"id": 200012, "content": "<|patch|>", "special": true, "lstrip": false, "rstrip": false},
    {"id": 200013, "content": "<|video|>", "special": true, "lstrip": false, "rstrip": false},
    {"id": 200018, "content": "<|pad|>", "special": true, "lstrip": false, "rstrip": false},
    {"id": 201818, "content": "<|mask|>", "special": true, "lstrip": false, "rstrip": false}
  ],
  "model": {
    "type": "BPE",
    "vocab": {
)";
    // Build standard GPT-2 byte-level 256-entry base vocab
    auto byte_to_utf8 = [](int b) -> std::string {
        auto direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        uint32_t cp = (uint32_t)b;
        if (!direct) {
            uint32_t extra = 256;
            for (int k = 0; k < b; ++k) {
                bool d = (k >= 33 && k <= 126) || (k >= 161 && k <= 172) || (k >= 174 && k <= 255);
                if (!d) ++extra;
            }
            cp = extra;
        }
        std::string u;
        json_append_utf8(u, cp);
        return u;
    };
    for (int b = 0; b < 256; ++b) {
        ofs << "      " << json_escape(byte_to_utf8(b)) << ": " << b << (b < 255 ? ",\n" : "\n");
    }
    ofs << R"(    },
    "merges": []
  }
}
)";
}

int run_dump_template(const std::string& cases_path) {
    const auto tok_dir = std::filesystem::temp_directory_path() / "xe_muse_tok_dump";
    std::filesystem::remove_all(tok_dir);
    write_synthetic_muse_tokenizer(tok_dir);
    Tokenizer tok;
    if (!tok.load(tok_dir.string())) {
        std::fprintf(stderr, "Failed to load synthetic muse tokenizer\n");
        return 2;
    }

    std::ifstream ifs(cases_path);
    if (!ifs) {
        std::fprintf(stderr, "Cannot open cases file %s\n", cases_path.c_str());
        return 2;
    }
    std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const JsonVal cases = JsonParser::parse_document(raw, false, JsonParser::Order::All);
    assert(cases.type == JsonVal::Array);

    std::cout << "[";
    for (size_t ci = 0; ci < cases.arr.size(); ++ci) {
        if (ci) std::cout << ",";
        const auto& c = cases.arr[ci];
        ChatTemplateOptions opt;
        opt.add_generation_prompt = c.has("add_generation_prompt") ? c.at("add_generation_prompt").as_bool(true) : true;
        if (c.has("current_date") && c.at("current_date").type == JsonVal::String) {
            opt.current_date = c.at("current_date").str;
        }
        if (c.has("reasoning_effort") && c.at("reasoning_effort").type == JsonVal::String) {
            const std::string& re = c.at("reasoning_effort").str;
            if (re == "off") {
                opt.enable_thinking = false;
                opt.effort = ThinkEffort::Off;
                opt.effort_explicit = true;
            } else if (re == "low") {
                opt.enable_thinking = true;
                opt.effort = ThinkEffort::Low;
                opt.effort_explicit = true;
            } else if (re == "medium") {
                opt.enable_thinking = true;
                opt.effort = ThinkEffort::High;
                opt.is_medium_effort = true;
                opt.effort_explicit = true;
            } else if (re == "high") {
                opt.enable_thinking = true;
                opt.effort = ThinkEffort::High;
                opt.is_medium_effort = false;
                opt.effort_explicit = true;
            } else if (re == "xhigh") {
                opt.enable_thinking = true;
                opt.effort = ThinkEffort::XHigh;
                opt.effort_explicit = true;
            }
        }
        if (c.has("tools") && c.at("tools").type == JsonVal::Array) {
            for (const auto& t : c.at("tools").arr) {
                opt.tools_json.push_back(json_stringify_py_ordered(t));
            }
        }
        if (c.has("tool_choice_mode") && c.at("tool_choice_mode").type == JsonVal::String) {
            opt.tool_choice_mode = c.at("tool_choice_mode").str;
        }
        if (c.has("tool_choice_name") && c.at("tool_choice_name").type == JsonVal::String) {
            opt.tool_choice_name = c.at("tool_choice_name").str;
        }

        std::vector<ChatMessage> msgs;
        for (const auto& jm : c.at("messages").arr) {
            ChatMessage m;
            m.role = jm.at("role").str;
            if (jm.has("content") && jm.at("content").type == JsonVal::String) {
                m.content = jm.at("content").str;
            } else if (jm.has("content") && jm.at("content").type == JsonVal::Array) {
                for (const auto& part : jm.at("content").arr) {
                    const std::string pt = part.has("type") ? part.at("type").str : "";
                    if (pt == "image" || pt == "input_image" || pt == "image_url") {
                        m.parts.push_back({ChatContentPart::Kind::Image, "", 1});
                    } else if (pt == "text" || pt == "input_text" || pt == "output_text") {
                        m.parts.push_back({ChatContentPart::Kind::Text, part.has("text") ? part.at("text").str : "", 0});
                    }
                }
            }
            if (jm.has("reasoning_content") && jm.at("reasoning_content").type == JsonVal::String) {
                m.reasoning = jm.at("reasoning_content").str;
            } else if (jm.has("reasoning") && jm.at("reasoning").type == JsonVal::String) {
                m.reasoning = jm.at("reasoning").str;
            }
            if (jm.has("name") && jm.at("name").type == JsonVal::String) {
                m.name = jm.at("name").str;
            }
            if (jm.has("tool_call_id") && jm.at("tool_call_id").type == JsonVal::String) {
                m.tool_call_id = jm.at("tool_call_id").str;
            }
            if (jm.has("tool_calls") && jm.at("tool_calls").type == JsonVal::Array) {
                for (const auto& jtc : jm.at("tool_calls").arr) {
                    ChatToolCall tc;
                    if (jtc.has("id") && jtc.at("id").type == JsonVal::String) tc.id = jtc.at("id").str;
                    const auto& fn = jtc.at("function");
                    tc.name = fn.at("name").str;
                    tc.arguments_json = json_stringify_ordered(fn.at("arguments"));
                    m.tool_calls.push_back(std::move(tc));
                }
            }
            msgs.push_back(std::move(m));
        }

        const std::string rendered = tok.apply_chat_template("muse_glimmer", msgs, opt);
        const auto ids = tok.encode_chat("muse_glimmer", msgs, opt);
        // Verify anti-injection: encoding rendered text directly only matches when no user control tokens injected.
        std::cout << "{\"rendered\":" << json_escape(rendered) << ",\"ids\":[";
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i) std::cout << ",";
            std::cout << ids[i];
        }
        std::cout << "]}";
    }
    std::cout << "]\n";
    std::filesystem::remove_all(tok_dir);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--dump-template") return run_dump_template(argv[2]);
    return 2;
}
