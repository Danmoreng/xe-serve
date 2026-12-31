// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only regression: a Qwen4 tool call the model gives up inside a parameter value, to begin another one.
//
// Seen in long agent sessions: in the middle of a shell command the model goes on thinking in plain text and then opens
// a new <tool_call>. The parser read all of it as the first call's command, up to the second call's own closing tags,
// and the client ran it. Now such a call is no call: a client that streams calls gets its complete parameters and its end,
// one that does not gets the text. The second call is not run either: a value that quotes half a call is, byte for byte,
// the same text. A value that quotes a whole call, or a call and pieces of others, stays that value.
//
// Every shape runs with <tool_call> as text and as a control token, whole and streamed, over 40 random splits.
//
// Build & run (needs the Level Zero headers, not a GPU):
//   python3 tests/cpu_suites.py --only test_tool_call_abandoned_cpu
#include "../src/http_server.cpp"

#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

const std::unordered_map<std::string, ToolParamSchema> kTools{
    {"Bash", {{{"command", "string"}, {"description", "string"}}}},
    {"Read", {{{"file_path", "string"}, {"offset", "integer"}, {"limit", "integer"}}}},
    {"Write", {{{"file_path", "string"}, {"content", "string"}}}},
};

std::string param(const std::string& key, const std::string& value) {
    return "<parameter=" + key + ">\n" + value + "\n</parameter>\n";
}

std::string call(const std::string& name, const std::string& params) {
    return "<tool_call>\n<function=" + name + ">\n" + params + "</function>\n</tool_call>";
}

// One line a call: its name, its arguments, "!" when it ended cut. Then "|" and the text outside calls (only when STREAM:
// a call that ends incomplete is text for a client that gets calls whole).
std::string read(const std::string& text, bool control, bool stream, bool length_limited, std::mt19937& rng) {
    ToolCallStreamParser parser(kTools);
    parser.stream_calls(stream);
    if (control) parser.use_control_token_ids(100, 101);
    std::string calls, words, args;
    const auto take = [&](const ToolParseOut& out) {
        if (!stream) {
            for (const auto& c : out.calls) calls += c.name + " " + c.arguments_json + "\n";
            return;
        }
        for (const auto& e : out.events) {
            switch (e.kind) {
                case ToolStreamEvent::Text: words += e.text; break;
                case ToolStreamEvent::Call: calls += e.call.name + " " + e.call.arguments_json + "\n"; break;
                case ToolStreamEvent::Start: args.clear(); break;
                case ToolStreamEvent::Args: args += e.text; break;
                case ToolStreamEvent::End:
                    calls += e.call.name + " " + (args.empty() ? "{}" : args) + (e.cut ? "!" : "") + "\n";
                    if (!args.empty() && args != e.call.arguments_json) calls += "PIECES DIFFER\n";
                    break;
            }
        }
    };
    const auto feed = [&](int id, const std::string& piece) {
        if (control) parser.note_visible_token(id, piece);
        take(parser.push(piece));
    };
    const std::string open = "<tool_call>", close = "</tool_call>";
    for (size_t i = 0; i < text.size();) {
        if (control && text.compare(i, open.size(), open) == 0) { feed(100, open); i += open.size(); continue; }
        if (control && text.compare(i, close.size(), close) == 0) { feed(101, close); i += close.size(); continue; }
        size_t n = 1 + rng() % 9;
        // A control token arrives alone.
        if (control) for (size_t k = 1; k < n; ++k) if (text.compare(i + k, open.size(), open) == 0 || text.compare(i + k, close.size(), close) == 0) n = k;
        feed(1, text.substr(i, n));
        i += n;
    }
    take(parser.finish(length_limited));
    return calls + (stream ? "|" + words : "");
}

void expect(const std::string& what, const std::string& text, const std::string& streamed, const std::string& whole,
            bool length_limited = false) {
    std::mt19937 rng(20261230);
    for (const bool control : {false, true}) for (const bool stream : {false, true}) {
        const std::string& want = stream ? streamed : whole;
        std::string got;
        for (int i = 0; i < 40 && (i == 0 || got == want); ++i) got = read(text, control, stream, length_limited, rng);
        if (got != want) std::printf("[FAIL] %s (%s, %s)\n  got:  %s\n  want: %s\n", what.c_str(), control ? "control tokens" : "text",
                                     stream ? "streamed" : "whole", got.c_str(), want.c_str());
        ++(got == want ? g_pass : g_fail);
    }
}

} // namespace

int main() {
    const std::string given_up = "<tool_call>\n<function=Bash>\n<parameter=command>\ngrep -n x a.rs; echo $?\nWait, I should read it first.\n";
    const std::string next = call("Read", param("file_path", "/a/b.rs") + param("offset", "95") + param("limit", "25"));
    const std::string ls = call("Bash", param("command", "ls")), ls_out = "Bash {\"command\":\"ls\"}\n";

    // Neither the call given up nor the one after it runs.
    expect("a new call inside an open value", given_up + next, "Bash {}!\n|", "");
    expect("the same, cut by max_tokens", given_up + next, "Bash {}!\n|", "", true);
    expect("a new call with one parameter", given_up + ls, "Bash {}!\n|", "");
    expect("another call after it", given_up + next + "\n" + ls, "Bash {}!\n|", "");
    expect("the call before it is whole", ls + "\n" + given_up + next, ls_out + "Bash {}!\n|", ls_out);
    expect("two calls given up", given_up + "<tool_call>\n<function=Write>\n<parameter=content>\nx\n" + ls, "Bash {}!\n|", "");
    expect("a call of an unknown tool", given_up + call("Nope", param("x", "1")), "Bash {}!\n|", "");
    expect("a stray closing tag before the new call", given_up + "It ends with </function>.\n" + next, "Bash {}!\n|", "");
    expect("complete parameters before the open value stay",
           "<tool_call>\n<function=Write>\n" + param("file_path", "/a") + "<parameter=content>\nx\n" + next,
           "Write {\"file_path\":\"/a\"}!\n|", "");

    const std::string shown = "echo '" + ls + "'", shown_json = "{\"command\":\"echo '<tool_call>\\n<function=Bash>\\n<parameter=command>\\nls\\n"
                                                                "</parameter>\\n</function>\\n</tool_call>'\"";
    const std::string second = "<parameter=description>\nShow it. No, first:\n" + next, bash = "<tool_call>\n<function=Bash>\n";
    expect("given up in the second value, the first quotes a tag", bash + param("command", "echo '<tool_call>'") + second,
           "Bash {\"command\":\"echo '<tool_call>'\"}!\n|", "");
    expect("given up in the second value, the first quotes a call", bash + param("command", shown) + second, "Bash " + shown_json + "}!\n|", "");
    const std::string both = "Bash " + shown_json + ",\"description\":" + shown_json.substr(shown_json.find(':') + 1) + "}\n";
    expect("two values that quote a call each", call("Bash", param("command", shown) + param("description", shown)), both + "|", both);

    // Half a call quoted in a value: its closing tags are the outer call's. The same text as above, so it is refused.
    expect("half a call quoted in a value",
           call("Write", param("file_path", "/a.md") + param("content", "So:\n<tool_call>\n<function=Bash>\n<parameter=command>\nrm -r x")),
           "Write {\"file_path\":\"/a.md\"}!\n|", "");

    // Quotations with the outer call's closing tags after them: the value is what the model wrote, and nothing in it runs.
    const auto quote = [&](const std::string& what, const std::string& content) {
        std::string json;
        for (const char c : content) json += c == '\n' ? std::string("\\n") : std::string(1, c);
        const std::string want = "Write {\"file_path\":\"/a.md\",\"content\":\"" + json + "\"}\n";
        expect(what, call("Write", param("file_path", "/a.md") + param("content", content)), want + "|", want);
    };
    const std::string head = "<tool_call>\n<function=name>";
    quote("a whole call quoted", "So:\n" + ls + "\nend");
    quote("two whole calls quoted", ls + "\n" + ls);
    quote("the head of a call, then a whole one", "It opens with\n" + head + "\nand looks like\n" + ls + "\nend");
    quote("a whole call, then the head of one", "Like\n" + ls + "\nand it opens with\n" + head + "\nend");
    quote("a head with an open parameter, then a whole call", head + "\n<parameter=x>\nand so on:\n" + ls);
    quote("a call without its last tags", "<tool_call>\n<function=Bash>\n" + param("command", "ls") + "and so on");
    quote("a call and a stray closing tag", ls + "\n</function> ends it");
    quote("an opening tag", "echo '<tool_call>'");
    quote("the head of a call", "echo '<tool_call>\n<function=Read>'");
    std::printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail != 0;
}
