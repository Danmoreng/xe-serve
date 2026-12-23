// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "xecores_bench.hpp"
#include "platform_compat.hpp"
#include "json_mini.hpp"
#include "secret_args.hpp"
#include "sha256.hpp"
#include "version.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <random>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace xe2::bench {
namespace {

constexpr const char* kRunnerName = "xecores-runner";
constexpr const char* kRunnerVersion = "0.2.0";
constexpr const char* kSchemaVersion = "1.0";
constexpr int kMaxPromptTokens = 1048576;
constexpr int kMaxOutputTokens = 32768;

const std::set<int> kSupportedConcurrencies = {1, 2, 4, 8, 16, 32};
const std::set<std::string> kSupportedTopologies = {"1x", "tp2", "tp4", "pp_auto", "ep2"};
const std::set<std::string> kSupportedKvQuants = {
    "bf16", "int8", "int4", "k8v4",
    "manifold_2b", "manifold_s4d2b", "manifold_3b", "manifold_4b", "manifold_5b"
};

std::string sanitize_plain_line(const std::string& raw, size_t max_len, const std::string& fallback = "unknown") {
    std::string out;
    out.reserve(std::min(raw.size(), max_len));
    for (unsigned char c : raw) {
        if (c < 0x20 || c == 0x7f) {
            if (c == '\t' || c == '\n' || c == '\r') {
                if (!out.empty() && out.back() != ' ') out.push_back(' ');
            }
            continue;
        }
        out.push_back(static_cast<char>(c));
        if (out.size() >= max_len) break;
    }
    while (!out.empty() && out.front() == ' ') out.erase(out.begin());
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out.empty() ? fallback : out;
}

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t a = 0, b = item.size();
        while (a < b && std::isspace(static_cast<unsigned char>(item[a]))) ++a;
        while (b > a && std::isspace(static_cast<unsigned char>(item[b - 1]))) --b;
        if (b > a) out.push_back(item.substr(a, b - a));
    }
    return out;
}

std::vector<int> parse_concurrencies(const std::string& raw) {
    std::vector<int> out;
    for (std::string tok : split_csv(raw)) {
        tok = to_lower(tok);
        if (!tok.empty() && tok[0] == 'c') tok.erase(tok.begin());
        int n = 0;
        try {
            size_t idx = 0;
            n = std::stoi(tok, &idx);
            if (idx != tok.size()) throw std::invalid_argument("bad");
        } catch (...) {
            throw std::invalid_argument("Concurrency must use C1, C2, C4, C8, C16, C32");
        }
        if (!kSupportedConcurrencies.count(n)) {
            throw std::invalid_argument("Concurrency must use C1, C2, C4, C8, C16, C32");
        }
        if (std::find(out.begin(), out.end(), n) == out.end()) out.push_back(n);
    }
    if (out.empty()) throw std::invalid_argument("Select at least one of C1, C2, C4, C8, C16, C32");
    return out;
}

std::vector<int> parse_int_csv(const std::string& raw, const char* flag, int min_v, int max_v) {
    std::vector<int> out;
    for (const std::string& tok : split_csv(raw)) {
        int n = 0;
        try {
            size_t idx = 0;
            n = std::stoi(tok, &idx);
            if (idx != tok.size()) throw std::invalid_argument("bad");
        } catch (...) {
            throw std::invalid_argument(std::string(flag) + " must be comma-separated integers");
        }
        if (n < min_v || n > max_v) {
            throw std::invalid_argument(std::string(flag) + " must be between " + std::to_string(min_v) +
                                        " and " + std::to_string(max_v));
        }
        if (std::find(out.begin(), out.end(), n) == out.end()) out.push_back(n);
    }
    if (out.empty()) throw std::invalid_argument(std::string(flag) + " requires at least one integer");
    return out;
}

struct ParsedHttpUrl {
    std::string host;
    int port = 80;
    std::string base_path; // e.g. "" or "/v1"
};

ParsedHttpUrl parse_http_endpoint(const std::string& url) {
    for (unsigned char c : url) {
        if (c <= 0x20 || c == 0x7f) throw std::invalid_argument("Invalid whitespace or control character in --endpoint");
    }
    if (url.rfind("http://", 0) != 0) {
        throw std::invalid_argument("--endpoint must use http://host[:port][/v1] (local/LAN xe-serve endpoint)");
    }
    std::string rest = url.substr(7);
    std::string authority = rest;
    std::string path;
    const size_t slash = rest.find('/');
    if (slash != std::string::npos) {
        authority = rest.substr(0, slash);
        path = rest.substr(slash);
    }
    if (authority.empty() || authority.find('@') != std::string::npos) {
        throw std::invalid_argument("Invalid --endpoint authority (embedded credentials are not allowed)");
    }
    ParsedHttpUrl out;
    if (authority.front() == '[') {
        const size_t rb = authority.find(']');
        if (rb == std::string::npos) throw std::invalid_argument("Malformed IPv6 host in --endpoint");
        out.host = authority.substr(1, rb - 1);
        if (rb + 1 < authority.size()) {
            if (authority[rb + 1] != ':') throw std::invalid_argument("Malformed port in --endpoint");
            out.port = std::stoi(authority.substr(rb + 2));
        }
    } else {
        const size_t colon = authority.rfind(':');
        if (colon != std::string::npos) {
            out.host = authority.substr(0, colon);
            out.port = std::stoi(authority.substr(colon + 1));
        } else {
            out.host = authority;
        }
    }
    if (out.host.empty() || out.port <= 0 || out.port > 65535) {
        throw std::invalid_argument("Invalid host or port in --endpoint");
    }
    while (path.size() > 1 && path.back() == '/') path.pop_back();
    if (path == "/") path.clear();
    out.base_path = path;
    return out;
}

void validate_api_base(const std::string& api_base) {
    for (unsigned char c : api_base) {
        if (c <= 0x20 || c == 0x7f) throw std::invalid_argument("Invalid character in --api-base");
    }
    if (api_base.rfind("https://", 0) == 0) return;
    if (api_base.rfind("http://127.0.0.1:", 0) == 0 || api_base.rfind("http://localhost:", 0) == 0) return;
    throw std::invalid_argument("--api-base must use https:// (or loopback http://127.0.0.1:<port> in local tests)");
}

int connect_tcp(const std::string& host, int port, double timeout_s) {
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    const std::string port_str = std::to_string(port);
    if (::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
        throw std::runtime_error("Cannot resolve endpoint host: " + host);
    }
    int fd = -1;
    for (auto* p = res; p; p = p->ai_next) {
        fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        struct timeval tv{};
        const long sec = std::max(1L, static_cast<long>(timeout_s));
        tv.tv_sec = sec;
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        if (::connect(fd, p->ai_addr, p->ai_addrlen) == 0) break;
        xe_close_socket(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);
    if (fd < 0) throw std::runtime_error("Connection failed to " + host + ":" + port_str);
    return fd;
}

void write_all(int fd, const std::string& data) {
    size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::send(fd, data.data() + off, data.size() - off, MSG_NOSIGNAL);
        if (n <= 0) throw std::runtime_error("Socket write failed");
        off += static_cast<size_t>(n);
    }
}

struct SimpleHttpResp {
    int status = 0;
    std::string body;
};

SimpleHttpResp http_get_json(const ParsedHttpUrl& ep, const std::string& path, const std::string& api_key, double timeout_s = 5.0) {
    const int fd = connect_tcp(ep.host, ep.port, timeout_s);
    struct FdGuard { int f; ~FdGuard() { if (f >= 0) xe_close_socket(f); } } guard{fd};

    std::string req = "GET " + path + " HTTP/1.1\r\n"
                      "Host: " + ep.host + ":" + std::to_string(ep.port) + "\r\n"
                      "Accept: application/json\r\n"
                      "Connection: close\r\n";
    if (!api_key.empty()) req += "Authorization: Bearer " + api_key + "\r\n";
    req += "\r\n";
    write_all(fd, req);

    std::string raw;
    char buf[4096];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
        if (raw.size() > 2 * 1024 * 1024) break;
    }
    const size_t hdr_end = raw.find("\r\n\r\n");
    if (hdr_end == std::string::npos) return {};
    SimpleHttpResp out;
    const size_t sp1 = raw.find(' ');
    if (sp1 != std::string::npos && sp1 < hdr_end) {
        out.status = std::atoi(raw.c_str() + sp1 + 1);
    }
    out.body = raw.substr(hdr_end + 4);
    return out;
}

struct BenchSample {
    int index = 0;
    int prompt_tokens = 0;
    int output_tokens = 0;
    double ttft_ms = 0.0;
    double e2e_ms = 0.0;
    double tpot_ms = 0.0;
    double itl_ms = 0.0;
    std::string text;
    std::string error;
};

double percentile(std::vector<double> vals, double frac) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    if (vals.size() == 1) return std::round(vals[0] * 10000.0) / 10000.0;
    const double pos = static_cast<double>(vals.size() - 1) * frac;
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = static_cast<size_t>(std::ceil(pos));
    const double w = pos - static_cast<double>(lo);
    const double v = (lo == hi) ? vals[lo] : (vals[lo] * (1.0 - w) + vals[hi] * w);
    return std::round(v * 10000.0) / 10000.0;
}

std::string deterministic_prompt(int target_tokens, int seed, int req_idx) {
    static constexpr const char* kWords[16] = {
        "intel", "arc", "matrix", "memory", "kernel", "driver", "inference", "batch",
        "latency", "throughput", "context", "token", "compute", "cache", "power", "vector"
    };
    std::string out = "XeCores benchmark seed " + std::to_string(seed) + " request " +
                      std::to_string(req_idx) + ". Continue with concise technical text. ";
    const int count = std::max(1, target_tokens - 14);
    out.reserve(out.size() + static_cast<size_t>(count) * 11);
    for (int i = 0; i < count; ++i) {
        if (i > 0) out.push_back(' ');
        const size_t wi = static_cast<size_t>(((i + req_idx) % 16 + 16) % 16);
        const int num = ((i * 17 + seed) % 997 + 997) % 997;
        out += kWords[wi];
        out += std::to_string(num);
    }
    return out;
}

std::string chat_completions_path(const ParsedHttpUrl& ep) {
    if (ep.base_path.size() >= 3 && ep.base_path.substr(ep.base_path.size() - 3) == "/v1") {
        return ep.base_path + "/chat/completions";
    }
    return ep.base_path + "/v1/chat/completions";
}

std::string root_path_for(const ParsedHttpUrl& ep, const std::string& suffix) {
    std::string base = ep.base_path;
    if (base.size() >= 3 && base.substr(base.size() - 3) == "/v1") {
        base.erase(base.size() - 3);
    }
    return base + suffix;
}

BenchSample run_streaming_chat_request(
    const ParsedHttpUrl& ep,
    const BenchOptions& opt,
    const std::string& prompt,
    int max_tokens,
    int sample_index) {
    BenchSample sample;
    sample.index = sample_index;
    const auto t0 = std::chrono::steady_clock::now();
    try {
        const int fd = connect_tcp(ep.host, ep.port, opt.timeout_s);
        struct FdGuard { int f; ~FdGuard() { if (f >= 0) xe_close_socket(f); } } guard{fd};

        char tbuf[32];
        std::snprintf(tbuf, sizeof(tbuf), "%.4f", opt.temperature);
        std::string body = "{\"model\":" + json_escape(opt.model) +
                           ",\"messages\":[{\"role\":\"user\",\"content\":" + json_escape(prompt) + "}]" +
                           ",\"max_tokens\":" + std::to_string(max_tokens) +
                           ",\"temperature\":" + std::string(tbuf) +
                           ",\"seed\":" + std::to_string(opt.seed + std::max(0, sample_index)) +
                           ",\"stream\":true,\"stream_options\":{\"include_usage\":true}";
        if (opt.ignore_eos) body += ",\"ignore_eos\":true";
        body += "}";

        const std::string path = chat_completions_path(ep);
        std::string req = "POST " + path + " HTTP/1.1\r\n"
                          "Host: " + ep.host + ":" + std::to_string(ep.port) + "\r\n"
                          "Content-Type: application/json\r\n"
                          "Accept: text/event-stream\r\n"
                          "Connection: close\r\n"
                          "Content-Length: " + std::to_string(body.size()) + "\r\n";
        if (!opt.api_key.empty()) req += "Authorization: Bearer " + opt.api_key + "\r\n";
        req += "\r\n";
        req += body;
        write_all(fd, req);

        std::string buf_acc;
        bool headers_parsed = false;
        bool is_chunked = false;
        int http_status = 0;
        std::string sse_buf;
        std::vector<double> token_ts_ms;

        auto process_sse_line = [&](const std::string& raw_line) {
            std::string line = raw_line;
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
            if (line.rfind("data:", 0) != 0) return;
            std::string data = line.substr(5);
            while (!data.empty() && data.front() == ' ') data.erase(data.begin());
            if (data.empty() || data == "[DONE]") return;
            try {
                const JsonVal ev = JsonParser::parse_document(data);
                if (ev.has("usage") && ev.at("usage").type == JsonVal::Object) {
                    const auto& u = ev.at("usage");
                    if (u.has("prompt_tokens")) sample.prompt_tokens = static_cast<int>(u.at("prompt_tokens").as_int(sample.prompt_tokens));
                    if (u.has("completion_tokens")) sample.output_tokens = static_cast<int>(u.at("completion_tokens").as_int(sample.output_tokens));
                }
                if (ev.has("choices") && ev.at("choices").type == JsonVal::Array) {
                    for (const auto& ch : ev.at("choices").arr) {
                        std::string piece;
                        if (ch.has("text") && ch.at("text").type == JsonVal::String) {
                            piece = ch.at("text").as_str();
                        } else if (ch.has("delta") && ch.at("delta").type == JsonVal::Object) {
                            const auto& d = ch.at("delta");
                            if (d.has("content") && d.at("content").type == JsonVal::String) piece = d.at("content").as_str();
                            if (piece.empty() && d.has("reasoning_content") && d.at("reasoning_content").type == JsonVal::String) {
                                piece = d.at("reasoning_content").as_str();
                            }
                        }
                        if (!piece.empty()) {
                            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                            token_ts_ms.push_back(std::max(0.0, ms));
                            sample.text += piece;
                        }
                    }
                }
            } catch (...) {}
        };

        auto drain_sse_lines = [&](bool flush_all) {
            for (;;) {
                const size_t nl = sse_buf.find('\n');
                if (nl == std::string::npos) break;
                process_sse_line(sse_buf.substr(0, nl));
                sse_buf.erase(0, nl + 1);
            }
            if (flush_all && !sse_buf.empty()) {
                process_sse_line(sse_buf);
                sse_buf.clear();
            }
        };

        char rbuf[8192];
        for (;;) {
            const ssize_t n = ::recv(fd, rbuf, sizeof(rbuf), 0);
            if (n <= 0) break;
            buf_acc.append(rbuf, static_cast<size_t>(n));
            if (!headers_parsed) {
                const size_t hend = buf_acc.find("\r\n\r\n");
                if (hend == std::string::npos) continue;
                const std::string hdrs = buf_acc.substr(0, hend);
                const size_t sp = hdrs.find(' ');
                if (sp != std::string::npos) http_status = std::atoi(hdrs.c_str() + sp + 1);
                is_chunked = to_lower(hdrs).find("transfer-encoding: chunked") != std::string::npos;
                buf_acc.erase(0, hend + 4);
                headers_parsed = true;
                if (http_status != 200) {
                    sample.error = "http_" + std::to_string(http_status > 0 ? http_status : 500);
                    return sample;
                }
            }
            if (is_chunked) {
                for (;;) {
                    const size_t crlf = buf_acc.find("\r\n");
                    if (crlf == std::string::npos) break;
                    const std::string hex_line = buf_acc.substr(0, crlf);
                    size_t chunk_len = 0;
                    try {
                        chunk_len = std::stoul(hex_line, nullptr, 16);
                    } catch (...) {
                        break;
                    }
                    if (buf_acc.size() < crlf + 2 + chunk_len + 2) break;
                    if (chunk_len > 0) {
                        sse_buf.append(buf_acc.data() + crlf + 2, chunk_len);
                        drain_sse_lines(false);
                    }
                    buf_acc.erase(0, crlf + 2 + chunk_len + 2);
                    if (chunk_len == 0) break;
                }
            } else {
                sse_buf.append(buf_acc);
                buf_acc.clear();
                drain_sse_lines(false);
            }
        }
        drain_sse_lines(true);

        if (!headers_parsed || http_status != 200) {
            sample.error = "http_error";
            return sample;
        }
        const double e2e = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (sample.output_tokens <= 0) sample.output_tokens = static_cast<int>(token_ts_ms.size());
        if (sample.prompt_tokens <= 0) sample.prompt_tokens = opt.prompt_tokens.empty() ? 1 : opt.prompt_tokens[0];
        if (sample.output_tokens <= 0 || token_ts_ms.empty()) {
            sample.error = "empty_output";
            return sample;
        }
        sample.ttft_ms = token_ts_ms.front();
        sample.e2e_ms = std::max(sample.ttft_ms, e2e);
        if (sample.output_tokens >= 2) {
            sample.tpot_ms = std::max(0.0, (sample.e2e_ms - sample.ttft_ms) / static_cast<double>(sample.output_tokens - 1));
        } else {
            sample.tpot_ms = 0.0;
        }
        if (token_ts_ms.size() >= 2) {
            std::vector<double> gaps;
            gaps.reserve(token_ts_ms.size() - 1);
            for (size_t i = 1; i < token_ts_ms.size(); ++i) gaps.push_back(std::max(0.0, token_ts_ms[i] - token_ts_ms[i - 1]));
            sample.itl_ms = percentile(std::move(gaps), 0.50);
        } else {
            sample.itl_ms = sample.tpot_ms;
        }
    } catch (...) {
        sample.error = "request_failed";
    }
    return sample;
}

struct ViabilityResult {
    bool ran = false;
    bool coherence_pass = false;
    bool niah_pass = false;
};

bool has_degenerate_loop(const std::string& text) {
    std::istringstream iss(text);
    std::vector<std::string> words;
    std::string w;
    while (iss >> w) words.push_back(to_lower(w));
    if (words.size() < 8) return words.empty();
    std::set<std::string> uniq4;
    for (size_t i = 0; i + 4 <= words.size(); ++i) {
        uniq4.insert(words[i] + " " + words[i + 1] + " " + words[i + 2] + " " + words[i + 3]);
    }
    const size_t total4 = words.size() - 3;
    return total4 >= 12 && (static_cast<double>(uniq4.size()) / static_cast<double>(total4)) < 0.35;
}

ViabilityResult run_viability_probe(const ParsedHttpUrl& ep, const BenchOptions& opt) {
    ViabilityResult res;
    res.ran = true;
    const int code = 10000 + (std::abs(opt.seed) * 73) % 89999;
    const std::string passkey = "XECORES-" + std::to_string(code);
    std::string prompt = "System log delta: memory bank initialized. ";
    for (int i = 0; i < 18; ++i) prompt += " Telemetry block " + std::to_string(i + 1) + " nominal.";
    prompt += " Critical verification passkey is " + passkey + ".";
    for (int i = 18; i < 36; ++i) prompt += " Telemetry block " + std::to_string(i + 1) + " nominal.";
    prompt += " State the exact verification passkey and then write two short factual sentences about GPU memory bandwidth.";

    const BenchSample s = run_streaming_chat_request(ep, opt, prompt, 96, 0);
    if (!s.error.empty() || s.text.empty()) return res;
    res.niah_pass = s.text.find(passkey) != std::string::npos || s.text.find(std::to_string(code)) != std::string::npos;
    res.coherence_pass = !has_degenerate_loop(s.text);
    return res;
}

std::string make_uuid_v4() {
    std::array<uint8_t, 16> b{};
    std::random_device rd;
    for (size_t i = 0; i < 16; i += 4) {
        const uint32_t v = rd();
        b[i] = static_cast<uint8_t>(v & 0xFFu);
        b[i + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        b[i + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        b[i + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    }
    b[6] = static_cast<uint8_t>((b[6] & 0x0Fu) | 0x40u);
    b[8] = static_cast<uint8_t>((b[8] & 0x3Fu) | 0x80u);
    char out[37];
    std::snprintf(out, sizeof(out),
                  "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                  b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                  b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
    return out;
}

std::string iso_utc_now() {
    const std::time_t now = std::time(nullptr);
    std::tm tm_utc{};
    ::gmtime_r(&now, &tm_utc);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
    return buf;
}

std::string read_first_line(const char* path) {
    std::ifstream f(path);
    std::string line;
    if (f && std::getline(f, line)) return line;
    return {};
}

std::string detect_os_pretty() {
    std::ifstream f("/etc/os-release");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("PRETTY_NAME=", 0) == 0) {
            std::string v = line.substr(12);
            if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
            return sanitize_plain_line(v, 120);
        }
    }
    return "Linux";
}

std::string detect_cpu_name() {
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("model name", 0) == 0 || line.rfind("Hardware", 0) == 0) {
            const size_t colon = line.find(':');
            if (colon != std::string::npos) return sanitize_plain_line(line.substr(colon + 1), 160);
        }
    }
    return "x86_64";
}

std::string detect_kernel_release() {
    struct utsname u{};
    if (::uname(&u) == 0) return sanitize_plain_line(u.release, 120);
    return "unknown";
}

std::string detect_xe_driver() {
    for (const char* p : {"/sys/module/xe/version", "/sys/module/i915/version"}) {
        const std::string v = read_first_line(p);
        if (!v.empty()) return sanitize_plain_line(v, 100);
    }
    return "xe";
}

double detect_ram_gib() {
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long psize = ::sysconf(_SC_PAGESIZE);
    if (pages > 0 && psize > 0) {
        const double gib = (static_cast<double>(pages) * static_cast<double>(psize)) / (1024.0 * 1024.0 * 1024.0);
        return std::max(1.0, std::round(gib * 100.0) / 100.0);
    }
    return 16.0;
}

double known_vram_from_name(const std::string& name) {
    const std::string low = to_lower(name);
    if (low.find("b70") != std::string::npos || low.find("b65") != std::string::npos) return 32.0;
    if (low.find("b60") != std::string::npos) return 24.0;
    if (low.find("b50") != std::string::npos) return 16.0;
    if (low.find("b580") != std::string::npos) return 12.0;
    if (low.find("b570") != std::string::npos) return 10.0;
    return 0.0;
}

std::string infer_quantization(const std::string& model_id) {
    const std::string low = to_lower(model_id);
    if (low.find("exl3") != std::string::npos) return "exl3-mul1";
    if (low.find("w4a8") != std::string::npos || low.find("int4") != std::string::npos) return "w4a8-qat";
    if (low.find("mxfp4") != std::string::npos) return "mxfp4";
    if (low.find("xebit") != std::string::npos) return "xebit";
    if (low.find("fp8") != std::string::npos) return "fp8";
    return "native";
}

std::string fmt_num(double v, int digits = 4) {
    if (!std::isfinite(v)) return "0";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", digits, v);
    return buf;
}

std::string fmt_pair_json(const std::vector<double>& vals, bool nullable) {
    if (vals.empty() && nullable) return "{\"p50\":null,\"p95\":null}";
    const double p50 = percentile(vals, 0.50);
    const double p95 = std::max(p50, percentile(vals, 0.95));
    return "{\"p50\":" + fmt_num(p50) + ",\"p95\":" + fmt_num(p95) + "}";
}

std::string build_profile_payload_json(
    const BenchOptions& opt,
    int concurrency,
    int prompt_target,
    int output_target,
    int measured_requests,
    const std::vector<BenchSample>& samples,
    double wall_s,
    const ViabilityResult& viability,
    const std::string& challenge_id = {},
    const std::string& challenge_token = {}) {
    int ok_cnt = 0, fail_cnt = 0;
    int64_t total_in = 0, total_out = 0;
    std::vector<double> ttfts, tpots, e2es, itls;
    for (const auto& s : samples) {
        if (s.error.empty()) {
            ++ok_cnt;
            total_in += s.prompt_tokens;
            total_out += s.output_tokens;
            ttfts.push_back(s.ttft_ms);
            tpots.push_back(s.tpot_ms);
            e2es.push_back(s.e2e_ms);
            itls.push_back(s.itl_ms);
        } else {
            ++fail_cnt;
        }
    }
    const double safe_wall = std::max(0.001, wall_s);
    const bool nullable = (ok_cnt == 0);
    const std::string prof_id = "p" + std::to_string(prompt_target) + "-g" + std::to_string(output_target) +
                                "-c" + std::to_string(concurrency) + "-v1";

    std::string j = "{";
    j += "\"schema_version\":" + json_escape(kSchemaVersion);
    if (!challenge_id.empty() && !challenge_token.empty()) {
        j += ",\"challenge\":{\"id\":" + json_escape(challenge_id) + ",\"token\":" + json_escape(challenge_token) + "}";
    }
    j += ",\"runner\":{\"name\":" + json_escape(kRunnerName) +
         ",\"version\":" + json_escape(kRunnerVersion) +
         ",\"run_id\":" + json_escape(make_uuid_v4()) +
         ",\"started_at\":" + json_escape(iso_utc_now()) +
         ",\"duration_s\":" + fmt_num(safe_wall) + "}";
    j += ",\"engine\":{\"name\":\"xe-serve\",\"version\":" +
         json_escape(sanitize_plain_line(opt.engine_version, 80, XE_SERVE_VERSION)) +
         ",\"api\":\"openai-chat\"}";
    j += ",\"hardware\":{\"gpu_vendor\":\"Intel\""
         ",\"gpu_model\":" + json_escape(sanitize_plain_line(opt.gpu_model, 100, "Intel Arc GPU")) +
         ",\"gpu_count\":" + std::to_string(std::clamp(opt.gpu_count > 0 ? opt.gpu_count : 1, 1, 16)) +
         ",\"vram_gib_per_gpu\":" + fmt_num(std::clamp(opt.vram_gib > 0.0 ? opt.vram_gib : 16.0, 1.0, 192.0), 2) +
         ",\"driver\":" + json_escape(detect_xe_driver()) +
         ",\"kernel\":" + json_escape(detect_kernel_release()) +
         ",\"os\":" + json_escape(detect_os_pretty()) +
         ",\"cpu\":" + json_escape(detect_cpu_name()) +
         ",\"ram_gib\":" + fmt_num(detect_ram_gib(), 2) +
         ",\"power_limit_w\":" + (opt.power_limit_w ? fmt_num(*opt.power_limit_w, 1) : std::string("null")) + "}";
    j += ",\"model\":{\"id\":" + json_escape(sanitize_plain_line(opt.model, 240, "xe-serve-model")) +
         ",\"revision\":" + json_escape(sanitize_plain_line(opt.model_revision, 120, "main")) +
         ",\"quantization\":" + json_escape(sanitize_plain_line(opt.quantization, 80, "native")) +
         ",\"dtype\":" + json_escape(sanitize_plain_line(opt.dtype, 40, "bf16")) + "}";
    j += ",\"profile\":{\"id\":" + json_escape(prof_id) +
         ",\"mode\":\"closed-loop\""
         ",\"concurrency\":" + std::to_string(concurrency) +
         ",\"prompt_target_tokens\":" + std::to_string(prompt_target) +
         ",\"output_target_tokens\":" + std::to_string(output_target) +
         ",\"warmup_requests\":" + std::to_string(opt.warmups) +
         ",\"measured_requests\":" + std::to_string(measured_requests) +
         ",\"stream\":true"
         ",\"temperature\":" + fmt_num(opt.temperature, 4) +
         ",\"seed\":" + std::to_string(std::clamp(opt.seed, 0, 2147483647)) + "}";
    j += ",\"aggregate\":{\"successful_requests\":" + std::to_string(ok_cnt) +
         ",\"failed_requests\":" + std::to_string(fail_cnt) +
         ",\"wall_time_s\":" + fmt_num(safe_wall) +
         ",\"request_throughput_rps\":" + fmt_num(static_cast<double>(ok_cnt) / safe_wall, 6) +
         ",\"input_tokens_per_s\":" + fmt_num(static_cast<double>(total_in) / safe_wall, 6) +
         ",\"output_tokens_per_s\":" + fmt_num(static_cast<double>(total_out) / safe_wall, 6) +
         ",\"total_tokens_per_s\":" + fmt_num(static_cast<double>(total_in + total_out) / safe_wall, 6) +
         ",\"ttft_ms\":" + fmt_pair_json(ttfts, nullable) +
         ",\"tpot_ms\":" + fmt_pair_json(tpots, nullable) +
         ",\"e2e_ms\":" + fmt_pair_json(e2es, nullable) +
         ",\"inter_token_latency_ms\":" + fmt_pair_json(itls, nullable) + "}";

    j += ",\"samples\":[";
    for (size_t i = 0; i < samples.size(); ++i) {
        if (i > 0) j.push_back(',');
        const auto& s = samples[i];
        j += "{\"index\":" + std::to_string(s.index) +
             ",\"prompt_tokens\":" + std::to_string(std::max(0, s.prompt_tokens)) +
             ",\"output_tokens\":" + std::to_string(std::max(0, s.output_tokens));
        if (s.error.empty()) {
            j += ",\"ttft_ms\":" + fmt_num(s.ttft_ms) +
                 ",\"e2e_ms\":" + fmt_num(s.e2e_ms) +
                 ",\"tpot_ms\":" + fmt_num(s.tpot_ms) +
                 ",\"inter_token_latency_ms\":" + fmt_num(s.itl_ms) +
                 ",\"error\":null}";
        } else {
            j += ",\"ttft_ms\":null,\"e2e_ms\":null,\"tpot_ms\":null,\"inter_token_latency_ms\":null"
                 ",\"error\":" + json_escape(sanitize_plain_line(s.error, 120, "failed")) + "}";
        }
    }
    j += "]";

    std::vector<std::string> qv_fields;
    if (opt.effective_bpw) qv_fields.push_back("\"effective_bpw\":" + fmt_num(*opt.effective_bpw, 2));
    if (!opt.topology.empty()) qv_fields.push_back("\"topology\":" + json_escape(opt.topology));
    if (!opt.kv_quant.empty()) qv_fields.push_back("\"kv_quant\":" + json_escape(opt.kv_quant));
    if (!opt.drafter.empty()) qv_fields.push_back("\"drafter\":" + json_escape(sanitize_plain_line(opt.drafter, 80)));
    if (opt.accept_rate_pct) qv_fields.push_back("\"accept_rate_pct\":" + fmt_num(*opt.accept_rate_pct, 2));
    if (opt.vram_cap_sim) qv_fields.push_back("\"vram_cap_sim\":true");
    if (opt.kl_vs_bf16) qv_fields.push_back("\"kl_vs_bf16\":" + fmt_num(*opt.kl_vs_bf16, 4));
    if (viability.ran) {
        qv_fields.push_back(std::string("\"coherence_pass\":") + (viability.coherence_pass ? "true" : "false"));
        qv_fields.push_back(std::string("\"niah_pass\":") + (viability.niah_pass ? "true" : "false"));
    }
    if (!qv_fields.empty()) {
        j += ",\"quant_viability\":{";
        for (size_t i = 0; i < qv_fields.size(); ++i) {
            if (i > 0) j.push_back(',');
            j += qv_fields[i];
        }
        j += "}";
    }

    if (!opt.credit.empty()) {
        j += ",\"credit\":{\"display_name\":" + json_escape(sanitize_plain_line(opt.credit, 80)) +
             ",\"url\":" + (opt.credit_url.empty() ? std::string("null") : json_escape(opt.credit_url)) + "}";
    } else {
        j += ",\"credit\":null";
    }
    j += "}";
    return j;
}

struct HealthDeviceHint {
    std::string gpu_model;
    int gpu_count = 0;
    std::string topology;
};

HealthDeviceHint parse_health_device_hint(const std::string& raw_dev) {
    HealthDeviceHint h;
    const std::string dev = sanitize_plain_line(raw_dev, 160, "");
    if (dev.empty()) return h;
    const std::string low = to_lower(dev);

    // Parse " x<N>" suffix emitted by multi-GPU serve paths (e.g. "... x2 (TP=2)", "tp2 x2", "pipeline x3")
    size_t x_cut = std::string::npos;
    for (size_t pos = 0; (pos = low.find(" x", pos)) != std::string::npos; pos += 2) {
        size_t p = pos + 2;
        int n = 0;
        while (p < low.size() && std::isdigit(static_cast<unsigned char>(low[p]))) {
            n = n * 10 + (low[p] - '0');
            ++p;
        }
        if (n >= 1 && n <= 16 && (p == low.size() || low[p] == ' ' || low[p] == '(')) {
            h.gpu_count = n;
            x_cut = pos;
            break;
        }
    }

    if (low.find("tp=4") != std::string::npos || low.find("tp4") != std::string::npos) h.topology = "tp4";
    else if (low.find("tp=2") != std::string::npos || low.find("tp2") != std::string::npos) h.topology = "tp2";
    else if (low.find("ep=2") != std::string::npos || low.find("ep2") != std::string::npos) h.topology = "ep2";
    else if (low.find("pipeline") != std::string::npos || low.find("pp=") != std::string::npos) h.topology = "pp_auto";

    const std::string prefix = sanitize_plain_line(x_cut != std::string::npos ? dev.substr(0, x_cut) : dev, 100, "");
    const std::string low_prefix = to_lower(prefix);
    if (!prefix.empty() && low_prefix != "pipeline" && low_prefix != "tp2" && low_prefix != "tp4" && low_prefix != "ep2") {
        h.gpu_model = prefix;
        if (h.gpu_count <= 0) h.gpu_count = 1;
        if (h.topology.empty() && h.gpu_count == 1) h.topology = "1x";
    }
    return h;
}

// URL-encode a query parameter value (RFC 3986 unreserved characters pass through).
std::string url_encode_query(const std::string& s) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(s.size() * 2);
    for (unsigned char c : s) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
            c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(kHex[(c >> 4) & 0xF]);
            out.push_back(kHex[c & 0xF]);
        }
    }
    return out;
}

// Run curl via fork+execvp (strict argv array, zero shell, body sent on stdin) for HTTPS /api/v1 calls.
std::string curl_request_json(const std::string& url,
                              const std::string& method,
                              const std::string& body_in,
                              const std::vector<std::string>& extra_headers = {},
                              int max_time_s = 45) {
    const bool is_https = url.rfind("https://", 0) == 0;
    int in_pipe[2] = {-1, -1};
    int out_pipe[2] = {-1, -1};
    if (::pipe(in_pipe) != 0) throw std::runtime_error("pipe() failed");
    if (::pipe(out_pipe) != 0) {
        ::close(in_pipe[0]);
        ::close(in_pipe[1]);
        throw std::runtime_error("pipe() failed");
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        throw std::runtime_error("fork() failed");
    }
    if (pid == 0) {
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        const std::string ua = std::string(kRunnerName) + "/" + kRunnerVersion;
        const std::string max_t = std::to_string(std::clamp(max_time_s, 2, 120));
        std::vector<const char*> args = {
            "curl", "-sSL", "--max-time", max_t.c_str(),
            "-w", "\n%{http_code}",
            "-X", method.c_str(),
            "-A", ua.c_str(),
            "-H", "Accept: application/json"
        };
        if (is_https) {
            args.push_back("--proto");
            args.push_back("=https");
            args.push_back("--tlsv1.2");
        }
        for (const auto& h : extra_headers) {
            args.push_back("-H");
            args.push_back(h.c_str());
        }
        if (!body_in.empty()) {
            args.push_back("-H");
            args.push_back("Content-Type: application/json");
            args.push_back("--data-binary");
            args.push_back("@-");
        }
        args.push_back(url.c_str());
        args.push_back(nullptr);
        ::execvp("curl", const_cast<char* const*>(args.data()));
        _exit(127);
    }
    ::close(in_pipe[0]);
    ::close(out_pipe[1]);
    if (!body_in.empty()) {
        size_t off = 0;
        while (off < body_in.size()) {
            const ssize_t n = ::write(in_pipe[1], body_in.data() + off, body_in.size() - off);
            if (n <= 0) break;
            off += static_cast<size_t>(n);
        }
    }
    ::close(in_pipe[1]);

    std::string resp;
    char buf[4096];
    for (;;) {
        const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
        if (resp.size() > 1024 * 1024) break;
    }
    ::close(out_pipe[0]);
    int status = 0;
    ::waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        throw std::runtime_error("curl transport failed (exit " +
                                 std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : -1) + ")");
    }
    const size_t nl = resp.rfind('\n');
    int http_code = 0;
    std::string body = resp;
    if (nl != std::string::npos) {
        http_code = std::atoi(resp.c_str() + nl + 1);
        body = resp.substr(0, nl);
    }
    if (http_code < 200 || http_code >= 300) {
        std::string detail;
        try {
            const JsonVal ej = JsonParser::parse_document(body);
            if (ej.has("error") && ej.at("error").type == JsonVal::String) detail = ej.at("error").as_str();
        } catch (...) {}
        if (detail.empty()) detail = sanitize_plain_line(body, 160, "request rejected");
        throw std::runtime_error("HTTP " + std::to_string(http_code) + ": " + detail);
    }
    return body;
}

void print_bench_help() {
    std::fprintf(stderr,
        "Usage: xe-serve bench [options]\n\n"
        "Native C++20 Intel Arc benchmark & quant-viability client for https://xecores.com/results.\n"
        "Enforces real sampling (temperature > 0), auto-discovers model/version/GPU from /health,\n"
        "runs deterministic passkey NIAH + coherence checks, and writes xecores-results.json locally.\n"
        "Nothing is uploaded unless --submit is explicitly passed.\n\n"
        "Options:\n"
        "  --endpoint <url>            Local xe-serve base URL (default: http://127.0.0.1:8000/v1)\n"
        "  --api-key <key>             Bearer key for local server (defaults to OPENAI_API_KEY; never uploaded)\n"
        "  --model <id>                Served model name (auto-detected from /health when omitted)\n"
        "  --model-revision <rev>      Checkpoint revision or tag (default: main)\n"
        "  --quantization <tag>        Quant tag, e.g. exl3-mul1, w4a8-qat, mxfp4, xebit (auto-inferred if omitted)\n"
        "  --dtype <dtype>             Compute/activation dtype (default: bf16)\n"
        "  --concurrency <csv>         Profiles from c1,c2,c4,c8,c16,c32 (default: c1)\n"
        "  --prompt-tokens <csv>       Target prompt token lengths (default: 4096)\n"
        "  --output-tokens <csv>       Target output token lengths (default: 128)\n"
        "  --warmups <N>               Warmup requests per profile (default: 2)\n"
        "  --requests-per-worker <N>   Measured requests per concurrent worker, 1..8 (default: 3)\n"
        "  --temperature <T>           Sampling temperature, >0 and <=2 (default: 1.0; greedy 0 rejected)\n"
        "  --seed <N>                  Base RNG seed (default: 42)\n"
        "  --ignore-eos                Request full output length\n"
        "  --topology <mode>           1x | tp2 | tp4 | pp_auto | ep2\n"
        "  --kv-quant <fmt>            bf16 | int8 | int4 | k8v4 | manifold_2b | manifold_s4d2b | manifold_3b..5b\n"
        "  --drafter <name>            Drafter tag, e.g. none, mtp-k2, dflash2-k15, glimpse-v1, dspark-k5\n"
        "  --accept-rate-pct <0..100>  Optional speculative acceptance percentage\n"
        "  --effective-bpw <1..16>     Optional effective decoder bits-per-weight\n"
        "  --kl-vs-bf16 <0..10>        Optional KL divergence vs BF16 reference\n"
        "  --vram-cap-sim              Label run as a --vram-cap simulation rather than native silicon\n"
        "  --check-viability           Run passkey NIAH + non-loop coherence probe (default: ON)\n"
        "  --no-check-viability        Skip the viability probe\n"
        "  --check-coverage            Check xecores.com for missing coverage on your hardware (default: ON)\n"
        "  --no-check-coverage         Skip the pre-run hardware coverage lookup\n"
        "  --gpu-model <name>          Override auto-detected Intel GPU name\n"
        "  --gpu-count <1..16>         Override auto-detected GPU count\n"
        "  --vram-gib <GiB>            Override per-GPU VRAM capacity in GiB\n"
        "  --power-limit-w <W>         Optional per-GPU power limit in watts\n"
        "  --credit <handle>           Optional public display handle\n"
        "  --credit-url <https://...>  Optional public HTTPS profile URL (requires --credit)\n"
        "  --hf-auth                   Verify human identity via HF_TOKEN env var on --submit (never saved to JSON)\n"
        "  --hf-token <tok>            Explicit Hugging Face token for human verification on --submit (never saved)\n"
        "  --output <file.json>        Local JSON receipt path (default: xecores-results.json)\n"
        "  --submit                    Submit completed profile(s) to https://xecores.com/results\n"
        "  --api-base <https://...>    Override API base URL (default: https://xecores.com/api/v1)\n");
}

} // namespace

BenchOptions parse_bench_args(int argc, char** argv, bool& out_help) {
    out_help = false;
    BenchOptions opt;
    if (const char* env_key = std::getenv("OPENAI_API_KEY"); env_key && *env_key) {
        opt.api_key = env_key;
    }
    auto need = [&](int& i, const char* flag) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(std::string("Missing value for ") + flag);
        return argv[++i];
    };

    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") { out_help = true; return opt; }
        if (a == "run") continue;
        if (a == "--endpoint") opt.endpoint = need(i, "--endpoint");
        else if (a == "--api-key") opt.api_key = need(i, "--api-key");
        else if (a == "--model") opt.model = need(i, "--model");
        else if (a == "--model-revision") opt.model_revision = need(i, "--model-revision");
        else if (a == "--quantization") opt.quantization = need(i, "--quantization");
        else if (a == "--dtype") opt.dtype = need(i, "--dtype");
        else if (a == "--engine-version") opt.engine_version = need(i, "--engine-version");
        else if (a == "--concurrency") opt.concurrencies = parse_concurrencies(need(i, "--concurrency"));
        else if (a == "--prompt-tokens") opt.prompt_tokens = parse_int_csv(need(i, "--prompt-tokens"), "--prompt-tokens", 1, kMaxPromptTokens);
        else if (a == "--output-tokens") opt.output_tokens = parse_int_csv(need(i, "--output-tokens"), "--output-tokens", 1, kMaxOutputTokens);
        else if (a == "--warmups") opt.warmups = std::stoi(need(i, "--warmups"));
        else if (a == "--requests-per-worker") opt.requests_per_worker = std::stoi(need(i, "--requests-per-worker"));
        else if (a == "--timeout") opt.timeout_s = std::stod(need(i, "--timeout"));
        else if (a == "--temperature") opt.temperature = std::stod(need(i, "--temperature"));
        else if (a == "--seed") opt.seed = std::stoi(need(i, "--seed"));
        else if (a == "--ignore-eos") opt.ignore_eos = true;
        else if (a == "--check-viability") opt.check_viability = true;
        else if (a == "--no-check-viability") opt.check_viability = false;
        else if (a == "--check-coverage") opt.check_coverage = true;
        else if (a == "--no-check-coverage") opt.check_coverage = false;
        else if (a == "--hf-auth") opt.hf_auth = true;
        else if (a == "--hf-token") { opt.hf_token = need(i, "--hf-token"); opt.hf_auth = true; }
        else if (a == "--submit") opt.submit = true;
        else if (a == "--vram-cap-sim") opt.vram_cap_sim = true;
        else if (a == "--gpu-model") opt.gpu_model = need(i, "--gpu-model");
        else if (a == "--gpu-count") opt.gpu_count = std::stoi(need(i, "--gpu-count"));
        else if (a == "--vram-gib") opt.vram_gib = std::stod(need(i, "--vram-gib"));
        else if (a == "--power-limit-w") opt.power_limit_w = std::stod(need(i, "--power-limit-w"));
        else if (a == "--topology") opt.topology = need(i, "--topology");
        else if (a == "--kv-quant") opt.kv_quant = need(i, "--kv-quant");
        else if (a == "--drafter") opt.drafter = need(i, "--drafter");
        else if (a == "--accept-rate-pct") opt.accept_rate_pct = std::stod(need(i, "--accept-rate-pct"));
        else if (a == "--effective-bpw") opt.effective_bpw = std::stod(need(i, "--effective-bpw"));
        else if (a == "--kl-vs-bf16") opt.kl_vs_bf16 = std::stod(need(i, "--kl-vs-bf16"));
        else if (a == "--credit") opt.credit = need(i, "--credit");
        else if (a == "--credit-url") opt.credit_url = need(i, "--credit-url");
        else if (a == "--api-base") opt.api_base = need(i, "--api-base");
        else if (a == "--output") opt.output_path = need(i, "--output");
        else throw std::invalid_argument("Unknown xe-serve bench option: " + a);
    }
    // Every flag above is copied into opt; hide --api-key / --hf-token from /proc/<pid>/cmdline.
    xe2::mask_secret_argv(argc, argv);

    (void)parse_http_endpoint(opt.endpoint);
    validate_api_base(opt.api_base);

    if (!std::isfinite(opt.temperature) || opt.temperature <= 0.0 || opt.temperature > 2.0) {
        throw std::invalid_argument("xe-serve benchmark submissions require real sampling (--temperature > 0 and <= 2.0)");
    }
    if (opt.warmups < 0 || opt.warmups > 128) throw std::invalid_argument("--warmups must be between 0 and 128");
    if (opt.requests_per_worker < 1 || opt.requests_per_worker > 8) {
        throw std::invalid_argument("--requests-per-worker must be between 1 and 8");
    }
    if (opt.timeout_s < 1.0 || opt.timeout_s > 86400.0) throw std::invalid_argument("--timeout must be between 1 and 86400");
    if (opt.seed < 0) throw std::invalid_argument("--seed must be non-negative");
    if (opt.gpu_count != 0 && (opt.gpu_count < 1 || opt.gpu_count > 16)) {
        throw std::invalid_argument("--gpu-count must be between 1 and 16");
    }
    if (opt.vram_gib != 0.0 && (opt.vram_gib < 1.0 || opt.vram_gib > 192.0)) {
        throw std::invalid_argument("--vram-gib must be between 1 and 192");
    }
    if (opt.power_limit_w && (*opt.power_limit_w < 1.0 || *opt.power_limit_w > 2000.0)) {
        throw std::invalid_argument("--power-limit-w must be between 1 and 2000");
    }
    if (!opt.topology.empty() && !kSupportedTopologies.count(opt.topology)) {
        throw std::invalid_argument("--topology must be one of 1x, tp2, tp4, pp_auto, ep2");
    }
    if (!opt.kv_quant.empty() && !kSupportedKvQuants.count(opt.kv_quant)) {
        throw std::invalid_argument("Unsupported --kv-quant value");
    }
    if (!opt.drafter.empty() && opt.drafter.size() > 80) {
        throw std::invalid_argument("--drafter must be 1..80 characters");
    }
    if (opt.effective_bpw && (*opt.effective_bpw < 1.0 || *opt.effective_bpw > 16.0)) {
        throw std::invalid_argument("--effective-bpw must be between 1.0 and 16.0");
    }
    if (opt.accept_rate_pct && (*opt.accept_rate_pct < 0.0 || *opt.accept_rate_pct > 100.0)) {
        throw std::invalid_argument("--accept-rate-pct must be between 0 and 100");
    }
    if (opt.kl_vs_bf16 && (*opt.kl_vs_bf16 < 0.0 || *opt.kl_vs_bf16 > 10.0)) {
        throw std::invalid_argument("--kl-vs-bf16 must be between 0 and 10");
    }
    if (!opt.credit_url.empty()) {
        if (opt.credit.empty()) throw std::invalid_argument("--credit-url requires --credit");
        if (opt.credit_url.rfind("https://", 0) != 0) throw std::invalid_argument("--credit-url must start with https://");
    }
    return opt;
}

int run_xecores_bench_subcommand(
    int argc,
    char** argv,
    std::function<std::vector<DetectedBenchGpu>()> probe_gpus) {
    bool show_help = false;
    BenchOptions opt;
    try {
        opt = parse_bench_args(argc, argv, show_help);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[bench] error: %s\n", e.what());
        return 2;
    }
    if (show_help) {
        print_bench_help();
        return 0;
    }
    std::signal(SIGPIPE, SIG_IGN);

    const ParsedHttpUrl ep = parse_http_endpoint(opt.endpoint);

    // 1. Auto-discover model, engine_version, and server device info from GET /health and GET /v1/models
    try {
        const auto h = http_get_json(ep, root_path_for(ep, "/health"), opt.api_key, 5.0);
        if (h.status == 200 && !h.body.empty()) {
            const JsonVal j = JsonParser::parse_document(h.body);
            if (opt.model.empty() && j.has("model") && j.at("model").type == JsonVal::String) {
                opt.model = j.at("model").as_str();
            }
            if (opt.engine_version.empty() && j.has("version") && j.at("version").type == JsonVal::String) {
                opt.engine_version = j.at("version").as_str();
            }
            if (j.has("device") && j.at("device").type == JsonVal::String) {
                const HealthDeviceHint hint = parse_health_device_hint(j.at("device").as_str());
                if (opt.gpu_model.empty() && !hint.gpu_model.empty()) opt.gpu_model = hint.gpu_model;
                if (opt.gpu_count <= 0 && hint.gpu_count > 0) opt.gpu_count = hint.gpu_count;
                if (opt.topology.empty() && !hint.topology.empty()) opt.topology = hint.topology;
            }
        }
    } catch (...) {}

    if (opt.model.empty()) {
        try {
            const std::string mpath = (ep.base_path.size() >= 3 && ep.base_path.substr(ep.base_path.size() - 3) == "/v1")
                                          ? (ep.base_path + "/models")
                                          : (ep.base_path + "/v1/models");
            const auto m = http_get_json(ep, mpath, opt.api_key, 5.0);
            if (m.status == 200 && !m.body.empty()) {
                const JsonVal j = JsonParser::parse_document(m.body);
                if (j.has("data") && j.at("data").type == JsonVal::Array && !j.at("data").arr.empty()) {
                    const auto& first = j.at("data").arr[0];
                    if (first.has("id") && first.at("id").type == JsonVal::String) opt.model = first.at("id").as_str();
                }
            }
        } catch (...) {}
    }

    if (opt.model.empty()) {
        std::fprintf(stderr, "[bench] could not auto-detect served model from %s; pass --model <id> (and ensure xe-serve serve is running)\n",
                     opt.endpoint.c_str());
        return 2;
    }
    if (opt.engine_version.empty()) opt.engine_version = XE_SERVE_VERSION;
    if (opt.quantization.empty()) opt.quantization = infer_quantization(opt.model);

    // 2. Auto-detect local Intel Arc GPU(s) when not overridden
    if (probe_gpus && (opt.gpu_model.empty() || opt.gpu_count <= 0 || opt.vram_gib <= 0.0)) {
        try {
            const auto gpus = probe_gpus();
            if (!gpus.empty()) {
                if (opt.gpu_model.empty()) opt.gpu_model = gpus.front().name;
                if (opt.gpu_count <= 0) opt.gpu_count = static_cast<int>(gpus.size());
                if (opt.vram_gib <= 0.0 && gpus.front().vram_bytes > 0) {
                    opt.vram_gib = std::round((static_cast<double>(gpus.front().vram_bytes) / 1073741824.0) * 100.0) / 100.0;
                }
            }
        } catch (...) {}
    }
    if (opt.gpu_model.empty()) opt.gpu_model = "Intel Arc GPU";
    if (opt.gpu_model.find("Intel") == std::string::npos && opt.gpu_model.find("intel") == std::string::npos) {
        opt.gpu_model = "Intel " + opt.gpu_model;
    }
    if (opt.gpu_count <= 0) opt.gpu_count = 1;
    if (opt.vram_gib <= 0.0) {
        const double kv = known_vram_from_name(opt.gpu_model);
        opt.vram_gib = kv > 0.0 ? kv : 16.0;
    }

    std::string api_base = opt.api_base;
    while (!api_base.empty() && api_base.back() == '/') api_base.pop_back();

    // 2b. Optional pre-run hardware coverage check against xecores.com (5s timeout, offline-safe)
    if (opt.check_coverage) {
        try {
            const std::string qurl = api_base + "/results?engine=xe-serve&model=" +
                                     url_encode_query(opt.model) + "&gpu_model=" +
                                     url_encode_query(opt.gpu_model);
            const std::string raw = curl_request_json(qurl, "GET", "", {}, 5);
            const JsonVal root = JsonParser::parse_document(raw);
            const std::vector<JsonVal>* items = nullptr;
            if (root.type == JsonVal::Array) {
                items = &root.arr;
            } else if (root.type == JsonVal::Object && root.has("results") && root.at("results").type == JsonVal::Array) {
                items = &root.at("results").arr;
            }
            int matches = 0;
            const std::string want_gpu = to_lower(opt.gpu_model);
            const std::string want_model = to_lower(opt.model);
            if (items) {
                for (const auto& it : *items) {
                    if (it.type != JsonVal::Object) continue;
                    int gc = 1;
                    std::string gm, mid;
                    if (it.has("hardware") && it.at("hardware").type == JsonVal::Object) {
                        const auto& hw = it.at("hardware");
                        if (hw.has("gpu_count") && hw.at("gpu_count").type == JsonVal::Number) {
                            gc = static_cast<int>(std::llround(hw.at("gpu_count").num));
                        }
                        if (hw.has("gpu_model") && hw.at("gpu_model").type == JsonVal::String) {
                            gm = to_lower(hw.at("gpu_model").as_str());
                        }
                    }
                    if (it.has("model") && it.at("model").type == JsonVal::Object &&
                        it.at("model").has("id") && it.at("model").at("id").type == JsonVal::String) {
                        mid = to_lower(it.at("model").at("id").as_str());
                    }
                    if (gc == opt.gpu_count &&
                        (gm.empty() || gm.find(want_gpu) != std::string::npos || want_gpu.find(gm) != std::string::npos) &&
                        (mid.empty() || mid.find(want_model) != std::string::npos || want_model.find(mid) != std::string::npos)) {
                        ++matches;
                    }
                }
            }
            if (matches == 0) {
                std::fprintf(stdout,
                             "[bench] Coverage gap: no published benchmark yet for '%s' on %dx %s (%.0f GiB RAM, %s).\n"
                             "        %s\n"
                             "        GitHub fallback: https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml\n",
                             opt.model.c_str(), opt.gpu_count, opt.gpu_model.c_str(),
                             detect_ram_gib(), detect_cpu_name().c_str(),
                             opt.submit ? "Will submit this verified run to xecores.com when complete."
                                        : "Re-run with --submit (add --hf-auth to verify via HF_TOKEN) to submit to xecores.com.");
            } else {
                std::fprintf(stdout, "[bench] Coverage check: %d published receipt(s) found for '%s' on %dx %s.\n",
                             matches, opt.model.c_str(), opt.gpu_count, opt.gpu_model.c_str());
            }
            std::fflush(stdout);
        } catch (...) {
            // Offline or API unreachable: never block local benchmarking.
        }
    }

    // Resolve optional Hugging Face token strictly when user opted in (--hf-auth / --hf-token).
    // Never persisted to JSON receipts or printed to stdout/stderr.
    std::string hf_tok;
    if (opt.hf_auth) {
        hf_tok = opt.hf_token;
        if (hf_tok.empty()) {
            if (const char* env_hf = std::getenv("HF_TOKEN"); env_hf && *env_hf) hf_tok = env_hf;
        }
        if (hf_tok.empty()) {
            std::fprintf(stderr, "[bench] warning: --hf-auth requested but HF_TOKEN is unset; submitting without HF verification\n");
        } else {
            for (unsigned char c : hf_tok) {
                if (c <= 0x20 || c == 0x7f) {
                    std::fprintf(stderr, "[bench] error: invalid control/whitespace character in HF token\n");
                    return 2;
                }
            }
        }
    }

    // 3. Optional deterministic NIAH + non-loop coherence viability probe
    ViabilityResult viability;
    if (opt.check_viability) {
        std::fprintf(stdout, "[viability] Running deterministic passkey NIAH + non-loop coherence check...\n");
        std::fflush(stdout);
        viability = run_viability_probe(ep, opt);
        std::fprintf(stdout, "  coherence_pass=%s · niah_pass=%s\n",
                     viability.coherence_pass ? "true" : "false",
                     viability.niah_pass ? "true" : "false");
        std::fflush(stdout);
    }

    // 4. Execute closed-loop streaming profiles
    std::vector<std::string> profile_jsons;
    const size_t total_profiles = opt.prompt_tokens.size() * opt.output_tokens.size() * opt.concurrencies.size();
    size_t prof_idx = 0;
    bool all_ok = true;

    for (int pt : opt.prompt_tokens) {
        for (int ot : opt.output_tokens) {
            for (int conc : opt.concurrencies) {
                ++prof_idx;
                const int measured = conc * opt.requests_per_worker;
                std::fprintf(stdout, "[%zu/%zu] p%d-g%d-c%d-v1: %d measured requests (temp=%.2f)\n",
                             prof_idx, total_profiles, pt, ot, conc, measured, opt.temperature);
                std::fflush(stdout);

                for (int w = 0; w < opt.warmups; ++w) {
                    const BenchSample ws = run_streaming_chat_request(
                        ep, opt, deterministic_prompt(std::min(pt, 256), opt.seed, -(w + 1)), std::min(ot, 16), -(w + 1));
                    if (!ws.error.empty()) {
                        std::fprintf(stderr, "  warmup failed: %s\n", ws.error.c_str());
                        return 2;
                    }
                }

                std::vector<BenchSample> samples(static_cast<size_t>(measured));
                std::atomic<int> next_idx{0};
                const auto t_start = std::chrono::steady_clock::now();
                std::vector<std::thread> workers;
                workers.reserve(static_cast<size_t>(conc));
                for (int w = 0; w < conc; ++w) {
                    workers.emplace_back([&]() {
                        for (;;) {
                            const int idx = next_idx.fetch_add(1);
                            if (idx >= measured) break;
                            samples[static_cast<size_t>(idx)] = run_streaming_chat_request(
                                ep, opt, deterministic_prompt(pt, opt.seed, idx), ot, idx);
                        }
                    });
                }
                for (auto& th : workers) th.join();
                const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

                int ok_cnt = 0, fail_cnt = 0;
                int64_t out_toks = 0;
                std::vector<double> ttfts;
                for (const auto& s : samples) {
                    if (s.error.empty()) { ++ok_cnt; out_toks += s.output_tokens; ttfts.push_back(s.ttft_ms); }
                    else { ++fail_cnt; }
                }
                if (ok_cnt == 0) all_ok = false;
                const double out_tps = out_toks / std::max(0.001, wall_s);
                std::fprintf(stdout, "  %d ok · %d failed · %.2f output tok/s · TTFT p50 %.2f ms\n",
                             ok_cnt, fail_cnt, out_tps, percentile(ttfts, 0.50));
                std::fflush(stdout);

                const std::string local_json = build_profile_payload_json(
                    opt, conc, pt, ot, measured, samples, wall_s, viability);
                profile_jsons.push_back(local_json);

                if (opt.submit && ok_cnt > 0) {
                    try {
                        const std::string ch_raw = curl_request_json(api_base + "/challenge", "GET", "");
                        const JsonVal ch = JsonParser::parse_document(ch_raw);
                        const std::string cid = ch.at("id").as_str();
                        const std::string ctok = ch.at("token").as_str();
                        const std::string sub_json = build_profile_payload_json(
                            opt, conc, pt, ot, measured, samples, wall_s, viability, cid, ctok);
                        std::vector<std::string> sub_headers;
                        if (!hf_tok.empty()) sub_headers.push_back("X-HF-Token: " + hf_tok);
                        const std::string res_raw = curl_request_json(api_base + "/results", "POST", sub_json, sub_headers);
                        const JsonVal rj = JsonParser::parse_document(res_raw);
                        const std::string rid = rj.has("id") ? rj.at("id").as_str() : "accepted";
                        const std::string rst = rj.has("status") ? rj.at("status").as_str() : "pending";
                        std::fprintf(stdout, "  submitted: %s · status %s\n", rid.c_str(), rst.c_str());
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "  submission failed: %s; local result kept\n", e.what());
                    }
                }
            }
        }
    }

    // 5. Write local JSON receipt atomically + print SHA-256
    std::string bundle = "{\n  \"runner_version\": \"" + std::string(kRunnerVersion) + "\",\n  \"results\": [\n    ";
    for (size_t i = 0; i < profile_jsons.size(); ++i) {
        if (i > 0) bundle += ",\n    ";
        bundle += profile_jsons[i];
    }
    bundle += "\n  ]\n}\n";

    const std::string tmp_path = opt.output_path + ".tmp." + std::to_string(::getpid());
    {
        const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) {
            std::fprintf(stderr, "[bench] failed to write %s\n", opt.output_path.c_str());
            return 2;
        }
        size_t off = 0;
        while (off < bundle.size()) {
            const ssize_t n = ::write(fd, bundle.data() + off, bundle.size() - off);
            if (n <= 0) { ::close(fd); ::unlink(tmp_path.c_str()); return 2; }
            off += static_cast<size_t>(n);
        }
        ::close(fd);
        if (::rename(tmp_path.c_str(), opt.output_path.c_str()) != 0) {
            ::unlink(tmp_path.c_str());
            std::fprintf(stderr, "[bench] failed to finalize %s\n", opt.output_path.c_str());
            return 2;
        }
    }

    const auto digest = xe2::sha256_bytes(std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(bundle.data()), bundle.size()));
    std::fprintf(stdout, "Saved %zu profile(s) to %s · sha256 %s\n",
                 profile_jsons.size(), opt.output_path.c_str(), xe2::sha256_hex(digest).c_str());
    return all_ok ? 0 : 2;
}

} // namespace xe2::bench
