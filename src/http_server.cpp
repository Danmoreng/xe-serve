#include "http_server.hpp"
#include "json_mini.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>

namespace {

volatile sig_atomic_t g_stop_server = 0;

void handle_signal(int) {
    g_stop_server = 1;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

std::string build_cors_headers(const std::string& cors_origin) {
    if (cors_origin.empty()) return "";
    return "Access-Control-Allow-Origin: " + cors_origin + "\r\n"
           "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
           "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
}

void send_http_json(int fd, int status, const char* status_text, const std::string& body,
                    const std::string& cors_origin) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << build_cors_headers(cors_origin)
        << "Connection: close\r\n\r\n"
        << body;
    send_str(fd, oss.str());
}

void send_http_error(int fd, int status, const char* status_text, const std::string& message,
                     const std::string& cors_origin, const char* type = "invalid_request_error") {
    std::string body = "{\"error\":{\"message\":" + json_escape(message) +
                       ",\"type\":" + json_escape(type) + "}}";
    send_http_json(fd, status, status_text, body, cors_origin);
}

bool send_sse_headers(int fd, const std::string& cors_origin) {
    std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: keep-alive\r\n"
        "X-Accel-Buffering: no\r\n" +
        build_cors_headers(cors_origin) +
        "\r\n";
    return send_str(fd, hdr);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
};

constexpr size_t kMaxHeaderBytes = 64 * 1024;
constexpr size_t kMaxBodyBytes = 16 * 1024 * 1024;
constexpr int kMaxConcurrentConns = 16;

// Returns 0 on success, or HTTP status code (400/413) on error.
int read_http_request(int fd, HttpRequest& req) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return 400;
        raw.append(buf, (size_t)n);
        if (raw.size() > kMaxHeaderBytes) return 413;
        hdr_end = raw.find("\r\n\r\n");
    }

    std::string hdr_block = raw.substr(0, hdr_end);
    std::string rest = raw.substr(hdr_end + 4);

    size_t line_end = hdr_block.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdr_block : hdr_block.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        std::string version;
        if (!(iss >> req.method >> req.path >> version)) return 400;
        size_t qpos = req.path.find('?');
        if (qpos != std::string::npos) req.path = req.path.substr(0, qpos);
    }

    size_t pos = (line_end == std::string::npos) ? hdr_block.size() : line_end + 2;
    while (pos < hdr_block.size()) {
        size_t next = hdr_block.find("\r\n", pos);
        std::string line = (next == std::string::npos) ? hdr_block.substr(pos) : hdr_block.substr(pos, next - pos);
        pos = (next == std::string::npos) ? hdr_block.size() : next + 2;
        size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string k = to_lower_ascii(line.substr(0, colon));
            std::string v = line.substr(colon + 1);
            size_t vs = 0;
            while (vs < v.size() && (v[vs] == ' ' || v[vs] == '\t')) ++vs;
            req.headers[k] = v.substr(vs);
        }
    }

    auto te_it = req.headers.find("transfer-encoding");
    bool is_chunked = (te_it != req.headers.end() && to_lower_ascii(te_it->second).find("chunked") != std::string::npos);

    if (is_chunked) {
        std::string decoded;
        std::string stream = std::move(rest);
        if (stream.size() > kMaxBodyBytes) return 413;
        auto ensure_bytes = [&](size_t need) -> int {
            if (need > kMaxBodyBytes) return 413;
            while (stream.size() < need) {
                ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) return 400;
                if ((size_t)n > kMaxBodyBytes - stream.size()) return 413;
                stream.append(buf, (size_t)n);
                if (decoded.size() > kMaxBodyBytes - stream.size()) return 413;
            }
            return 0;
        };
        while (true) {
            size_t crlf = stream.find("\r\n");
            while (crlf == std::string::npos) {
                if (stream.size() > 64) return 400; // chunk-size line too long
                ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) return 400;
                if ((size_t)n > kMaxBodyBytes - stream.size()) return 413;
                stream.append(buf, (size_t)n);
                crlf = stream.find("\r\n");
            }
            std::string hex = stream.substr(0, crlf);
            size_t semi = hex.find(';');
            if (semi != std::string::npos) hex = hex.substr(0, semi);
            // Trim whitespace around chunk size hex
            size_t hs = 0, he = hex.size();
            while (hs < he && (hex[hs] == ' ' || hex[hs] == '\t')) ++hs;
            while (he > hs && (hex[he - 1] == ' ' || hex[he - 1] == '\t')) --he;
            hex = hex.substr(hs, he - hs);
            if (hex.empty() || hex.size() > 16) return 400;
            for (char ch : hex) {
                if (!std::isxdigit((unsigned char)ch)) return 400;
            }
            size_t chunk_len = 0;
            try {
                size_t idx = 0;
                chunk_len = std::stoull(hex, &idx, 16);
                if (idx != hex.size()) return 400;
            } catch (...) {
                return 400;
            }
            stream.erase(0, crlf + 2);
            if (chunk_len == 0) break;
            // Overflow-safe body limit check
            if (chunk_len > kMaxBodyBytes || decoded.size() > kMaxBodyBytes - chunk_len) return 413;
            if (chunk_len > kMaxBodyBytes - 2) return 413;
            int erc = ensure_bytes(chunk_len + 2);
            if (erc != 0) return erc;
            if (stream[chunk_len] != '\r' || stream[chunk_len + 1] != '\n') return 400;
            decoded.append(stream.data(), chunk_len);
            stream.erase(0, chunk_len + 2);
        }
        req.body = std::move(decoded);
        return 0;
    }

    auto cl_it = req.headers.find("content-length");
    if (cl_it != req.headers.end()) {
        std::string cls = cl_it->second;
        while (!cls.empty() && (cls.back() == ' ' || cls.back() == '\t')) cls.pop_back();
        if (cls.empty()) return 400;
        for (char ch : cls) if (!std::isdigit((unsigned char)ch)) return 400;
        size_t content_len = 0;
        try {
            size_t idx = 0;
            content_len = std::stoull(cls, &idx, 10);
            if (idx != cls.size()) return 400;
        } catch (...) {
            return 400;
        }
        if (content_len > kMaxBodyBytes) return 413;
        if (rest.size() > kMaxBodyBytes) return 413;
        while (rest.size() < content_len) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) return 400;
            if ((size_t)n > kMaxBodyBytes - rest.size()) return 413;
            rest.append(buf, (size_t)n);
        }
        req.body = rest.substr(0, content_len);
    } else {
        if (rest.size() > kMaxBodyBytes) return 413;
        req.body = std::move(rest);
    }
    return 0;
}

std::string make_request_id(const char* prefix) {
    static std::atomic<uint64_t> counter{1};
    uint64_t n = counter.fetch_add(1);
    uint64_t ts = (uint64_t)std::time(nullptr);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s-%llx-%llx", prefix, (unsigned long long)ts, (unsigned long long)n);
    return std::string(buf);
}

bool is_reasoning_tag_token(const std::string& raw) {
    return raw == "<think>" || raw == "</think>"
        || raw == "<|channel>" || raw == "<channel|>"
        || raw == "<|content_thinking|>" || raw == "<|content_text|>";
}

std::string extract_message_content(const JsonVal& content_val) {
    if (content_val.type == JsonVal::String) return content_val.str;
    if (content_val.type == JsonVal::Array) {
        std::string out;
        for (const auto& part : content_val.arr) {
            if (part.type == JsonVal::Object && part.has("text") && part.at("text").type == JsonVal::String) {
                out += part.at("text").str;
            }
        }
        return out;
    }
    return "";
}

xe2::SamplingParams parse_sampling_overrides(const JsonVal& body, const xe2::SamplingParams& defaults) {
    xe2::SamplingParams s = defaults;
    if (body.has("temperature") && body.at("temperature").type == JsonVal::Number) {
        s.temperature = (float)body.at("temperature").as_double(defaults.temperature);
        if (s.temperature < 0.0f) s.temperature = 0.0f;
        if (s.temperature == 0.0f) {
            s.top_k = 0;
            s.top_p = 1.0f;
        }
    }
    if (body.has("top_p") && body.at("top_p").type == JsonVal::Number) {
        s.top_p = (float)body.at("top_p").as_double(defaults.top_p);
        if (s.top_p <= 0.0f) s.top_p = 0.01f;
        if (s.top_p > 1.0f) s.top_p = 1.0f;
    }
    if (body.has("top_k") && body.at("top_k").type == JsonVal::Number) {
        s.top_k = (int)body.at("top_k").as_int(defaults.top_k);
        if (s.top_k < 0) s.top_k = 0;
    }
    if (body.has("seed") && body.at("seed").type == JsonVal::Number) {
        s.seed = (uint64_t)body.at("seed").as_int((int64_t)defaults.seed);
    } else {
        auto now = std::chrono::high_resolution_clock::now().time_since_epoch().count();
        s.seed = (uint64_t)now ^ 0x9E3779B97F4A7C15ULL;
    }
    return s;
}

std::vector<std::string> parse_stop_strings(const JsonVal& body) {
    std::vector<std::string> stops;
    if (!body.has("stop")) return stops;
    const auto& sv = body.at("stop");
    if (sv.type == JsonVal::String && !sv.str.empty()) {
        stops.push_back(sv.str);
    } else if (sv.type == JsonVal::Array) {
        for (const auto& item : sv.arr) {
            if (item.type == JsonVal::String && !item.str.empty()) stops.push_back(item.str);
        }
    }
    return stops;
}

std::string build_timings_json(const GenerateStats& st) {
    double pre_tps = (st.prefill_ms > 0.0) ? (1000.0 * st.prompt_tokens / st.prefill_ms) : 0.0;
    double dec_tps = (st.decode_ms > 0.0) ? (1000.0 * st.completion_tokens / st.decode_ms) : 0.0;
    char buf[512];
    if (st.spec_drafted > 0) {
        double acc = 100.0 * (double)st.spec_accepted / (double)st.spec_drafted;
        std::snprintf(buf, sizeof(buf),
            "{\"prompt_n\":%d,\"prompt_ms\":%.2f,\"prompt_per_second\":%.2f,"
            "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_second\":%.2f,"
            "\"spec_drafted\":%d,\"spec_accepted\":%d,\"spec_accept_rate\":%.2f}",
            st.prompt_tokens, st.prefill_ms, pre_tps,
            st.completion_tokens, st.decode_ms, dec_tps,
            st.spec_drafted, st.spec_accepted, acc);
    } else {
        std::snprintf(buf, sizeof(buf),
            "{\"prompt_n\":%d,\"prompt_ms\":%.2f,\"prompt_per_second\":%.2f,"
            "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_second\":%.2f}",
            st.prompt_tokens, st.prefill_ms, pre_tps,
            st.completion_tokens, st.decode_ms, dec_tps);
    }
    return std::string(buf);
}

// Holdback filter ensuring stop strings spanning multiple tokens NEVER leak their prefix.
class StopStringFilter {
public:
    explicit StopStringFilter(const std::vector<std::string>& stops) : stops_(stops) {
        for (const auto& s : stops_) max_len_ = std::max(max_len_, s.size());
    }
    bool active() const { return max_len_ > 0; }
    bool stopped() const { return stopped_; }

    // Feeds a piece, returns safe-to-emit prefix (guaranteed not to contain or begin a matched stop string).
    std::string push(const std::string& piece) {
        if (!active() || piece.empty()) return piece;
        buf_ += piece;
        size_t earliest = std::string::npos;
        for (const auto& st : stops_) {
            size_t pos = buf_.find(st);
            if (pos != std::string::npos && pos < earliest) earliest = pos;
        }
        if (earliest != std::string::npos) {
            stopped_ = true;
            std::string safe = buf_.substr(0, earliest);
            buf_.clear();
            return safe;
        }
        size_t hold = max_len_ - 1;
        if (buf_.size() <= hold) return "";
        size_t emit_len = buf_.size() - hold;
        // Back up to a UTF-8 character boundary so multi-byte glyphs are never split across SSE chunks
        while (emit_len > 0 && ((unsigned char)buf_[emit_len] & 0xC0) == 0x80) --emit_len;
        if (emit_len == 0) return "";
        std::string safe = buf_.substr(0, emit_len);
        buf_.erase(0, emit_len);
        return safe;
    }

    std::string finish() {
        std::string rem = std::move(buf_);
        buf_.clear();
        return rem;
    }

private:
    std::vector<std::string> stops_;
    size_t max_len_ = 0;
    bool stopped_ = false;
    std::string buf_;
};

} // namespace

int run_openai_http_server(
    const HttpServerConfig& cfg,
    const Tokenizer& tok,
    GenerateFn generate_fn) {
    g_stop_server = 0;
    ::signal(SIGPIPE, SIG_IGN);
    ::signal(SIGINT, handle_signal);
    ::signal(SIGTERM, handle_signal);

    int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) {
        std::cerr << "[http] socket() failed\n";
        return 1;
    }
    int opt = 1;
    ::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)cfg.port);
    if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
        std::cerr << "[http] Invalid bind host IPv4 address: " << cfg.host << "\n";
        ::close(srv_fd);
        return 1;
    }
    if (::bind(srv_fd, (sockaddr*)&addr, sizeof(addr)) < 0) {
        std::cerr << "[http] bind(" << cfg.host << ":" << cfg.port << ") failed: " << std::strerror(errno) << "\n";
        ::close(srv_fd);
        return 1;
    }
    if (::listen(srv_fd, 64) < 0) {
        std::cerr << "[http] listen() failed\n";
        ::close(srv_fd);
        return 1;
    }

    std::cout << "[http] Listening on http://" << cfg.host << ":" << cfg.port
              << " | model=" << cfg.model_id
              << " | family=" << cfg.model_family
              << " | max_seq=" << cfg.max_seq
              << " | max_concurrent=" << cfg.max_concurrent << "\n"
              << "[http] Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions\n"
              << std::flush;

    std::mutex gpu_mu;
    std::mutex conn_mu;
    std::condition_variable drain_cv;
    int active_conns = 0;

    auto handle_client = [&](int cfd) {
        struct ConnGuard {
            int fd;
            std::mutex& mu;
            std::condition_variable& cv;
            int& count;
            ~ConnGuard() {
                ::close(fd);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    --count;
                }
                cv.notify_all();
            }
        } guard{cfd, conn_mu, drain_cv, active_conns};

        try {
            struct timeval tv{30, 0};
            ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
            int one = 1;
            ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

            HttpRequest req;
            int rc = read_http_request(cfd, req);
            if (rc != 0) {
                if (rc == 413) send_http_error(cfd, 413, "Payload Too Large", "Request exceeds 16 MiB limit", cfg.cors_origin);
                else send_http_error(cfd, 400, "Bad Request", "Malformed HTTP request", cfg.cors_origin);
                return;
            }

            if (req.method == "OPTIONS") {
                std::string resp =
                    "HTTP/1.1 204 No Content\r\n" +
                    build_cors_headers(cfg.cors_origin) +
                    "Connection: close\r\n\r\n";
                send_str(cfd, resp);
                return;
            }

            if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
                char vbuf[32];
                std::snprintf(vbuf, sizeof(vbuf), "%.2f", cfg.vram_gib);
                std::string body = "{\"status\":\"ok\",\"model\":" + json_escape(cfg.model_id) +
                                   ",\"architecture\":" + json_escape(cfg.model_family) +
                                   ",\"device\":" + json_escape(cfg.device_name) +
                                   ",\"vram_gib\":" + std::string(vbuf) +
                                   ",\"max_seq\":" + std::to_string(cfg.max_seq) + "}";
                send_http_json(cfd, 200, "OK", body, cfg.cors_origin);
                return;
            }

            if (req.method == "GET" && req.path == "/v1/models") {
                long long created = (long long)std::time(nullptr);
                std::string body = "{\"object\":\"list\",\"data\":[{\"id\":" + json_escape(cfg.model_id) +
                                   ",\"object\":\"model\",\"created\":" + std::to_string(created) +
                                   ",\"owned_by\":\"xe-serve\"}]}";
                send_http_json(cfd, 200, "OK", body, cfg.cors_origin);
                return;
            }

            if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/v1/completions")) {
                bool is_chat = (req.path == "/v1/chat/completions");
                JsonVal jbody;
                try {
                    jbody = JsonParser::parse(req.body);
                    if (jbody.type != JsonVal::Object) throw std::runtime_error("Body must be a JSON object");
                } catch (const std::exception& e) {
                    send_http_error(cfd, 400, "Bad Request", std::string("Invalid JSON: ") + e.what(), cfg.cors_origin);
                    return;
                }

                bool stream = jbody.has("stream") && jbody.at("stream").as_bool(false);
                bool include_usage = false;
                if (jbody.has("stream_options") && jbody.at("stream_options").type == JsonVal::Object) {
                    const auto& so = jbody.at("stream_options");
                    if (so.has("include_usage")) include_usage = so.at("include_usage").as_bool(false);
                }

                bool enable_thinking = cfg.default_thinking;
                if (jbody.has("enable_thinking") && jbody.at("enable_thinking").type == JsonVal::Bool) {
                    enable_thinking = jbody.at("enable_thinking").as_bool(cfg.default_thinking);
                } else if (jbody.has("reasoning_effort") && jbody.at("reasoning_effort").type == JsonVal::String) {
                    const std::string& eff = jbody.at("reasoning_effort").str;
                    if (eff == "off" || eff == "none") enable_thinking = false;
                    else if (eff == "low" || eff == "medium" || eff == "high" || eff == "xhigh") enable_thinking = true;
                } else if (jbody.has("chat_template_kwargs") && jbody.at("chat_template_kwargs").type == JsonVal::Object) {
                    const auto& ctk = jbody.at("chat_template_kwargs");
                    if (ctk.has("enable_thinking")) enable_thinking = ctk.at("enable_thinking").as_bool(cfg.default_thinking);
                    else if (ctk.has("reasoning_effort") && ctk.at("reasoning_effort").type == JsonVal::String) {
                        const std::string& eff = ctk.at("reasoning_effort").str;
                        if (eff == "off" || eff == "none") enable_thinking = false;
                        else if (eff == "low" || eff == "medium" || eff == "high" || eff == "xhigh") enable_thinking = true;
                    }
                }
                // P1-8: Fail closed on structured OpenAI 'tools' instead of silently dropping tool schemas
                if (is_chat && jbody.has("tools") && jbody.at("tools").type == JsonVal::Array && !jbody.at("tools").arr.empty()) {
                    send_http_error(cfd, 400, "Bad Request",
                        "Structured OpenAI 'tools' / tool_calls are not yet supported by xe-serve; omit 'tools' or use plain chat prompts.",
                        cfg.cors_origin);
                    return;
                }

                GenerateRequest greq;
                if (is_chat) {
                    if (!jbody.has("messages") || jbody.at("messages").type != JsonVal::Array || jbody.at("messages").arr.empty()) {
                        send_http_error(cfd, 400, "Bad Request", "Missing non-empty 'messages' array", cfg.cors_origin);
                        return;
                    }
                    std::vector<ChatMessage> msgs;
                    for (const auto& jm : jbody.at("messages").arr) {
                        if (jm.type != JsonVal::Object || !jm.has("role")) {
                            send_http_error(cfd, 400, "Bad Request", "Each message must have a 'role' string", cfg.cors_origin);
                            return;
                        }
                        ChatMessage m;
                        m.role = jm.at("role").as_str();
                        if (jm.has("content")) m.content = extract_message_content(jm.at("content"));
                        msgs.push_back(std::move(m));
                    }
                    greq.prompt_ids = tok.encode_chat(cfg.model_family, msgs, true, enable_thinking);
                } else {
                    if (!jbody.has("prompt") || jbody.at("prompt").type != JsonVal::String) {
                        send_http_error(cfd, 400, "Bad Request", "Missing 'prompt' string", cfg.cors_origin);
                        return;
                    }
                    greq.prompt_ids = tok.encode(jbody.at("prompt").as_str(), /*add_bos=*/false);
                }
                if (greq.prompt_ids.empty()) {
                    send_http_error(cfd, 400, "Bad Request", "Prompt encoded to 0 tokens", cfg.cors_origin);
                    return;
                }
                if ((int)greq.prompt_ids.size() >= cfg.max_seq) {
                    send_http_error(cfd, 400, "Bad Request",
                        "Prompt length (" + std::to_string(greq.prompt_ids.size()) +
                        ") exceeds server max_seq (" + std::to_string(cfg.max_seq) + ")", cfg.cors_origin);
                    return;
                }

                int avail = cfg.max_seq - (int)greq.prompt_ids.size();
                int64_t max_tok64 = avail;
                if (jbody.has("max_completion_tokens") && jbody.at("max_completion_tokens").type == JsonVal::Number) {
                    max_tok64 = jbody.at("max_completion_tokens").as_int(avail);
                } else if (jbody.has("max_tokens") && jbody.at("max_tokens").type == JsonVal::Number) {
                    max_tok64 = jbody.at("max_tokens").as_int(avail);
                }
                if (max_tok64 < 1) {
                    send_http_error(cfd, 400, "Bad Request", "max_tokens must be >= 1", cfg.cors_origin);
                    return;
                }
                int max_tok = (max_tok64 > (int64_t)avail) ? avail : (int)max_tok64;
                greq.max_tokens = max_tok;
                greq.sampling = parse_sampling_overrides(jbody, cfg.default_sampling);
                greq.stop_strings = parse_stop_strings(jbody);
                greq.stop_on_eos = true;

                std::string req_id = make_request_id(is_chat ? "chatcmpl" : "cmpl");
                long long created = (long long)std::time(nullptr);

                std::unique_lock<std::mutex> lock(gpu_mu, std::defer_lock);
                if (cfg.max_concurrent <= 1) lock.lock();

                if (stream && !send_sse_headers(cfd, cfg.cors_origin)) {
                    return;
                }

                if (stream && is_chat) {
                    std::string init_chunk =
                        "data: {\"id\":" + json_escape(req_id) +
                        ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                        ",\"model\":" + json_escape(cfg.model_id) +
                        ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n";
                    if (!send_str(cfd, init_chunk)) return;
                }

                bool starts_in_thinking = false;
                if (is_chat && enable_thinking) {
                    if (cfg.model_family == "qwen3_5" || cfg.model_family == "qwen3_5_text" || cfg.model_family == "qwen4_moe") {
                        starts_in_thinking = true;
                    } else if (cfg.model_family == "gemma4") {
                        starts_in_thinking = true;
                    } else if (cfg.model_family == "llama" || cfg.model_family == "qwen3") {
                        starts_in_thinking = true;
                    }
                }

                Tokenizer::StreamDecoder sdec(tok, /*skip_special=*/false);
                Tokenizer::ReasoningSplitter rsplit(cfg.model_family, starts_in_thinking);
                StopStringFilter stop_filter(greq.stop_strings);

                std::string full_reasoning;
                std::string full_content;
                bool client_disconnected = false;

                auto emit_delta = [&](const ReasoningDelta& d) -> bool {
                    if (d.reasoning.empty() && d.content.empty()) return true;
                    full_reasoning += d.reasoning;
                    full_content += d.content;
                    if (!stream) return true;

                    std::string sse;
                    if (is_chat) {
                        std::string delta_obj = "{";
                        bool need_comma = false;
                        if (!d.reasoning.empty()) {
                            delta_obj += "\"reasoning_content\":" + json_escape(d.reasoning);
                            need_comma = true;
                        }
                        if (!d.content.empty()) {
                            if (need_comma) delta_obj += ",";
                            delta_obj += "\"content\":" + json_escape(d.content);
                        }
                        delta_obj += "}";
                        sse = "data: {\"id\":" + json_escape(req_id) +
                              ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                              ",\"model\":" + json_escape(cfg.model_id) +
                              ",\"choices\":[{\"index\":0,\"delta\":" + delta_obj + ",\"finish_reason\":null}]}\n\n";
                    } else {
                        std::string txt = d.reasoning + d.content;
                        sse = "data: {\"id\":" + json_escape(req_id) +
                              ",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
                              ",\"model\":" + json_escape(cfg.model_id) +
                              ",\"choices\":[{\"index\":0,\"text\":" + json_escape(txt) + ",\"finish_reason\":null}]}\n\n";
                    }
                    if (!send_str(cfd, sse)) {
                        client_disconnected = true;
                        return false;
                    }
                    return true;
                };

                // P1-7: Split reasoning BEFORE stop-string filtering so stop strings only match visible content!
                auto feed_visible = [&](int32_t tid, const std::string& text) -> bool {
                    if (text.empty()) return true;
                    ReasoningDelta d = is_chat ? rsplit.push(tid, text) : ReasoningDelta{"", text};
                    if (!d.reasoning.empty()) {
                        if (!emit_delta(ReasoningDelta{d.reasoning, ""})) return false;
                    }
                    if (!d.content.empty()) {
                        std::string safe = stop_filter.push(d.content);
                        if (!safe.empty()) {
                            if (!emit_delta(ReasoningDelta{"", safe})) return false;
                        }
                    }
                    return !stop_filter.stopped();
                };

                int cb_tok_count = 0;
                auto peer_disconnected = [&]() -> bool {
                    struct pollfd pfd{};
                    pfd.fd = cfd;
                    pfd.events = POLLRDHUP | POLLHUP | POLLERR;
                    if (::poll(&pfd, 1, 0) > 0 && (pfd.revents & (POLLRDHUP | POLLHUP | POLLERR))) {
                        client_disconnected = true;
                        return true;
                    }
                    return false;
                };

                GenerateStats stats;
                try {
                    stats = generate_fn(greq, [&](int32_t tid) -> bool {
                        if (g_stop_server) return false;
                        if ((++cb_tok_count & 3) == 0 && peer_disconnected()) return false;
                        std::string raw_tok = tok.decode_token_raw(tid, /*skip_special=*/false);
                        if (tok.is_special_token(tid) && !is_reasoning_tag_token(raw_tok)) {
                            return true;
                        }
                        if (is_reasoning_tag_token(raw_tok)) {
                            // P2-9: Flush pending UTF-8 bytes from StreamDecoder BEFORE the reasoning tag!
                            if (is_chat) {
                                std::string pre = sdec.finish();
                                if (!pre.empty() && !feed_visible(-1, pre)) return false;
                                if (!feed_visible(tid, raw_tok)) return false;
                            }
                            return true;
                        }
                        std::string piece = sdec.push(tid);
                        return feed_visible(tid, piece);
                    });
                } catch (const std::exception& e) {
                    if (!stream) {
                        send_http_error(cfd, 500, "Internal Server Error", e.what(), cfg.cors_origin, "server_error");
                    } else {
                        send_str(cfd, "data: {\"error\":{\"message\":" + json_escape(e.what()) + ",\"type\":\"server_error\"}}\n\n");
                        send_str(cfd, "data: [DONE]\n\n");
                    }
                    return;
                }

                if (stop_filter.stopped()) stats.finish_reason = "stop";

                if (!client_disconnected) {
                    std::string tail = sdec.finish();
                    if (!tail.empty() && !stop_filter.stopped()) {
                        feed_visible(-1, tail);
                    }
                    if (is_chat && !stop_filter.stopped()) {
                        ReasoningDelta rd = rsplit.finish();
                        if (!rd.reasoning.empty()) emit_delta(ReasoningDelta{rd.reasoning, ""});
                        if (!rd.content.empty()) {
                            std::string safe = stop_filter.push(rd.content);
                            if (!safe.empty()) emit_delta(ReasoningDelta{"", safe});
                        }
                    }
                    if (stop_filter.stopped()) stats.finish_reason = "stop";
                    if (!stop_filter.stopped()) {
                        std::string rem = stop_filter.finish();
                        if (!rem.empty()) emit_delta(ReasoningDelta{"", rem});
                    }
                }

                if (stream) {
                    if (!client_disconnected) {
                        std::string fin_chunk;
                        if (is_chat) {
                            fin_chunk = "data: {\"id\":" + json_escape(req_id) +
                                        ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                                        ",\"model\":" + json_escape(cfg.model_id) +
                                        ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":" + json_escape(stats.finish_reason) + "}]}\n\n";
                        } else {
                            fin_chunk = "data: {\"id\":" + json_escape(req_id) +
                                        ",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
                                        ",\"model\":" + json_escape(cfg.model_id) +
                                        ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":" + json_escape(stats.finish_reason) + "}]}\n\n";
                        }
                        send_str(cfd, fin_chunk);
                        if (include_usage) {
                            std::string uch =
                                "data: {\"id\":" + json_escape(req_id) +
                                ",\"object\":" + json_escape(is_chat ? "chat.completion.chunk" : "text_completion") +
                                ",\"created\":" + std::to_string(created) +
                                ",\"model\":" + json_escape(cfg.model_id) +
                                ",\"choices\":[],\"usage\":{\"prompt_tokens\":" + std::to_string(stats.prompt_tokens) +
                                ",\"completion_tokens\":" + std::to_string(stats.completion_tokens) +
                                ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + stats.completion_tokens) +
                                "},\"timings\":" + build_timings_json(stats) + "}\n\n";
                            send_str(cfd, uch);
                        }
                        send_str(cfd, "data: [DONE]\n\n");
                    }
                } else {
                    std::string body;
                    if (is_chat) {
                        std::string msg = "{\"role\":\"assistant\",\"content\":" + json_escape(full_content);
                        if (!full_reasoning.empty()) {
                            msg += ",\"reasoning_content\":" + json_escape(full_reasoning);
                        }
                        msg += "}";
                        body = "{\"id\":" + json_escape(req_id) +
                               ",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
                               ",\"model\":" + json_escape(cfg.model_id) +
                               ",\"choices\":[{\"index\":0,\"message\":" + msg +
                               ",\"finish_reason\":" + json_escape(stats.finish_reason) + "}]," +
                               "\"usage\":{\"prompt_tokens\":" + std::to_string(stats.prompt_tokens) +
                               ",\"completion_tokens\":" + std::to_string(stats.completion_tokens) +
                               ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + stats.completion_tokens) + "}," +
                               "\"timings\":" + build_timings_json(stats) + "}";
                    } else {
                        body = "{\"id\":" + json_escape(req_id) +
                               ",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
                               ",\"model\":" + json_escape(cfg.model_id) +
                               ",\"choices\":[{\"index\":0,\"text\":" + json_escape(full_content) +
                               ",\"finish_reason\":" + json_escape(stats.finish_reason) + "}]," +
                               "\"usage\":{\"prompt_tokens\":" + std::to_string(stats.prompt_tokens) +
                               ",\"completion_tokens\":" + std::to_string(stats.completion_tokens) +
                               ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + stats.completion_tokens) + "}," +
                               "\"timings\":" + build_timings_json(stats) + "}";
                    }
                    send_http_json(cfd, 200, "OK", body, cfg.cors_origin);
                }
                return;
            }

            send_http_error(cfd, 404, "Not Found", "Unknown endpoint: " + req.method + " " + req.path, cfg.cors_origin);
        } catch (const std::exception& e) {
            try { send_http_error(cfd, 500, "Internal Server Error", e.what(), cfg.cors_origin, "server_error"); } catch (...) {}
        } catch (...) {
            try { send_http_error(cfd, 500, "Internal Server Error", "Unhandled internal error", cfg.cors_origin, "server_error"); } catch (...) {}
        }
    };

    while (!g_stop_server) {
        pollfd pfd{srv_fd, POLLIN, 0};
        int pr = ::poll(&pfd, 1, 200);
        if (pr <= 0) continue;
        sockaddr_in caddr{};
        socklen_t clen = sizeof(caddr);
        int cfd = ::accept(srv_fd, (sockaddr*)&caddr, &clen);
        if (cfd < 0) continue;

        {
            std::lock_guard<std::mutex> lk(conn_mu);
            int conn_limit = std::max(kMaxConcurrentConns, cfg.max_concurrent * 4);
            if (active_conns >= conn_limit) {
                send_http_error(cfd, 429, "Too Many Requests", "Server concurrency limit reached", cfg.cors_origin, "rate_limit_error");
                ::close(cfd);
                continue;
            }
            ++active_conns;
        }
        std::thread(handle_client, cfd).detach();
    }

    ::close(srv_fd);
    // Drain all in-flight worker threads cleanly before returning and destroying engine/gpu_mu
    {
        std::unique_lock<std::mutex> lk(conn_mu);
        drain_cv.wait(lk, [&]() { return active_conns == 0; });
    }
    std::cout << "\n[http] Shutdown complete.\n" << std::flush;
    return 0;
}
