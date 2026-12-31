// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Fail-closed catalog parser, alias resolver, device-overlap planner, and worker argv builder
// for Design-C multi-process Router Mode (`xe-serve router --profiles <file.json>`, Issue #525).

#include "json_mini.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace xe2::router {

enum class ActivationPolicy {
    OnDemand,
    Explicit,
};

struct ProfileSpec {
    std::string id;
    std::string alias_of;         // Empty for canonical profiles; points to canonical id for aliases.
    std::string canonical_id;     // Resolved canonical id (equals `id` when `alias_of` is empty).
    std::string model;            // Model directory/path (resolved from canonical profile).
    std::vector<std::string> args;
    std::vector<int> devices;     // Sorted unique GPU indices (default {0}).
    std::vector<std::pair<std::string, std::string>> env;
    bool preload = false;
    int idle_timeout_s = -1;      // < 0 inherits catalog idle_timeout_s; 0 disables idle unload.
    JsonVal defaults;             // Optional Object of request-level defaults (temperature, top_p, etc.).
    JsonVal capabilities;         // Optional Object of static capability hints.

    bool is_alias() const noexcept { return !alias_of.empty(); }
};

struct RouterCatalog {
    int version = 1;
    uint64_t revision = 1;
    std::string default_model;
    ActivationPolicy activation = ActivationPolicy::OnDemand;
    int max_queue = 64;
    int load_timeout_s = 180;
    int idle_timeout_s = 0;       // 0 = disabled unless overridden per profile.
    std::vector<ProfileSpec> profiles;
    std::map<std::string, size_t> id_to_index;

    const ProfileSpec* find(const std::string& id) const noexcept {
        const auto it = id_to_index.find(id);
        return (it == id_to_index.end()) ? nullptr : &profiles[it->second];
    }

    const ProfileSpec* find_canonical(const std::string& id) const noexcept {
        const ProfileSpec* p = find(id);
        if (!p) return nullptr;
        return p->is_alias() ? find(p->canonical_id) : p;
    }
};

struct CatalogDiff {
    std::vector<std::string> added;
    std::vector<std::string> removed;
    std::vector<std::string> changed;
    std::vector<std::string> unchanged;
    bool restart_required = false;
};

inline bool has_ctl_or_space(std::string_view s) noexcept {
    for (unsigned char c : s) {
        if (c <= 0x20u || c == 0x7Fu) return true;
    }
    return false;
}

inline bool has_ctl_char(std::string_view s) noexcept {
    for (unsigned char c : s) {
        if (c < 0x20u || c == 0x7Fu) return true;
    }
    return false;
}

inline bool is_valid_env_key(std::string_view k) noexcept {
    if (k.empty()) return false;
    for (unsigned char c : k) {
        if (!(std::isalnum(c) || c == '_')) return false;
    }
    return !std::isdigit(static_cast<unsigned char>(k.front()));
}

inline bool is_reserved_worker_flag(std::string_view arg) noexcept {
    auto match = [&](std::string_view flag) {
        return arg == flag || (arg.size() > flag.size() && arg.starts_with(flag) && arg[flag.size()] == '=');
    };
    return match("--model") || match("--host") || match("--port") || match("--api-key") ||
           match("--profiles") || match("--served-model-name") || match("--device") || match("--devices");
}

// Fail-closed validation of per-profile `args` forwarded to `xe-serve serve`.
// Rejects unknown flags, `--flag=value` syntax (not accepted by `xe-serve serve`), non-serve CLI
// modes (`--help`, `--repl`, `--prompt`, `--eval-*`, etc.), and missing required flag values
// BEFORE any worker eviction or process spawn.
inline bool validate_worker_args(const std::vector<std::string>& args, std::string& error,
                                 std::map<std::string, std::string>* values = nullptr) {
    static const std::set<std::string_view> kZeroArgFlags = {
#if defined(XE_SERVE_REALTIME)
        "--minicpm-realtime",
#endif
        "--kv-unified", "--no-kv-unified", "--log-requests", "--no-vision", "--vision-sidecar",
        "--dflash-int4", "--solospec", "--verify-w4a8", "--dpas-m1",
        "--bf16-hc", "--bf16-head", "--no-bf16-hc", "--bf16-lmh", "--no-int8-lm-head",
        "--no-bf16-lmh", "--int8-lm-head", "--no-mtp",
        "--prefix-cache", "--no-prefix-cache", "--update-check", "--no-update-check",
        "--think", "--no-think", "--greedy", "--no-greedy",
        "--no-kv-cache-idle-persist", "--no-graph", "--force-spirv", "--stop-on-eos",
        "--no-repetition-guard", "--repetition-guard",
    };
    static const std::set<std::string_view> kOptionalArgFlags = {
        "--dflash", "--dflash-model", "--loop", "--loop-adapter", "--vision",
    };
    static const std::set<std::string_view> kOneArgFlags = {
#if defined(XE_SERVE_REALTIME)
        "--minicpm-voice", "--minicpm-asr", "--minicpm-vad",
#endif
        "--config", "--cors-origin", "--idle-exit", "--base-metadata", "--kernels",
        "--tp", "--tp-ratio", "--tp-collective-dtype", "--prefill-precision", "--exl3-prefill-dtype",
        "--pp", "--pp-split", "--ep",
        "--engram-dir", "--engram-format", "--engram-graft-dir", "--engram-adapter",
        "--expert-vram-slots", "--yoco-prefill-keep", "--yoco-prefill-mode", "--moe-cache-bias",
        "--max-concurrent", "--kv-pool-mb", "--decode-steps-per-prefill", "--prefill-layer-slice",
        "--repo-grounding-root", "--max-body-mb",
        "--header-timeout", "--keep-alive-timeout", "--request-timeout", "--sse-keep-alive-interval",
        "--max-seq", "--max-tokens", "--default-max-tokens", "--compact-threshold",
        "--suffix-draft", "--dspark", "--dflash2", "--dflash2-lmhead", "--loop-depth",
        "--vision-residency", "--vision-device", "--vision-gpu", "--frame-socket",
        "--dflash-k", "--dflash-vocab-map", "--swarm-row-alloc", "--draft-k",
        "--ngram-table", "--ngram-residency", "--ngram-cache-mb",
        "--mtp-k", "--solospec-k", "--tool-loop-guard",
        "--pd-role", "--pd-bind", "--pd-prefill-peer", "--pd-min-tokens", "--pd-key-env",
        "--mtp-model", "--mtp-weights", "--lora", "--lora-scale",
        "--bench-depth", "--prefill-chunk",
        "--moe-cache-slots", "--moe-cache-policy", "--moe-host-gb", "--moe-cpu-cold",
        "--moe-kv-lend", "--moe-hot-profile",
        "--kv-dtype", "--kv-quant", "--kv-resident", "--system",
        "--vram-cap", "--vram-reserve-mb",
        "--prefix-cache-mb", "--prefix-cache-nvme-dir", "--prefix-cache-nvme-gb",
        "--kv-cache-idle-persist-ms", "--prefix-cache-system-map",
        "--thinking-token-budget", "--thinking-budget-message", "--reasoning-effort", "--thinking",
        "--temp", "--top-p", "--top-k", "--seed",
        "--response-history-mb", "--response-history-max-responses",
        "--response-history-max-expanded-mb", "--response-history-in-flight-mb",
        "--response-history-ttl", "--response-token-cache-mb", "--vision-image-cache-mb",
        "--penalty-last-n", "--repetition-guard-window", "--max-generation-seconds",
        "--min-p", "--presence-penalty", "--frequency-penalty", "--repetition-penalty",
    };

#if defined(XE_SERVE_REALTIME)
    std::set<std::string_view> realtime_args;
#endif
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
#if defined(XE_SERVE_REALTIME)
        if (a.starts_with("--minicpm-") && !realtime_args.insert(a).second) {
            error = "duplicate worker arg '" + a + "'";
            return false;
        }
#endif
        if (is_reserved_worker_flag(a)) {
            error = "worker arg '" + a +
                    "' is router-managed (set profile 'model'/'devices' instead of --model/--device/--devices)";
            return false;
        }
        if (a.rfind("--", 0) != 0) {
            error = "unexpected positional worker arg '" + a + "' (expected --flag)";
            return false;
        }
        if (a.find('=') != std::string::npos) {
            error = "worker arg '" + a +
                    "' uses '--flag=value' syntax; pass flag and value as separate array elements";
            return false;
        }
        if (kZeroArgFlags.count(a)) {
            continue;
        }
        if (kOptionalArgFlags.count(a)) {
            if (i + 1 < args.size() && !args[i + 1].empty() && args[i + 1][0] != '-') {
                ++i;
            }
            continue;
        }
        if (kOneArgFlags.count(a)) {
            if (i + 1 >= args.size()) {
                error = "missing value for worker flag '" + a + "'";
                return false;
            }
#if defined(XE_SERVE_REALTIME)
            // Later code detects the opt-in by exact flag. Do not let an
            // option consumed as another flag's value enable the relay.
            if (args[i + 1].starts_with("--minicpm-") ||
                (a.starts_with("--minicpm-") && (args[i + 1].empty() || args[i + 1].starts_with("--")))) {
                error = "missing value for worker flag '" + a + "'";
                return false;
            }
#endif
            // Asset validation uses the same arity rules and the same
            // last-value-wins convention as the worker command line.
            if (values) (*values)[a] = args[i + 1];
            ++i;
            continue;
        }
        error = "unknown or unsupported xe-serve serve flag in profile args: '" + a + "'";
        return false;
    }
#if defined(XE_SERVE_REALTIME)
    if ((!realtime_args.empty() && !realtime_args.contains("--minicpm-realtime")) ||
        (realtime_args.contains("--minicpm-asr") != realtime_args.contains("--minicpm-vad"))) {
        error = "MiniCPM speech assets require --minicpm-realtime and paired --minicpm-asr/--minicpm-vad";
        return false;
    }
#endif
    return true;
}

#if defined(XE_SERVE_REALTIME)
inline bool realtime_profile(const ProfileSpec& profile) {
    return std::find(profile.args.begin(), profile.args.end(), "--minicpm-realtime") != profile.args.end();
}
#endif

inline bool devices_overlap(const std::vector<int>& a, const std::vector<int>& b) noexcept {
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) return true;
        if (a[i] < b[j]) ++i;
        else ++j;
    }
    return false;
}

inline std::string devices_csv(const std::vector<int>& devs) {
    std::string out;
    for (size_t i = 0; i < devs.size(); ++i) {
        if (i) out.push_back(',');
        out += std::to_string(devs[i]);
    }
    return out;
}

inline bool profile_worker_plan_equal(const ProfileSpec& a, const ProfileSpec& b) {
    return a.canonical_id == b.canonical_id && a.model == b.model && a.args == b.args &&
           a.devices == b.devices && a.env == b.env;
}

inline bool profile_full_equal(const ProfileSpec& a, const ProfileSpec& b) {
    return a.id == b.id && a.alias_of == b.alias_of && profile_worker_plan_equal(a, b) &&
           a.preload == b.preload && a.idle_timeout_s == b.idle_timeout_s &&
           json_stringify(a.defaults) == json_stringify(b.defaults) &&
           json_stringify(a.capabilities) == json_stringify(b.capabilities);
}

inline bool parse_router_catalog_json(const std::string& json_text, RouterCatalog& out,
                                      std::string& error, uint64_t revision = 1) {
    out = RouterCatalog{};
    out.revision = revision;
    error.clear();

    JsonVal root;
    try {
        root = JsonParser::parse_document(json_text, true);
    } catch (const std::exception& e) {
        error = std::string("invalid profiles JSON: ") + e.what();
        return false;
    }
    if (root.type != JsonVal::Object) {
        error = "profiles root must be a JSON object";
        return false;
    }

    static const std::set<std::string> kTopKeys = {
        "version", "default_model", "activation", "max_queue", "load_timeout_s", "idle_timeout_s", "profiles"
    };
    for (const auto& kv : root.obj) {
        if (!kTopKeys.count(kv.first)) {
            error = "unknown top-level key in profiles catalog: '" + kv.first + "'";
            return false;
        }
    }

    if (root.has("version")) {
        const auto& v = root.at("version");
        if (!v.is_integral_number() || v.as_int() != 1) {
            error = "unsupported profiles catalog version (expected integer 1)";
            return false;
        }
        out.version = 1;
    }

    if (root.has("activation")) {
        const auto& v = root.at("activation");
        if (v.type != JsonVal::String) {
            error = "'activation' must be 'on_demand' or 'explicit'";
            return false;
        }
        if (v.str == "on_demand") out.activation = ActivationPolicy::OnDemand;
        else if (v.str == "explicit") out.activation = ActivationPolicy::Explicit;
        else {
            error = "unknown 'activation' policy: '" + v.str + "' (expected 'on_demand' or 'explicit')";
            return false;
        }
    }

    if (root.has("max_queue")) {
        const auto& v = root.at("max_queue");
        if (!v.is_integral_number() || v.as_int() < 1 || v.as_int() > 4096) {
            error = "'max_queue' must be an integer in [1, 4096]";
            return false;
        }
        out.max_queue = static_cast<int>(v.as_int());
    }
    if (root.has("load_timeout_s")) {
        const auto& v = root.at("load_timeout_s");
        if (!v.is_integral_number() || v.as_int() < 1 || v.as_int() > 3600) {
            error = "'load_timeout_s' must be an integer in [1, 3600]";
            return false;
        }
        out.load_timeout_s = static_cast<int>(v.as_int());
    }
    if (root.has("idle_timeout_s")) {
        const auto& v = root.at("idle_timeout_s");
        if (!v.is_integral_number() || v.as_int() < 0 || v.as_int() > 86400 * 30) {
            error = "'idle_timeout_s' must be a non-negative integer";
            return false;
        }
        out.idle_timeout_s = static_cast<int>(v.as_int());
    }

    if (!root.has("profiles")) {
        error = "missing required 'profiles' field";
        return false;
    }

    std::vector<std::pair<std::string, const JsonVal*>> raw_entries;
    const auto& profs = root.at("profiles");
    if (profs.type == JsonVal::Array) {
        for (const auto& item : profs.arr) {
            if (item.type != JsonVal::Object) {
                error = "each entry in 'profiles' array must be an object";
                return false;
            }
            if (!item.has("id") || item.at("id").type != JsonVal::String) {
                error = "profile entry missing string 'id'";
                return false;
            }
            raw_entries.emplace_back(item.at("id").str, &item);
        }
    } else if (profs.type == JsonVal::Object) {
        for (const auto& kv : profs.obj) {
            if (kv.second.type != JsonVal::Object) {
                error = "profile '" + kv.first + "' must be an object";
                return false;
            }
            raw_entries.emplace_back(kv.first, &kv.second);
        }
    } else {
        error = "'profiles' must be an array or object map";
        return false;
    }

    if (raw_entries.empty()) {
        error = "'profiles' must define at least one profile";
        return false;
    }

    static const std::set<std::string> kProfileKeys = {
        "id", "alias_of", "model", "args", "devices", "env", "preload", "idle_timeout_s", "defaults", "capabilities"
    };

    for (const auto& [entry_id, obj_ptr] : raw_entries) {
        const JsonVal& obj = *obj_ptr;
        if (entry_id.empty() || has_ctl_or_space(entry_id)) {
            error = "invalid profile id: '" + entry_id + "'";
            return false;
        }
        if (out.id_to_index.count(entry_id)) {
            error = "duplicate profile id: '" + entry_id + "'";
            return false;
        }
        for (const auto& kv : obj.obj) {
            if (!kProfileKeys.count(kv.first)) {
                error = "unknown key '" + kv.first + "' in profile '" + entry_id + "'";
                return false;
            }
        }
        if (obj.has("id")) {
            if (obj.at("id").type != JsonVal::String || obj.at("id").str != entry_id) {
                error = "profile '" + entry_id + "' has mismatched 'id' field";
                return false;
            }
        }

        ProfileSpec spec;
        spec.id = entry_id;
        spec.defaults.type = JsonVal::Object;
        spec.capabilities.type = JsonVal::Object;

        if (obj.has("alias_of")) {
            const auto& v = obj.at("alias_of");
            if (v.type != JsonVal::String || v.str.empty() || has_ctl_or_space(v.str)) {
                error = "profile '" + entry_id + "' has invalid 'alias_of'";
                return false;
            }
            spec.alias_of = v.str;
            if (obj.has("model") || obj.has("args") || obj.has("devices") || obj.has("env") || obj.has("preload")) {
                error = "alias profile '" + entry_id + "' cannot override model/args/devices/env/preload";
                return false;
            }
        } else {
            if (!obj.has("model") || obj.at("model").type != JsonVal::String ||
                obj.at("model").str.empty() || has_ctl_char(obj.at("model").str)) {
                error = "profile '" + entry_id + "' requires a non-empty string 'model'";
                return false;
            }
            spec.model = obj.at("model").str;
            spec.canonical_id = entry_id;

            if (obj.has("args")) {
                const auto& a = obj.at("args");
                if (a.type != JsonVal::Array) {
                    error = "profile '" + entry_id + "' field 'args' must be an array of strings";
                    return false;
                }
                for (const auto& el : a.arr) {
                    if (el.type != JsonVal::String || el.str.empty() || has_ctl_char(el.str)) {
                        error = "profile '" + entry_id + "' has invalid element in 'args'";
                        return false;
                    }
                    spec.args.push_back(el.str);
                }
                std::string arg_err;
                if (!validate_worker_args(spec.args, arg_err)) {
                    error = "profile '" + entry_id + "': " + arg_err;
                    return false;
                }
            }

            if (obj.has("devices")) {
                const auto& d = obj.at("devices");
                if (d.type != JsonVal::Array || d.arr.empty()) {
                    error = "profile '" + entry_id + "' field 'devices' must be a non-empty array of integers";
                    return false;
                }
                std::set<int> uniq;
                for (const auto& el : d.arr) {
                    if (!el.is_integral_number() || el.as_int() < 0 || el.as_int() > 63) {
                        error = "profile '" + entry_id + "' has invalid device index in 'devices'";
                        return false;
                    }
                    uniq.insert(static_cast<int>(el.as_int()));
                }
                spec.devices.assign(uniq.begin(), uniq.end());
            } else {
                spec.devices = {0};
            }

            if (obj.has("env")) {
                const auto& e = obj.at("env");
                if (e.type != JsonVal::Object) {
                    error = "profile '" + entry_id + "' field 'env' must be an object";
                    return false;
                }
                for (const auto& kv : e.obj) {
                    if (!is_valid_env_key(kv.first) || kv.second.type != JsonVal::String || has_ctl_char(kv.second.str)) {
                        error = "profile '" + entry_id + "' has invalid env entry '" + kv.first + "'";
                        return false;
                    }
                    spec.env.emplace_back(kv.first, kv.second.str);
                }
            }

            if (obj.has("preload")) {
                if (obj.at("preload").type != JsonVal::Bool) {
                    error = "profile '" + entry_id + "' field 'preload' must be boolean";
                    return false;
                }
                spec.preload = obj.at("preload").b;
            }
            if (obj.has("idle_timeout_s")) {
                const auto& it = obj.at("idle_timeout_s");
                if (!it.is_integral_number() || it.as_int() < 0 || it.as_int() > 86400 * 30) {
                    error = "profile '" + entry_id + "' field 'idle_timeout_s' must be a non-negative integer";
                    return false;
                }
                spec.idle_timeout_s = static_cast<int>(it.as_int());
            }
        }

        if (obj.has("defaults")) {
            if (obj.at("defaults").type != JsonVal::Object) {
                error = "profile '" + entry_id + "' field 'defaults' must be an object";
                return false;
            }
            if (obj.at("defaults").has("model")) {
                error = "profile '" + entry_id + "' defaults must not set 'model'";
                return false;
            }
            spec.defaults = obj.at("defaults");
        }
        if (obj.has("capabilities")) {
            if (obj.at("capabilities").type != JsonVal::Object) {
                error = "profile '" + entry_id + "' field 'capabilities' must be an object";
                return false;
            }
            spec.capabilities = obj.at("capabilities");
        }

        out.id_to_index[spec.id] = out.profiles.size();
        out.profiles.push_back(std::move(spec));
    }

    // Resolve aliases (single hop only -> no cycles or chains).
    for (auto& spec : out.profiles) {
        if (!spec.is_alias()) continue;
        const ProfileSpec* target = out.find(spec.alias_of);
        if (!target) {
            error = "alias '" + spec.id + "' points to unknown profile '" + spec.alias_of + "'";
            return false;
        }
        if (target->is_alias()) {
            error = "alias '" + spec.id + "' cannot target another alias '" + spec.alias_of + "'";
            return false;
        }
        spec.canonical_id = target->id;
        spec.model = target->model;
        spec.devices = target->devices;
    }

    if (root.has("default_model")) {
        const auto& dm = root.at("default_model");
        if (dm.type != JsonVal::String || dm.str.empty()) {
            error = "'default_model' must be a non-empty string";
            return false;
        }
        if (!out.find(dm.str)) {
            error = "'default_model' references unknown profile '" + dm.str + "'";
            return false;
        }
        out.default_model = dm.str;
    }

    return true;
}

inline bool load_router_catalog_file(const std::string& path, RouterCatalog& out,
                                     std::string& error, uint64_t revision = 1) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "cannot open profiles file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return parse_router_catalog_json(ss.str(), out, error, revision);
}

inline std::vector<std::string> build_worker_argv(const std::string& xe_serve_exe,
                                                  const ProfileSpec& canonical,
                                                  int port,
                                                  const std::string& kernels_dir,
                                                  const std::string& internal_api_key,
                                                  const std::string& cors_origin = {}) {
    std::vector<std::string> argv;
    argv.push_back(xe_serve_exe);
    argv.push_back("serve");
#if defined(XE_SERVE_REALTIME)
    if (realtime_profile(canonical)) argv.push_back("--no-auto");
#endif
    argv.push_back("--model");
    argv.push_back(canonical.model);
    argv.push_back("--host");
    argv.push_back("127.0.0.1");
    argv.push_back("--port");
    argv.push_back(std::to_string(port));
    argv.push_back("--served-model-name");
    argv.push_back(canonical.id);
    if (canonical.devices.size() == 1) {
        argv.push_back("--device");
        argv.push_back(std::to_string(canonical.devices[0]));
    } else if (canonical.devices.size() > 1) {
        argv.push_back("--devices");
        argv.push_back(devices_csv(canonical.devices));
    }
    if (!kernels_dir.empty()) {
        argv.push_back("--kernels");
        argv.push_back(kernels_dir);
    }
    if (!internal_api_key.empty()) {
        argv.push_back("--api-key");
        argv.push_back(internal_api_key);
    }
    if (!cors_origin.empty()) {
        argv.push_back("--cors-origin");
        argv.push_back(cors_origin);
    }
    for (const auto& a : canonical.args) argv.push_back(a);
    return argv;
}

inline CatalogDiff diff_catalogs(const RouterCatalog& prev, const RouterCatalog& next) {
    CatalogDiff d;
    for (const auto& p : next.profiles) {
        const ProfileSpec* old_p = prev.find(p.id);
        if (!old_p) {
            d.added.push_back(p.id);
        } else if (!profile_full_equal(*old_p, p)) {
            d.changed.push_back(p.id);
        } else {
            d.unchanged.push_back(p.id);
        }
    }
    for (const auto& p : prev.profiles) {
        if (!next.find(p.id)) d.removed.push_back(p.id);
    }
    return d;
}

// Merge alias/profile request defaults into a parsed JSON request body without overwriting
// explicit client-provided fields. Strips router-only fields (`allow_model_switch`) and rewrites
// `model` to `canonical_id` while preserving tool-call argument key order.
inline std::string apply_profile_request_rewrites(const JsonVal& req_obj,
                                                  const ProfileSpec& profile,
                                                  const std::string& canonical_id) {
    JsonVal merged = req_obj;
    merged.obj.erase("allow_model_switch");
    if (profile.defaults.type == JsonVal::Object) {
        for (const auto& kv : profile.defaults.obj) {
            if (!merged.has(kv.first)) {
                merged.obj[kv.first] = kv.second;
            }
        }
    }
    JsonVal m;
    m.type = JsonVal::String;
    m.str = canonical_id;
    merged.obj["model"] = std::move(m);
    return json_stringify_ordered(merged);
}

} // namespace xe2::router
