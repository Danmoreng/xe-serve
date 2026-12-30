// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Bounded router-owned `previous_response_id` continuation store (Issue #525).
// Survives worker eviction and restart by retaining full structured Responses items
// (messages, reasoning, function_call, custom_tool_call, tool outputs) and binding
// each response ID to its profile_id, canonical_id, model_path, catalog_revision, and access_scope.

#include "json_mini.hpp"

#include <chrono>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe2::router {

struct StoredResponseEntry {
    std::string response_id;
    std::string profile_id;
    std::string canonical_id;
    std::string model_path;          // Resolved canonical model directory when created (blocks silent alias repointing).
    uint64_t catalog_revision = 0;
    std::string access_scope;        // Authenticated caller scope hash (empty for unauthenticated loopback).
    std::vector<JsonVal> transcript; // Structured Responses API input/output items in exact order.
    int64_t created_at_s = 0;
    size_t approx_bytes = 0;
};

enum class ResolveResponseStatus {
    Ok,
    NotFound,
    ModelMismatch,
};

struct ResolveResponseResult {
    ResolveResponseStatus status = ResolveResponseStatus::NotFound;
    StoredResponseEntry entry;
    std::string error;
};

class RouterResponsesStore {
public:
    static constexpr size_t kDefaultMaxBytes = 128ULL * 1024 * 1024;

    explicit RouterResponsesStore(size_t max_entries = 512,
                                  int64_t ttl_s = 3600,
                                  size_t max_bytes = kDefaultMaxBytes)
        : max_entries_(max_entries), ttl_s_(ttl_s), max_bytes_(max_bytes) {}

    static size_t estimate_json_bytes(const JsonVal& v) noexcept {
        size_t n = sizeof(JsonVal) + v.str.size() + v.num_raw.size();
        for (const auto& k : v.key_order) n += sizeof(std::string) + k.size();
        if (v.type == JsonVal::Array) {
            for (const auto& el : v.arr) n += estimate_json_bytes(el);
        } else if (v.type == JsonVal::Object) {
            for (const auto& kv : v.obj) {
                n += sizeof(std::string) + kv.first.size() + 32 + estimate_json_bytes(kv.second);
            }
        }
        return n;
    }

    static size_t estimate_entry_bytes(const StoredResponseEntry& e) noexcept {
        size_t n = sizeof(StoredResponseEntry) + e.response_id.size() + e.profile_id.size() +
                   e.canonical_id.size() + e.model_path.size() + e.access_scope.size() + 64;
        for (const auto& item : e.transcript) n += estimate_json_bytes(item);
        return n;
    }

    bool put(StoredResponseEntry entry) {
        std::lock_guard<std::mutex> lk(mu_);
        if (max_entries_ == 0 || max_bytes_ == 0 || entry.response_id.empty()) return false;
        const int64_t now = now_s();
        if (entry.created_at_s <= 0) entry.created_at_s = now;
        prune_locked(now);

        entry.approx_bytes = estimate_entry_bytes(entry);
        if (entry.approx_bytes > max_bytes_) {
            return false; // Refuse oversized entry without evicting existing history.
        }

        const std::string id = entry.response_id;
        if (auto existing = index_.find(id); existing != index_.end()) {
            total_bytes_ -= existing->second->approx_bytes;
            lru_.erase(existing->second);
            index_.erase(existing);
        }

        total_bytes_ += entry.approx_bytes;
        lru_.push_front(std::move(entry));
        index_[id] = lru_.begin();

        while ((lru_.size() > max_entries_ || total_bytes_ > max_bytes_) && !lru_.empty()) {
            auto back_it = std::prev(lru_.end());
            total_bytes_ -= back_it->approx_bytes;
            index_.erase(back_it->response_id);
            lru_.erase(back_it);
        }
        return true;
    }

    // Look up a stored response by ID and caller access scope (updating LRU recency on hit).
    ResolveResponseResult lookup(const std::string& response_id, const std::string& access_scope) {
        std::lock_guard<std::mutex> lk(mu_);
        const int64_t now = now_s();
        prune_locked(now);
        ResolveResponseResult r;
        const auto it = index_.find(response_id);
        if (it == index_.end() || it->second->access_scope != access_scope) {
            r.status = ResolveResponseStatus::NotFound;
            r.error = "previous_response_id not found or expired";
            return r;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        r.status = ResolveResponseStatus::Ok;
        r.entry = *it->second;
        return r;
    }

    ResolveResponseResult resolve(const std::string& response_id,
                                  const std::string& requested_model,
                                  const std::string& access_scope,
                                  bool allow_model_switch = false) {
        ResolveResponseResult r = lookup(response_id, access_scope);
        if (r.status != ResolveResponseStatus::Ok) return r;
        if (!allow_model_switch && !requested_model.empty() &&
            requested_model != r.entry.profile_id && requested_model != r.entry.canonical_id) {
            r.status = ResolveResponseStatus::ModelMismatch;
            r.error = "requested model '" + requested_model +
                      "' conflicts with stored response profile '" + r.entry.profile_id + "'";
            return r;
        }
        return r;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return lru_.size();
    }

    size_t bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return total_bytes_;
    }

    static JsonVal make_text_message_item(const std::string& role_str, const std::string& content_str) {
        JsonVal msg;
        msg.type = JsonVal::Object;
        JsonVal ty; ty.type = JsonVal::String; ty.str = "message";
        JsonVal role; role.type = JsonVal::String; role.str = role_str;
        JsonVal content; content.type = JsonVal::String; content.str = content_str;
        msg.obj["type"] = std::move(ty);
        msg.obj["role"] = std::move(role);
        msg.obj["content"] = std::move(content);
        return msg;
    }

    // Build a self-contained `/v1/responses` JSON body with stored history prepended and
    // router-handled keys (`previous_response_id`, `allow_model_switch`) stripped so any freshly
    // spawned (or explicitly switched) worker can continue seamlessly.
    static JsonVal materialize_continuation_body(const JsonVal& req_obj,
                                                 const StoredResponseEntry& prev) {
        JsonVal out = req_obj;
        out.obj.erase("previous_response_id");
        out.obj.erase("allow_model_switch");

        JsonVal items;
        items.type = JsonVal::Array;
        items.arr.reserve(prev.transcript.size() + 1);
        for (const auto& turn : prev.transcript) {
            items.arr.push_back(turn);
        }
        if (req_obj.has("input")) {
            const auto& inp = req_obj.at("input");
            if (inp.type == JsonVal::String) {
                items.arr.push_back(make_text_message_item("user", inp.str));
            } else if (inp.type == JsonVal::Array) {
                for (const auto& el : inp.arr) items.arr.push_back(el);
            }
        }
        out.obj["input"] = std::move(items);
        return out;
    }

    // Append current request input items + structured response output items verbatim in order
    // (preserving `reasoning`, `function_call`, `custom_tool_call`, `message`, etc.).
    // Falls back to `output_text` only when the `output` array is absent or empty.
    static std::vector<JsonVal> build_next_transcript(const std::vector<JsonVal>& prior,
                                                      const JsonVal& req_obj,
                                                      const JsonVal& resp_obj) {
        std::vector<JsonVal> next = prior;
        if (req_obj.has("input")) {
            const auto& inp = req_obj.at("input");
            if (inp.type == JsonVal::String) {
                next.push_back(make_text_message_item("user", inp.str));
            } else if (inp.type == JsonVal::Array) {
                for (const auto& el : inp.arr) next.push_back(el);
            }
        }

        bool appended_structured = false;
        if (resp_obj.has("output") && resp_obj.at("output").type == JsonVal::Array) {
            for (const auto& item : resp_obj.at("output").arr) {
                if (item.type == JsonVal::Object) {
                    next.push_back(item);
                    appended_structured = true;
                }
            }
        }
        if (!appended_structured && resp_obj.has("output_text") &&
            resp_obj.at("output_text").type == JsonVal::String &&
            !resp_obj.at("output_text").str.empty()) {
            next.push_back(make_text_message_item("assistant", resp_obj.at("output_text").str));
        }
        return next;
    }

private:
    static int64_t now_s() {
        return std::chrono::duration_cast<std::chrono::seconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    void prune_locked(int64_t now) {
        if (ttl_s_ <= 0) return;
        for (auto it = lru_.begin(); it != lru_.end();) {
            if (now - it->created_at_s > ttl_s_) {
                total_bytes_ -= it->approx_bytes;
                index_.erase(it->response_id);
                it = lru_.erase(it);
            } else {
                ++it;
            }
        }
    }

    size_t max_entries_;
    int64_t ttl_s_;
    size_t max_bytes_;
    mutable std::mutex mu_;
    std::list<StoredResponseEntry> lru_;
    std::unordered_map<std::string, std::list<StoredResponseEntry>::iterator> index_;
    size_t total_bytes_ = 0;
};

} // namespace xe2::router
