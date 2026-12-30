// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Bounded router-owned `previous_response_id` continuation store (Issue #525).
// Survives worker eviction and restart by retaining lightweight turn history and binding
// each response ID to its profile_id, canonical_id, catalog_revision, and access_scope.

#include "json_mini.hpp"

#include <chrono>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe2::router {

struct StoredResponseEntry {
    std::string response_id;
    std::string profile_id;
    std::string canonical_id;
    uint64_t catalog_revision = 0;
    std::string access_scope;     // Authenticated caller scope hash (empty for unauthenticated loopback).
    std::vector<JsonVal> transcript; // Accumulated user/assistant message objects for replay after eviction.
    int64_t created_at_s = 0;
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
    explicit RouterResponsesStore(size_t max_entries = 512, int64_t ttl_s = 3600)
        : max_entries_(max_entries == 0 ? 1 : max_entries), ttl_s_(ttl_s) {}

    void put(StoredResponseEntry entry) {
        std::lock_guard<std::mutex> lk(mu_);
        const int64_t now = now_s();
        if (entry.created_at_s <= 0) entry.created_at_s = now;
        prune_locked(now);
        const std::string id = entry.response_id;
        if (id.empty()) return;
        entries_[id] = std::move(entry);
        order_.push_back(id);
        while (entries_.size() > max_entries_ && !order_.empty()) {
            const std::string oldest = order_.front();
            order_.pop_front();
            entries_.erase(oldest);
        }
    }

    ResolveResponseResult resolve(const std::string& response_id,
                                  const std::string& requested_model,
                                  const std::string& access_scope) {
        std::lock_guard<std::mutex> lk(mu_);
        const int64_t now = now_s();
        prune_locked(now);
        ResolveResponseResult r;
        const auto it = entries_.find(response_id);
        if (it == entries_.end() || it->second.access_scope != access_scope) {
            r.status = ResolveResponseStatus::NotFound;
            r.error = "previous_response_id not found or expired";
            return r;
        }
        if (!requested_model.empty() && requested_model != it->second.profile_id &&
            requested_model != it->second.canonical_id) {
            r.status = ResolveResponseStatus::ModelMismatch;
            r.error = "requested model '" + requested_model +
                      "' conflicts with stored response profile '" + it->second.profile_id + "'";
            return r;
        }
        r.status = ResolveResponseStatus::Ok;
        r.entry = it->second;
        return r;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.size();
    }

    // Build a self-contained `/v1/responses` JSON body with stored history prepended and
    // `previous_response_id` stripped so a freshly respawned worker can continue seamlessly.
    static JsonVal materialize_continuation_body(const JsonVal& req_obj,
                                                 const StoredResponseEntry& prev) {
        JsonVal out = req_obj;
        out.obj.erase("previous_response_id");

        JsonVal items;
        items.type = JsonVal::Array;
        for (const auto& turn : prev.transcript) {
            items.arr.push_back(turn);
        }
        if (req_obj.has("input")) {
            const auto& inp = req_obj.at("input");
            if (inp.type == JsonVal::String) {
                JsonVal msg;
                msg.type = JsonVal::Object;
                JsonVal role; role.type = JsonVal::String; role.str = "user";
                JsonVal content; content.type = JsonVal::String; content.str = inp.str;
                msg.obj["role"] = std::move(role);
                msg.obj["content"] = std::move(content);
                items.arr.push_back(std::move(msg));
            } else if (inp.type == JsonVal::Array) {
                for (const auto& el : inp.arr) items.arr.push_back(el);
            }
        }
        out.obj["input"] = std::move(items);
        return out;
    }

    // Extract newly appended user/assistant turns from a request + non-streaming response object.
    static std::vector<JsonVal> build_next_transcript(const std::vector<JsonVal>& prior,
                                                      const JsonVal& req_obj,
                                                      const JsonVal& resp_obj) {
        std::vector<JsonVal> next = prior;
        if (req_obj.has("input")) {
            const auto& inp = req_obj.at("input");
            if (inp.type == JsonVal::String) {
                JsonVal msg;
                msg.type = JsonVal::Object;
                JsonVal role; role.type = JsonVal::String; role.str = "user";
                JsonVal content; content.type = JsonVal::String; content.str = inp.str;
                msg.obj["role"] = std::move(role);
                msg.obj["content"] = std::move(content);
                next.push_back(std::move(msg));
            } else if (inp.type == JsonVal::Array) {
                for (const auto& el : inp.arr) next.push_back(el);
            }
        }
        std::string assistant_text;
        if (resp_obj.has("output_text") && resp_obj.at("output_text").type == JsonVal::String) {
            assistant_text = resp_obj.at("output_text").str;
        } else if (resp_obj.has("output") && resp_obj.at("output").type == JsonVal::Array) {
            for (const auto& item : resp_obj.at("output").arr) {
                if (item.type != JsonVal::Object || !item.has("content")) continue;
                const auto& c = item.at("content");
                if (c.type == JsonVal::Array) {
                    for (const auto& part : c.arr) {
                        if (part.type == JsonVal::Object && part.has("text") &&
                            part.at("text").type == JsonVal::String) {
                            assistant_text += part.at("text").str;
                        }
                    }
                }
            }
        }
        if (!assistant_text.empty()) {
            JsonVal msg;
            msg.type = JsonVal::Object;
            JsonVal role; role.type = JsonVal::String; role.str = "assistant";
            JsonVal content; content.type = JsonVal::String; content.str = std::move(assistant_text);
            msg.obj["role"] = std::move(role);
            msg.obj["content"] = std::move(content);
            next.push_back(std::move(msg));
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
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (now - it->second.created_at_s > ttl_s_) it = entries_.erase(it);
            else ++it;
        }
    }

    size_t max_entries_;
    int64_t ttl_s_;
    mutable std::mutex mu_;
    std::unordered_map<std::string, StoredResponseEntry> entries_;
    std::deque<std::string> order_;
};

} // namespace xe2::router
