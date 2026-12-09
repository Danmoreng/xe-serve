#pragma once

#include "json_mini.hpp"
#include "proto_common.hpp"

#include <algorithm>
#include <iterator>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace xe2::responses {

// Snapshots share immutable segments, including images. Flat segment references
// allow a long chain to be released without recursively destroying its ancestors.
class ResponseHistory {
    struct Segment {
        Segment(std::vector<JsonVal>&& value, size_t size) : items(std::move(value)), bytes(size) {}

        const std::vector<JsonVal> items;
        const size_t bytes;
        size_t stored_refs = 0; // Guarded by mutex_. In-flight readers do not mutate it.
    };

    struct Snapshot {
        std::vector<std::shared_ptr<Segment>> segments;
        size_t item_bytes = 0;
        size_t count = 0;

        size_t overhead() const {
            return sizeof(Snapshot) + segments.capacity() * sizeof(segments[0]);
        }
    };

public:
    struct Request {
        std::string previous_id;
        bool store = false;
        std::shared_ptr<const Snapshot> previous;
        std::vector<JsonVal> items;
    };

    enum class Error { None, InvalidInput, UnknownResponse, TooLarge };

    explicit ResponseHistory(size_t max_bytes = 512ULL * 1024 * 1024, size_t max_responses = 128,
                             size_t max_expanded_bytes = 512ULL * 1024 * 1024)
        : max_bytes_(max_bytes), max_responses_(max_responses), max_expanded_bytes_(max_expanded_bytes) {}

    Error expand(JsonVal& body, Request& request) {
        if (const auto* store = proto::jget(body, "store"); store && store->type != JsonVal::Null) {
            if (store->type != JsonVal::Bool) return Error::InvalidInput;
            request.store = store->b;
        }
        if (const auto* prev = proto::jget(body, "previous_response_id"); prev && prev->type != JsonVal::Null) {
            if (prev->type != JsonVal::String || prev->str.empty()) return Error::InvalidInput;
            request.previous_id = prev->str;
            request.previous = lookup(request.previous_id);
            if (!request.previous) return Error::UnknownResponse;
        }
        if (!request.previous && !request.store) return Error::None;

        auto input = body.obj.find("input");
        if (input == body.obj.end()) return Error::InvalidInput;
        if (input->second.type == JsonVal::String) {
            auto message = proto::jv_obj();
            message.obj["role"] = proto::jv_str("user");
            message.obj["content"] = std::move(input->second);
            request.items.push_back(std::move(message));
        } else if (input->second.type == JsonVal::Array) {
            request.items = std::move(input->second.arr);
        } else {
            return Error::InvalidInput;
        }
        const size_t prior_bytes = request.previous ? request.previous->item_bytes : 0;
        if (prior_bytes > max_expanded_bytes_ || vector_bytes(request.items) > max_expanded_bytes_ - prior_bytes)
            return Error::TooLarge;

        auto expanded = proto::jv_arr();
        expanded.arr.reserve((request.previous ? request.previous->count : 0) + request.items.size());
        if (request.previous) {
            for (const auto& segment : request.previous->segments)
                expanded.arr.insert(expanded.arr.end(), segment->items.begin(), segment->items.end());
        }
        if (request.store) {
            expanded.arr.insert(expanded.arr.end(), request.items.begin(), request.items.end());
        } else {
            expanded.arr.insert(expanded.arr.end(), std::make_move_iterator(request.items.begin()),
                                std::make_move_iterator(request.items.end()));
            request.items = std::vector<JsonVal>{};
            request.previous.reset();
        }
        input->second = std::move(expanded);
        body.obj.erase("previous_response_id");
        return Error::None;
    }

    bool remember(std::string id, Request&& request, const std::vector<std::string>& output) {
        if (!request.store || max_responses_ == 0) return false;
        const size_t prior_bytes = request.previous ? request.previous->item_bytes : 0;
        for (const auto& item : output) request.items.push_back(JsonParser::parse(item));
        const size_t segment_bytes = sizeof(Segment) + vector_bytes(request.items);
        auto snapshot = std::make_shared<Snapshot>();
        if (request.previous) {
            snapshot->segments = request.previous->segments;
            snapshot->count = request.previous->count;
        }
        snapshot->count += request.items.size();
        snapshot->item_bytes = prior_bytes + segment_bytes;
        snapshot->segments.push_back(std::make_shared<Segment>(std::move(request.items), segment_bytes));
        const size_t overhead = snapshot->overhead() + id.capacity() + 1
            + sizeof(Entries::value_type) + 2 * sizeof(void*);
        if (snapshot->item_bytes > max_bytes_ || overhead > max_bytes_ - snapshot->item_bytes)
            return false;

        Entries retired;
        {
            std::lock_guard lock(mutex_);
            entries_.emplace_front(std::move(id), std::move(snapshot), overhead);
            const auto& entry = entries_.front();
            used_bytes_ += entry.overhead;
            for (const auto& segment : entry.snapshot->segments) {
                if (segment->stored_refs++ == 0) used_bytes_ += segment->bytes;
            }
            while (entries_.size() > max_responses_ || used_bytes_ > max_bytes_) {
                const auto oldest = std::prev(entries_.end());
                used_bytes_ -= oldest->overhead;
                for (const auto& segment : oldest->snapshot->segments) {
                    if (--segment->stored_refs == 0) used_bytes_ -= segment->bytes;
                }
                retired.splice(retired.end(), entries_, oldest);
            }
        }
        return true;
    }

private:
    struct Entry {
        std::string id;
        std::shared_ptr<const Snapshot> snapshot;
        size_t overhead;
    };
    using Entries = std::list<Entry>;

    // Each child object is accounted for by its enclosing array or map node.
    // Charge map links and string allocation conservatively, including short strings.
    static size_t allocations(const JsonVal& item) {
        size_t bytes = item.str.capacity() + 1 + vector_bytes(item.arr);
        for (const auto& [key, child] : item.obj) {
            bytes += sizeof(std::pair<const std::string, JsonVal>)
                + 4 * sizeof(void*) + key.capacity() + 1 + allocations(child);
        }
        return bytes;
    }

    static size_t vector_bytes(const std::vector<JsonVal>& items) {
        size_t bytes = items.capacity() * sizeof(JsonVal);
        for (const auto& item : items) bytes += allocations(item);
        return bytes;
    }

    std::shared_ptr<const Snapshot> lookup(const std::string& id) {
        std::lock_guard lock(mutex_);
        const auto it = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& entry) {
            return entry.id == id;
        });
        if (it == entries_.end()) return {};
        entries_.splice(entries_.begin(), entries_, it);
        return entries_.front().snapshot;
    }

    const size_t max_bytes_;
    const size_t max_responses_;
    const size_t max_expanded_bytes_;
    size_t used_bytes_ = 0;
    std::mutex mutex_;
    Entries entries_;
};

} // namespace xe2::responses
