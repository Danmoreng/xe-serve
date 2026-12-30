// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "json_mini.hpp"
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace xe2 {
struct HttpRequest;

namespace realtime {

struct Event {
    std::string json;
    // Zero denotes a receipt, transcript or other non-cancellable event.
    uint64_t epoch = 0;
};
using Reply = std::vector<Event>;
using Process = std::function<Reply(const JsonVal&)>;

struct ProtocolError {
    std::string code, message;
};

// The caller owns fd and the engine lease. process() is serialized on one
// model thread. The function joins that thread before returning, even on EOF.
void run_socket(int fd, const HttpRequest& req, bool admitted, const Process& process) noexcept;
} // namespace realtime
} // namespace xe2
