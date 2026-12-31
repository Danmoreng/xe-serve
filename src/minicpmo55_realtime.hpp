// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <functional>
struct HttpServerConfig;
class Tokenizer;
namespace xe2 {
class MiniCPMO55Engine;

void configure_minicpmo55_realtime(HttpServerConfig& cfg, MiniCPMO55Engine& engine, const Tokenizer& tok,
                                   std::function<void()> clear_prefix);
} // namespace xe2
