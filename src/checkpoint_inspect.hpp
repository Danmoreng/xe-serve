// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <iosfwd>
#include <string>

namespace xe2 {

void inspect_checkpoint(const std::string& model_dir, bool verify_hashes, bool json, std::ostream& out);
int run_checkpoint_inspect(int argc, char** argv);

} // namespace xe2
