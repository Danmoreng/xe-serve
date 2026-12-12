// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once

#include "../json_mini.hpp"

namespace xe2::imagegen {

// ComfyUI BuildJsonPromptIdeogram followed by ConvertDictionaryToString.
// Provide "elements" with [ymin,xmin,ymax,xmax] on a 0..1000 grid, or
// "boxes" with pixel x,y,width,height on a width x height canvas. Elements
// are ordered from background to foreground. UTF-8 output is a model input.
std::string structured_prompt(const JsonVal& spec);

} // namespace xe2::imagegen
