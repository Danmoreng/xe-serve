// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// tests/test_serving_moonshot_cpu.cpp built with AddressSanitizer and UndefinedBehaviorSanitizer
// (tests/cpu_suites.py sets the sanitizer flags) to validate wait-free FastChunk DFA, XEP3 I/O,
// 3-way CRC32C, Tokenizer decode arena, and SSE escaping with zero UB or leaks.
#include "test_serving_moonshot_cpu.cpp"
