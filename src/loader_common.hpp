// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Checkpoint plumbing shared by the safetensors model loaders
// (gemma4_model.cpp, llama_model.cpp, qwen3_hybrid_model.cpp): shape validation
// and the Hadamard sign-vector upload loop.
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>
#include <unordered_map>

#include "hadamard_signs.hpp"
#include "json_mini.hpp"
#include "l0_runtime.hpp"
#include "safetensors.hpp"

namespace xe2 {

// Fail closed on any dtype, rank, shape or byte-size deviation from the
// checkpoint contract the engine was written against.
inline void check_tensor(const TensorView& tv, const std::string& name,
                         const char* dtype, std::initializer_list<int64_t> shape) {
    if (tv.dtype != dtype) {
        throw std::runtime_error("Fail-closed dtype mismatch for " + name +
                                 ": expected " + dtype + ", got " + tv.dtype);
    }
    if (tv.shape.size() != shape.size()) {
        throw std::runtime_error("Fail-closed rank mismatch for " + name);
    }
    size_t idx = 0, elem = 1;
    for (int64_t s : shape) {
        if (tv.shape[idx] != s) {
            throw std::runtime_error("Fail-closed shape mismatch for " + name +
                                     " dim " + std::to_string(idx) + ": expected " +
                                     std::to_string(s) + ", got " + std::to_string(tv.shape[idx]));
        }
        elem *= (size_t)s;
        ++idx;
    }
    size_t bpe = (tv.dtype == "F32" || tv.dtype == "I32") ? 4 :
                 (tv.dtype == "BF16" || tv.dtype == "F16" || tv.dtype == "I16") ? 2 : 1;
    if (tv.nbytes != elem * bpe) {
        throw std::runtime_error("Fail-closed byte-size mismatch for " + name);
    }
}

// Generates, SHA-256 verifies and uploads the Hadamard sign vectors declared in
// quant_config.sign_sha256_by_k, keyed by K. Fails closed on a malformed key, a
// non-string digest or (inside make_hadamard_signs) a digest mismatch.
inline void upload_hadamard_signs(L0Runtime& l0, const JsonVal& qc, uint64_t had_seed,
                                  std::unordered_map<int, void*>& signs_by_k) {
    const auto& sha_map = qc.at("sign_sha256_by_k").obj;
    for (const auto& kv : sha_map) {
        size_t parsed = 0;
        int K = std::stoi(kv.first, &parsed);
        if (parsed != kv.first.size() || K <= 0 || K % 64 != 0) {
            throw std::runtime_error("Invalid sign_sha256_by_k key: " + kv.first);
        }
        if (kv.second.type != JsonVal::String) {
            throw std::runtime_error("Non-string Hadamard SHA-256 for K=" + kv.first);
        }
        auto signs = make_hadamard_signs(K, had_seed, kv.second.as_str(), true);
        void* d_s = l0.alloc_device(signs.size(), 64);
        l0.h2d(d_s, signs.data(), signs.size());
        l0.sync();
        signs_by_k[K] = d_s;
    }
}

// Chunked host-to-device upload (32 MiB slices with sync between chunks for large tensors).
inline void h2d_chunked(L0Runtime& l0, void* dst_dev, const void* src_host, size_t nbytes) {
    constexpr size_t kChunk = 32ULL << 20;
    const uint8_t* sp = static_cast<const uint8_t*>(src_host);
    uint8_t* dp = static_cast<uint8_t*>(dst_dev);
    size_t off = 0;
    while (off < nbytes) {
        const size_t len = std::min(kChunk, nbytes - off);
        l0.h2d(dp + off, sp + off, len);
        l0.sync();
        off += len;
    }
}

// Look up `name` in `st`, verify exact dtype and shape, or throw with `tag`.
inline const TensorView& expect_bf16_tensor(const SafetensorsStore& st, const std::string& name,
                                            const std::vector<int64_t>& shape, const char* tag) {
    if (!st.has(name)) throw std::runtime_error(std::string(tag) + ": missing tensor " + name + " (fail-closed)");
    const auto& ti = st.get(name);
    if (ti.dtype != "BF16") throw std::runtime_error(std::string(tag) + ": " + name + " is " + ti.dtype + ", expected BF16 (fail-closed)");
    if (ti.shape != shape) {
        std::string got, want;
        for (auto d : ti.shape) got += std::to_string(d) + ",";
        for (auto d : shape) want += std::to_string(d) + ",";
        throw std::runtime_error(std::string(tag) + ": " + name + " has shape [" + got + "], expected [" + want + "] (fail-closed)");
    }
    return ti;
}

// Allocate 64-byte-aligned device memory and copy a raw TensorView buffer to device.
inline void* upload_bf16_tensor(L0Runtime& l0, const TensorView& tv) {
    void* d = l0.alloc_device(tv.nbytes, 64);
    l0.h2d(d, tv.data, tv.nbytes);
    return d;
}

} // namespace xe2
