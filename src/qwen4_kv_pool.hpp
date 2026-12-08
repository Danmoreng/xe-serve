#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace xe2 {

inline size_t q4_kv_muldiv_floor(size_t value, size_t mul, size_t div) {
    if (div == 0) throw std::invalid_argument("q4_kv_muldiv_floor: zero divisor");
    return (size_t)(((unsigned __int128)value * (unsigned __int128)mul) / (unsigned __int128)div);
}

inline size_t q4_kv_chunks_for_tokens(size_t tokens, size_t bytes_per_token, size_t chunk_bytes) {
    if (tokens == 0 || bytes_per_token == 0) return 0;
    if (chunk_bytes == 0) throw std::invalid_argument("q4_kv_chunks_for_tokens: zero chunk size");
    const size_t bytes = q4_kv_muldiv_floor(tokens, bytes_per_token, 1);
    return (bytes + chunk_bytes - 1) / chunk_bytes;
}

inline std::vector<size_t> q4_tp_balanced_kv_pool_chunks(const std::vector<size_t>& max_chunks,
                                                         const std::vector<size_t>& bytes_per_token,
                                                         size_t chunk_bytes,
                                                         const std::vector<size_t>& allocated_chunks) {
    const size_t n = max_chunks.size();
    if (bytes_per_token.size() != n || allocated_chunks.size() != n) {
        throw std::invalid_argument("q4_tp_balanced_kv_pool_chunks: rank vector size mismatch");
    }
    if (n == 0) return {};
    size_t limiting_tokens = 0;
    for (size_t r = 0; r < n; ++r) {
        if (bytes_per_token[r] == 0) throw std::invalid_argument("q4_tp_balanced_kv_pool_chunks: zero bytes per token");
        const size_t rank_tokens = q4_kv_muldiv_floor(max_chunks[r], chunk_bytes, bytes_per_token[r]);
        if (r == 0 || rank_tokens < limiting_tokens) limiting_tokens = rank_tokens;
    }
    std::vector<size_t> out(n);
    for (size_t r = 0; r < n; ++r) {
        const size_t wanted = q4_kv_chunks_for_tokens(limiting_tokens, bytes_per_token[r], chunk_bytes);
        out[r] = wanted > allocated_chunks[r] ? wanted : allocated_chunks[r];
    }
    return out;
}

} // namespace xe2
