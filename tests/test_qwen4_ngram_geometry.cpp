// CPU golden test for the width-parameterized Qwen4 n-gram PLE table (src/qwen4_ngram.hpp).
// No GPU, no Level Zero. Writes synthetic tables to a temp directory and checks:
//   - v1 header (16 heads = 2 x 8, Qwen4-35B-A3B, ple_embed_dim 2048) still gathers exactly as before,
//   - v2 header, 16 heads = 2 x 8, head_dim 160 (Flash-Next, ple_embed_dim 2560, LM4 row_bytes 80) gathers [M, 2560] rows
//     for formats BF16 / INT8_ROW / LM4 under mmap-demand and NVMe(O_DIRECT or pread fallback) residency, decoding with
//     the 16 centroids stored in THAT header (a codebook that differs from the Qwen4-35B-A3B one),
//   - v2 header, 20 heads x 128 (generic width) still gathers,
//   - the config cross-check (ple_embed_dim / heads_per_ngram / ngram_size / head_dim) and malformed headers fail closed.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc -o /tmp/test_qwen4_ngram_geometry tests/test_qwen4_ngram_geometry.cpp -lpthread
//   /tmp/test_qwen4_ngram_geometry
#include "../src/qwen4_ngram.hpp"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <functional>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond)                                                       \
    do {                                                                  \
        if (cond) { ++g_pass; }                                           \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
    } while (0)

static bool throws_with(const std::function<void()>& f, const char* needle) {
    try { f(); } catch (const std::exception& e) { return std::string(e.what()).find(needle) != std::string::npos; }
    return false;
}

struct Spec {
    int version;               // 1 or 2
    Qwen4NgramFormat fmt;
    int heads_per_ngram;       // 8 (v1, Flash-Next) or 10 (generic v2)
    int head_dim = 128;        // 128 or 160
};

static uint32_t row_bytes_of(const Spec& sp) { return Qwen4NgramTable::expected_row_bytes((uint32_t)sp.fmt, (uint32_t)sp.head_dim); }

static uint64_t head_vocab(int h) { return 1009 + 37 * (uint64_t)h; }  // distinct small prime-ish vocab per head

// Deterministic head_dim-element reference row for a global row id (values chosen exactly representable in BF16 / INT8*scale).
static void ref_row_values(uint64_t row, float* out, int hd) {
    for (int i = 0; i < hd; ++i) out[i] = (float)(((int)((row * 131 + (uint64_t)i * 7) % 61)) - 30) * 0.25f;
}

static std::string make_table(const std::string& dir, const Spec& sp, uint64_t& num_rows_out, float* lm4_centroids) {
    const int nh = 2 * sp.heads_per_ngram;
    uint64_t vocab[32], offs[32], rows = 0;
    for (int h = 0; h < nh; ++h) { vocab[h] = head_vocab(h); offs[h] = rows; rows += vocab[h]; }
    num_rows_out = rows;
    const uint32_t rb = row_bytes_of(sp);
    const int hd = sp.head_dim;
    std::vector<uint8_t> file(Qwen4NgramTable::kDataOffset + (size_t)rows * rb, 0);
    auto put_common = [&](auto& hdr) {
        std::memcpy(hdr.magic, "XE4NGR1\0", 8);
        hdr.format = (uint32_t)sp.fmt; hdr.num_rows = rows; hdr.head_dim = (uint32_t)hd; hdr.row_bytes = rb;
        hdr.eos_token_id = 248044; hdr.multipliers[0] = 1000003; hdr.multipliers[1] = 998244353; hdr.multipliers[2] = 19260817;
    };
    if (sp.version == 1) {
        Qwen4NgramHeader h{}; put_common(h); h.version = 1;
        for (int i = 0; i < 16; ++i) { h.vocab_sizes[i] = vocab[i]; h.offsets[i] = offs[i]; }
        if (sp.fmt == Qwen4NgramFormat::LM4_GLOBAL_ROW128) std::memcpy(h.reserved, lm4_centroids, 64);
        std::memcpy(file.data(), &h, sizeof(h));
    } else {
        Qwen4NgramHeaderV2 h{}; put_common(h); h.version = 2; h.num_heads = (uint32_t)nh; h.heads_per_ngram = (uint32_t)sp.heads_per_ngram;
        for (int i = 0; i < nh; ++i) { h.vocab_sizes[i] = vocab[i]; h.offsets[i] = offs[i]; }
        if (sp.fmt == Qwen4NgramFormat::LM4_GLOBAL_ROW128) std::memcpy(h.reserved, lm4_centroids, 64);
        std::memcpy(file.data(), &h, sizeof(h));
    }
    for (uint64_t r = 0; r < rows; ++r) {
        uint8_t* dst = file.data() + Qwen4NgramTable::kDataOffset + (size_t)r * rb;
        float v[160]; ref_row_values(r, v, hd);
        if (sp.fmt == Qwen4NgramFormat::BF16) {
            for (int i = 0; i < hd; ++i) { uint16_t b = Qwen4NgramTable::f32_to_bf16_rn(v[i]); std::memcpy(dst + 2 * i, &b, 2); }
        } else if (sp.fmt == Qwen4NgramFormat::INT8_ROW128) {
            const float sc = 0.25f;
            for (int i = 0; i < hd; ++i) dst[i] = (uint8_t)(int8_t)std::lround(v[i] / sc);
            uint16_t sb = Qwen4NgramTable::f32_to_bf16_rn(sc); std::memcpy(dst + hd, &sb, 2);
        } else {  // LM4: nibble index = row-dependent pattern; value = centroid[idx]
            for (int i = 0; i < hd / 2; ++i) dst[i] = (uint8_t)(((r + 2u * i) % 16u) | ((((r + 2u * i + 1u) * 5u) % 16u) << 4));
        }
    }
    const std::string path = dir + "/ngram_v" + std::to_string(sp.version) + "_f" + std::to_string((int)sp.fmt) + "_h" + std::to_string(nh) + "_d" + std::to_string(hd) + ".bin";
    FILE* f = std::fopen(path.c_str(), "wb");
    std::fwrite(file.data(), 1, file.size(), f);
    std::fclose(f);
    return path;
}

static void ref_hash(const Qwen4NgramTable& t, const int32_t* hist, int pos, std::vector<uint64_t>& rows) {
    int64_t t0 = hist[pos], t1 = pos >= 1 ? hist[pos - 1] : t.eos_token_id, t2 = pos >= 2 ? hist[pos - 2] : t.eos_token_id;
    if (t1 == t.eos_token_id) t2 = t.eos_token_id;
    uint64_t b2 = (uint64_t)((t0 * t.multipliers[0]) ^ (t1 * t.multipliers[1]));
    uint64_t b3 = (uint64_t)((int64_t)b2 ^ (t2 * t.multipliers[2]));
    rows.assign(t.num_heads, 0);
    for (uint32_t h = 0; h < t.num_heads; ++h) rows[h] = ((h < t.heads_per_ngram ? b2 : b3) % head_vocab((int)h)) + 0;  // + offset below
    uint64_t off = 0;
    for (uint32_t h = 0; h < t.num_heads; ++h) { rows[h] += off; off += head_vocab((int)h); }
}

static float expected_elem(const Spec& sp, const float* lm4, uint64_t row, int i) {
    float v[160]; ref_row_values(row, v, sp.head_dim);
    if (sp.fmt == Qwen4NgramFormat::LM4_GLOBAL_ROW128) {
        const int pk_i = i >> 1;
        const uint8_t pk = (uint8_t)(((row + 2u * pk_i) % 16u) | ((((row + 2u * pk_i + 1u) * 5u) % 16u) << 4));
        const uint8_t idx = (i & 1) ? (pk >> 4) : (pk & 0xF);
        return Qwen4NgramTable::bf16_to_f32(Qwen4NgramTable::f32_to_bf16_rn(lm4[idx]));
    }
    return v[i];
}

static void run_case(const std::string& dir, const Spec& sp, const char* residency) {
    // Not the Qwen4-35B-A3B codebook (-0.66562 ... 0.65762): the loader must decode with whatever the header stores.
    float lm4[16]; for (int i = 0; i < 16; ++i) lm4[i] = -1.5f + 0.2f * (float)i + (sp.head_dim == 160 ? 0.0137f * (float)(i * i % 5) : 0.f);
    uint64_t rows = 0;
    const std::string path = make_table(dir, sp, rows, lm4);
    Qwen4NgramTable t;
    t.load(path, /*require_mlock=*/false, residency, /*cache_mb=*/16);
    const int nh = 2 * sp.heads_per_ngram;
    CHECK((int)t.num_heads == nh);
    CHECK((int)t.heads_per_ngram == sp.heads_per_ngram);
    CHECK(t.row_width() == nh * sp.head_dim);
    CHECK((int)t.head_dim == sp.head_dim);
    CHECK(t.row_bytes == row_bytes_of(sp));
    CHECK(t.num_rows == rows);
    CHECK(Qwen4NgramTable::peek_geometry(path).num_heads == (uint32_t)nh);
    CHECK(Qwen4NgramTable::peek_geometry(path).head_dim == (uint32_t)sp.head_dim);
    CHECK(Qwen4NgramTable::peek_format(path) == sp.fmt);
    // gather: M = 1, 5 (<= 16 fast/pool path) and 40 (> 16 chunked path)
    std::mt19937 rng(99 + sp.version + (int)sp.fmt);
    for (int M : {1, 5, 40}) {
        std::vector<int32_t> hist((size_t)M + 4);
        for (auto& x : hist) x = (int32_t)(rng() % 150000);
        hist[1] = (int32_t)t.eos_token_id;  // exercise the eos reset rule
        const int pos0 = 2;
        const int hd = sp.head_dim;
        std::vector<uint16_t> out((size_t)M * nh * hd + 64, 0xFFFF);   // 64 guard words past the extent
        t.gather_batch(hist.data(), pos0, M, out.data());
        size_t bad = 0;
        for (int m = 0; m < M; ++m) {
            std::vector<uint64_t> rr; ref_hash(t, hist.data(), pos0 + m, rr);
            for (int h = 0; h < nh; ++h)
                for (int i = 0; i < hd; ++i) {
                    const float want = expected_elem(sp, lm4, rr[h], i);
                    const uint16_t wb = Qwen4NgramTable::f32_to_bf16_rn(want);
                    if (out[((size_t)m * nh + h) * hd + i] != wb) ++bad;
                }
        }
        CHECK(bad == 0);
        for (size_t g = (size_t)M * nh * hd; g < out.size(); ++g) CHECK(out[g] == 0xFFFF);   // no write past the extent
    }
    ::unlink(path.c_str());
}

int main() {
    char tmpl[] = "/tmp/q4ngram_XXXXXX";
    const char* dir = mkdtemp(tmpl);
    if (!dir) { std::perror("mkdtemp"); return 2; }
    int section = 0;
    auto sec = [&](const char* name, const std::function<void()>& fn) {
        const int p0 = g_pass, f0 = g_fail; ++section; fn();
        std::printf("PASS %d: %s (%d checks%s)\n", section, name, g_pass - p0, g_fail == f0 ? "" : ", WITH FAILURES");
    };
    sec("v1 header, 16 heads, Qwen4-35B-A3B layout (BF16/INT8/LM4, mmap + nvme)", [&] {
        for (auto f : {Qwen4NgramFormat::BF16, Qwen4NgramFormat::INT8_ROW128, Qwen4NgramFormat::LM4_GLOBAL_ROW128})
            for (const char* r : {"mmap", "nvme"}) run_case(dir, Spec{1, f, 8}, r);
    });
    sec("v2 header, 16 heads = 2 x 8, head_dim 160, Flash-Next layout (BF16/INT8/LM4 row_bytes 80, mmap + nvme)", [&] {
        for (auto f : {Qwen4NgramFormat::BF16, Qwen4NgramFormat::INT8_ROW128, Qwen4NgramFormat::LM4_GLOBAL_ROW128})
            for (const char* r : {"mmap", "nvme"}) run_case(dir, Spec{2, f, 8, 160}, r);
    });
    sec("v2 header, 20 heads x 128 (generic width) still gathers", [&] {
        for (auto f : {Qwen4NgramFormat::BF16, Qwen4NgramFormat::INT8_ROW128, Qwen4NgramFormat::LM4_GLOBAL_ROW128})
            for (const char* r : {"mmap", "nvme"}) run_case(dir, Spec{2, f, 10, 128}, r);
    });
    sec("config cross-check fails closed", [&] {
        Qwen4NgramTable::check_geometry(16, 8, 128, 2048, 8, 3);    // Qwen4-35B-A3B must pass
        Qwen4NgramTable::check_geometry(16, 8, 160, 2560, 8, 3);    // Flash-Next (16 x 160) must pass
        Qwen4NgramTable::check_geometry(20, 10, 128, 2560, 10, 3);  // generic 20 x 128 must pass
        CHECK(throws_with([] { Qwen4NgramTable::check_geometry(16, 8, 128, 2560, 10, 3); }, "heads_per_ngram"));
        CHECK(throws_with([] { Qwen4NgramTable::check_geometry(16, 8, 128, 2560, 8, 3); }, "row width"));   // 16 x 128 table vs a 2560 config
        CHECK(throws_with([] { Qwen4NgramTable::check_geometry(16, 8, 160, 2048, 8, 3); }, "row width"));   // 16 x 160 table vs a 2048 config
        CHECK(throws_with([] { Qwen4NgramTable::check_geometry(16, 8, 160, 2560, 8, 4); }, "ngram_size"));
    });
    sec("malformed headers fail closed", [&] {
        // v2 header whose num_heads != 2 * heads_per_ngram
        std::vector<uint8_t> file(4096 + 256, 0);
        Qwen4NgramHeaderV2 h{};
        std::memcpy(h.magic, "XE4NGR1\0", 8); h.version = 2; h.format = 0; h.num_rows = 1; h.head_dim = 128; h.row_bytes = 256;
        h.num_heads = 21; h.heads_per_ngram = 10;
        std::memcpy(file.data(), &h, sizeof(h));
        std::string p = std::string(dir) + "/bad_heads.bin";
        FILE* f = std::fopen(p.c_str(), "wb"); std::fwrite(file.data(), 1, file.size(), f); std::fclose(f);
        CHECK(throws_with([&] { Qwen4NgramTable::peek_geometry(p); }, "head geometry"));
        // v2 with 33 heads (> kMaxHeads)
        h.num_heads = 34; h.heads_per_ngram = 17;
        std::memcpy(file.data(), &h, sizeof(h));
        f = std::fopen(p.c_str(), "wb"); std::fwrite(file.data(), 1, file.size(), f); std::fclose(f);
        CHECK(throws_with([&] { Qwen4NgramTable::peek_geometry(p); }, "head geometry"));
        // unknown version
        h.version = 3; h.num_heads = 20; h.heads_per_ngram = 10;
        std::memcpy(file.data(), &h, sizeof(h));
        f = std::fopen(p.c_str(), "wb"); std::fwrite(file.data(), 1, file.size(), f); std::fclose(f);
        CHECK(throws_with([&] { Qwen4NgramTable::peek_geometry(p); }, "magic/version"));
        // row_bytes lie
        h.version = 2; h.row_bytes = 64;
        std::memcpy(file.data(), &h, sizeof(h));
        f = std::fopen(p.c_str(), "wb"); std::fwrite(file.data(), 1, file.size(), f); std::fclose(f);
        CHECK(throws_with([&] { Qwen4NgramTable::peek_geometry(p); }, "row_bytes"));
        // head_dim 160 with the head_dim 128 LM4 row size (64) and the INT4_HAD128 format (needs 128-wide blocks)
        h.head_dim = 160; h.format = 3; h.row_bytes = 64;
        std::memcpy(file.data(), &h, sizeof(h));
        f = std::fopen(p.c_str(), "wb"); std::fwrite(file.data(), 1, file.size(), f); std::fclose(f);
        CHECK(throws_with([&] { Qwen4NgramTable::peek_geometry(p); }, "row_bytes"));
        h.format = 2; h.row_bytes = 82;
        std::memcpy(file.data(), &h, sizeof(h));
        f = std::fopen(p.c_str(), "wb"); std::fwrite(file.data(), 1, file.size(), f); std::fclose(f);
        CHECK(throws_with([&] { Qwen4NgramTable::peek_geometry(p); }, "unsupported format or head_dim"));
        h.format = 3; h.head_dim = 144; h.row_bytes = 72;
        std::memcpy(file.data(), &h, sizeof(h));
        f = std::fopen(p.c_str(), "wb"); std::fwrite(file.data(), 1, file.size(), f); std::fclose(f);
        CHECK(throws_with([&] { Qwen4NgramTable::peek_geometry(p); }, "unsupported format or head_dim"));
        ::unlink(p.c_str());
    });
    ::rmdir(dir);
    std::printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
