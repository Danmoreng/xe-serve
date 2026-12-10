// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU oracle for the XeBit digit recombination used by the hf_int4/xebit3 epilogues.
// The kernel contract is exact integer recombination of the signed hi/lo accumulator pair
// before the single conversion to FP32 scaling. Build from repository root:
//   g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra tests/test_digit_combine_exact_cpu.cpp -o /tmp/test_digit_combine_exact_cpu
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

int64_t exact_digit_combine64(int32_t c_hi, int32_t c_lo) {
    return (static_cast<int64_t>(c_hi) << 8) + static_cast<int64_t>(c_lo);
}

float legacy_digit_combine_f32(int32_t c_hi, int32_t c_lo) {
    return std::fma(256.0f, static_cast<float>(c_hi), static_cast<float>(c_lo));
}

float exact_digit_combine_f32(int32_t c_hi, int32_t c_lo) {
    const int64_t acc64 = exact_digit_combine64(c_hi, c_lo);
    return static_cast<float>(acc64);
}

}  // namespace

int main() {
    constexpr int K = 2048;

    // Constructive K=2048 adversarial witness inside the digit-product ranges:
    // 2046 terms of 64*128, one term of 127*128, and one term of 43*3 sum to 2^24+1.
    // The signed lo accumulator witness is one term of 1*1. Neither uses an out-of-range digit.
    auto constructive_digits = [](int sign, int64_t& c_hi_out, int64_t& c_lo_out) {
        int64_t hi = 0;
        int64_t lo = 0;
        for (int k = 0; k < K; ++k) {
            int a_hi = 64;
            int w = 128;
            if (k == 0) a_hi = 127;
            if (k == 1) {
                a_hi = 43;
                w = 3;
            }
            hi += static_cast<int64_t>(a_hi) * w;
            if (k == 0) lo += 1;
        }
        c_hi_out = sign * hi;
        c_lo_out = sign * lo;
    };

    for (int sign : {1, -1}) {
        int64_t hi64 = 0;
        int64_t lo64 = 0;
        constructive_digits(sign, hi64, lo64);
        check(hi64 == sign * ((int64_t{1} << 24) + 1), "constructive K=2048 witness does not hit 2^24+1");
        const int32_t c_hi = static_cast<int32_t>(hi64);
        const int32_t c_lo = static_cast<int32_t>(lo64);
        const int64_t ref = 256 * static_cast<int64_t>(c_hi) + static_cast<int64_t>(c_lo);
        const int64_t got64 = exact_digit_combine64(c_hi, c_lo);
        check(got64 == ref, "int64 recombination has nonzero error at adversarial K=2048");
        check(static_cast<int32_t>(static_cast<float>(c_hi)) != c_hi,
              "legacy FP32 conversion of c_hi does not lose bits at adversarial K=2048");
        check(legacy_digit_combine_f32(c_hi, c_lo) != exact_digit_combine_f32(c_hi, c_lo),
              "legacy FP32 recombination matches single-rounded exact recombination");
        std::printf("[INFO] sign=%d K=2048 c_hi=%d exact64=%lld legacy_f32=%.9g exact_f32=%.9g\n",
                    sign, c_hi, (long long)got64, legacy_digit_combine_f32(c_hi, c_lo),
                    exact_digit_combine_f32(c_hi, c_lo));
    }

    // Boundary regression: at the audit's exact FP32 c_hi representability limit the legacy
    // expression can survive, but the int64 oracle must remain exact for both signs.
    for (int32_t c_hi : {(int32_t)((1 << 24) - 1), (int32_t)(1 << 24), (int32_t)-((1 << 24) - 1)}) {
        for (int32_t c_lo : {-127, -1, 0, 1, 127}) {
            const int64_t ref = 256 * static_cast<int64_t>(c_hi) + c_lo;
            check(exact_digit_combine64(c_hi, c_lo) == ref, "int64 recombination mismatch near 2^24 boundary");
        }
    }

    // Random int32 pairs far outside the K=2048 bound also recombine exactly as integers. This
    // validates the expression itself rather than a quantization-specific distribution.
    std::mt19937 rng(2048);
    for (int i = 0; i < 4096; ++i) {
        const int32_t c_hi = static_cast<int32_t>(rng());
        const int32_t c_lo = static_cast<int32_t>(rng());
        const int64_t ref = 256 * static_cast<int64_t>(c_hi) + c_lo;
        if (exact_digit_combine64(c_hi, c_lo) != ref) {
            check(false, "random int64 recombination mismatch");
            break;
        }
    }
    check(true, "random int64 recombination sweep completed");

    // The final epilogue is still FP32 arithmetic, so values above 2^24 undergo one correctly
    // rounded conversion. This check documents that the implementation performs only that final
    // conversion and does not round c_hi before recombination.
    const int32_t hi = static_cast<int32_t>((int64_t{1} << 24) + 1);
    const int32_t lo = 1;
    check(exact_digit_combine_f32(hi, lo) == static_cast<float>(exact_digit_combine64(hi, lo)),
          "exact path is not a single final FP32 conversion");

    std::printf("%s (%d checks)\n", g_fail ? "FAILED" : "ALL PASS", g_pass + g_fail);
    return g_fail ? 1 : 0;
}
