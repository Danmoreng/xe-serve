// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free bit-exactness gate for the XeBit3 k32 unpack used by qwen4_moe_w3a8_dpas_tile128_bf16.
// The reference is the previous q4_swar_u4 body. The candidate keeps sub-scales as uint16.
// Build: g++ -std=c++20 -O2 -o /tmp/test_w3a8_unpack tests/test_w3a8_unpack_cpu.cpp && /tmp/test_w3a8_unpack
#include <cstdint>
#include <cstdio>

static uint32_t pack4_3b(uint32_t lo8, uint32_t hi4) {
    return ((((lo8 & 0x33u) * 0x00001001u) & 0x00030003u) |
            (((lo8 & 0xCCu) * 0x00040040u) & 0x03000300u) |
            ((hi4 * 0x00810204u) & 0x04040404u));
}

static int32_t swar_u4(uint32_t nib4, uint32_t u, uint32_t y_lo, uint32_t y_inv) {
    const uint32_t prod = nib4 * u;
    return (int32_t)(((prod | 0x80808080u) - y_lo) ^ ((prod ^ y_inv) & 0x80808080u));
}

static void unpack_ref(uint32_t lo0, uint32_t lo1, uint32_t hi, uint32_t u0, uint32_t u1, int32_t out[8]) {
    const uint32_t y0_lo  = ((4u * u0) & 0x7Fu) * 0x01010101u;
    const uint32_t y0_inv = (~(4u * u0))        * 0x01010101u;
    const uint32_t y1_lo  = ((4u * u1) & 0x7Fu) * 0x01010101u;
    const uint32_t y1_inv = (~(4u * u1))        * 0x01010101u;
    const uint32_t n[8] = {
        pack4_3b( lo0        & 0xFFu,  hi        & 0xFu),
        pack4_3b((lo0 >>  8) & 0xFFu, (hi >>  4) & 0xFu),
        pack4_3b((lo0 >> 16) & 0xFFu, (hi >>  8) & 0xFu),
        pack4_3b((lo0 >> 24) & 0xFFu, (hi >> 12) & 0xFu),
        pack4_3b( lo1        & 0xFFu, (hi >> 16) & 0xFu),
        pack4_3b((lo1 >>  8) & 0xFFu, (hi >> 20) & 0xFu),
        pack4_3b((lo1 >> 16) & 0xFFu, (hi >> 24) & 0xFu),
        pack4_3b((lo1 >> 24) & 0xFFu, (hi >> 28) & 0xFu)
    };
    for (int i = 0; i < 4; ++i) out[i]     = swar_u4(n[i],     u0, y0_lo, y0_inv);
    for (int i = 0; i < 4; ++i) out[4 + i] = swar_u4(n[4 + i], u1, y1_lo, y1_inv);
}

static uint32_t dswap(uint32_t x, uint32_t m, uint32_t d) {
    const uint32_t t = ((x >> d) ^ x) & m;
    return x ^ t ^ (t << d);
}

static int32_t s8_from_u3(uint32_t nib4, uint16_t u) {
    return (int32_t)((nib4 * (uint32_t)u + (0x80808080u - (uint32_t)u * 0x04040404u)) ^ 0x80808080u);
}

static void unpack_new(uint32_t lo0, uint32_t lo1, uint32_t hi, uint16_t u0, uint16_t u1, int32_t out[8]) {
    const uint32_t l0 = dswap(dswap(lo0, 0x0000F0F0u, 12u), 0x00CC00CCu, 6u);
    const uint32_t l1 = dswap(dswap(lo1, 0x0000F0F0u, 12u), 0x00CC00CCu, 6u);
    const uint32_t h  = dswap(dswap(hi,  0x0000CCCCu, 14u), 0x00AA00AAu, 7u);
    out[0] = s8_from_u3(((l0     ) & 0x03030303u) | ((h << 2) & 0x04040404u), u0);
    out[1] = s8_from_u3(((l0 >> 2) & 0x03030303u) | ((h >> 2) & 0x04040404u), u0);
    out[2] = s8_from_u3(((l0 >> 4) & 0x03030303u) | ((h << 1) & 0x04040404u), u0);
    out[3] = s8_from_u3(((l0 >> 6) & 0x03030303u) | ((h >> 3) & 0x04040404u), u0);
    out[4] = s8_from_u3(((l1     ) & 0x03030303u) | ((h     ) & 0x04040404u), u1);
    out[5] = s8_from_u3(((l1 >> 2) & 0x03030303u) | ((h >> 4) & 0x04040404u), u1);
    out[6] = s8_from_u3(((l1 >> 4) & 0x03030303u) | ((h >> 1) & 0x04040404u), u1);
    out[7] = s8_from_u3(((l1 >> 6) & 0x03030303u) | ((h >> 5) & 0x04040404u), u1);
}

int main() {
    int fails = 0;
    auto check = [&](uint32_t lo0, uint32_t lo1, uint32_t hi, uint32_t u0, uint32_t u1) {
        int32_t a[8], b[8];
        unpack_ref(lo0, lo1, hi, u0, u1, a);
        unpack_new(lo0, lo1, hi, (uint16_t)u0, (uint16_t)u1, b);
        for (int i = 0; i < 8; ++i) {
            if (a[i] != b[i]) {
                if (fails < 8) {
                    std::fprintf(stderr, "mismatch lo0=%08x lo1=%08x hi=%08x u=%u,%u lane %d ref=%08x new=%08x\n",
                                 lo0, lo1, hi, u0, u1, i, (uint32_t)a[i], (uint32_t)b[i]);
                }
                ++fails;
                return;
            }
        }
    };
    for (uint32_t u0 = 1; u0 <= 16; ++u0) {
        for (uint32_t u1 = 1; u1 <= 16; ++u1) {
            check(0, 0, 0, u0, u1);
            check(0xffffffffu, 0xffffffffu, 0xffffffffu, u0, u1);
            check(0x01010101u, 0x02020202u, 0x33333333u, u0, u1);
        }
    }
    uint32_t s = 0x12345678u;
    auto rnd = [&]() {
        s = s * 1664525u + 1013904223u;
        return s;
    };
    for (int i = 0; i < 200000; ++i) {
        const uint32_t u0 = 1u + (rnd() % 16u);
        const uint32_t u1 = 1u + (rnd() % 16u);
        check(rnd(), rnd(), rnd(), u0, u1);
    }
    // Every packed nibble the 3-bit packer can emit is 0..7, which is the domain of s8_from_u3.
    for (uint32_t lo = 0; lo < 256; ++lo) {
        for (uint32_t hi = 0; hi < 16; ++hi) {
            const uint32_t nib4 = pack4_3b(lo, hi);
            for (int b = 0; b < 4; ++b) {
                const uint32_t nib = (nib4 >> (8 * b)) & 0xFFu;
                if (nib > 7u) {
                    std::fprintf(stderr, "pack4_3b emitted nibble %u\n", nib);
                    return 1;
                }
            }
        }
    }
    if (fails) {
        std::fprintf(stderr, "FAIL %d mismatches\n", fails);
        return 1;
    }
    std::printf("ok w3a8 unpack bit-exact (%d random + scale grid)\n", 200000);
    return 0;
}
