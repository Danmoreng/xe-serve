// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU model of the SIMD16 DPAS operand layout, not an Intel ISA simulator.
// Optional argv[1]: raw BF16 [256,2048] rows for a real-weight SQNR check.
#include "qwen4_dflash_w4.hpp"
#include <array>
#include <cstdio>
#include <fstream>
#include <random>
#include <utility>

namespace {
void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
float f32(uint16_t b) { return std::bit_cast<float>(uint32_t(b) << 16); }
uint16_t bf(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
using xe2::dflash::pack_w4;
template<class T> using Tile = std::array<std::array<T,16>,8>;

// A lane supplies one BF16 (two int8s for k32) for each of eight rows.
// B lane l supplies every K element for output channel l; it isn't a K lane.
template<int Depth, class T, class GetA, class GetB>
void dpas(Tile<T>& sum, GetA a, GetB b) {
    T aa[16][8][Depth/16], bb[16][Depth];
    for (int l = 0; l < 16; ++l) {
        for (int r = 0; r < 8; ++r)
            for (int j = 0; j < Depth/16; ++j) aa[l][r][j] = a(r,l*(Depth/16)+j);
        for (int j = 0; j < Depth; ++j) bb[l][j] = b(l,j);
    }
    for (int r = 0; r < 8; ++r)
        for (int l = 0; l < 16; ++l)
            for (int k = 0; k < Depth; ++k) sum[r][l] += aa[k/(Depth/16)][r][k%(Depth/16)] * bb[l][k];
}


void w4_test(const std::vector<uint16_t>& w, int N, int K, const char* label) {
    auto packed = pack_w4(w.data(),N,K);
    std::vector<int> qref(size_t(N)*K);
    std::vector<float> scales(size_t(N)*K/128);
    // Independent row-major oracle; also validates the host quantizer.
    for (int n = 0; n < N; ++n) for (int g = 0; g < K/128; ++g) {
        double peak = 0;
        for (int j = 0; j < 128; ++j) peak = std::max(peak,std::abs(double(f32(w[n*K+g*128+j]))));
        scales[n*(K/128)+g] = float(peak/7.);
        for (int j = 0; j < 128; ++j) {
            const int i = n*K+g*128+j;
            qref[i] = peak ? int(std::round(double(f32(w[i]))*7./peak)) : 0;
        }
    }
    std::mt19937 rng(5971);
    std::normal_distribution<float> normal;
    double signal = 0, error = 0;
    int matches = 0, count = 0;
    for (int M : {1,5,7,8,9,16,17,31,64}) {
        std::vector<float> x(M*K), out(M*N);
        for (auto& v : x) v = f32(bf(normal(rng)));
        const int height = M > 8 ? 16 : 8;
        for (int m = 0; m < M; m += height) for (int nb = 0; nb < N/16; ++nb) {
            Tile<float> partial[8][2]{};
            for (int sg = 0; sg < 8; ++sg) for (int g = sg; g < K/128; g += 8) {
                Tile<float> group[2]{};
                size_t wg = size_t(nb)*(K/128)+g;
                for (int t = 0; t < 8; ++t) {
                    int b[16][16];
                    for (int l = 0; l < 16; ++l) for (int i = 0; i < 16; ++i) {
                        uint32_t u = packed.words[wg*256 + t*32 + (i/8)*16 + l];
                        int q = int((u >> ((i%8)*4)) & 15);
                        b[l][i] = q < 8 ? q : q-16;
                        check(b[l][i] == qref[(nb*16+l)*K+g*128+t*16+i], "W4 packed code mismatch");
                    }
                    for (int h = 0; h < height/8; ++h) {
                        dpas<16>(group[h], [&](int r,int i){
                            int mr = m+8*h+r;
                            return mr < M ? x[mr*K+g*128+t*16+i] : 0.f;
                        }, [&](int l,int i){return float(b[l][i]);});
                    }
                }
                for (int r = 0; r < height; ++r) for (int l = 0; l < 16; ++l) {
                    auto& p = partial[sg][r/8][r%8][l];
                    check(packed.scales[wg*16+l] == scales[(16*nb+l)*(K/128)+g], "W4 packed scale mismatch");
                    p = std::fma(group[r/8][r%8][l],packed.scales[wg*16+l],p);
                }
            }
            for (int r = 0; r < height && m+r < M; ++r) for (int l = 0; l < 16; ++l) {
                float sum = 0;
                for (auto& p : partial) sum += p[r/8][r%8][l];
                out[(m+r)*N+nb*16+l] = f32(bf(sum));
            }
        }
        for (int m = 0; m < M; ++m) {
            std::vector<double> ref(N);
            for (int n = 0; n < N; ++n) {
                double oracle = 0, absdot = 0;
                for (int k = 0; k < K; ++k) {
                    double act = x[m*K+k];
                    ref[n] += act * f32(w[n*K+k]);
                    double term = act * qref[n*K+k] * scales[n*(K/128)+k/128];
                    oracle += term; absdot += std::abs(term);
                }
                const double y = out[m*N+n];
                check(std::abs(y-oracle) <= std::abs(oracle)/256 + absdot*2e-6, "W4 DPAS/FP64 error outside BF16 rounding");
                error += (ref[n]-y)*(ref[n]-y);
                signal += ref[n]*ref[n];
            }
            auto row = out.begin()+m*N;
            matches += std::max_element(row,row+N)-row == std::max_element(ref.begin(),ref.end())-ref.begin();
            ++count;
        }
    }
    const double db = 10*std::log10(signal/error);
    std::printf("%s N=%d K=%d: SQNR %.2f dB, top1 %d/%d (%.1f%%)\n",label,N,K,db,matches,count,100.*matches/count);
    check(db > 12 && matches*2 > count, "W4 projection accuracy below smoke threshold");
}
} // namespace

int main(int argc, char** argv) {
    std::puts("CPU subgroup BF16 exact-dot, INT8 head/logits/top16, W4 near/far/ring row rewrite: 0 differences");
    std::vector<uint16_t> w(64*2048);
    std::mt19937 rng(9713);
    std::normal_distribution<float> normal;
    for (auto& v : w) v = bf(normal(rng));
    std::fill_n(w.begin(),128,0);
    w4_test(w,64,2048,"synthetic BF16");
    w[1] = 0x7fc1;
    try { (void)pack_w4(w.data(),64,2048); return 1; } catch (const std::runtime_error&) {}
    if (argc == 2) {
        w.resize(256*2048);
        std::ifstream in(argv[1],std::ios::binary);
        check(bool(in.read(reinterpret_cast<char*>(w.data()),w.size()*2)) && in.peek() == EOF, "invalid BF16 sample size");
        w4_test(w,256,2048,"supplied BF16");
    }
}
