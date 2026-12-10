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

void exact_bf16() {
    // Dyadic operands: exact sums in FP32, independent of DPAS rounding order.
    const int K = 1024;
    for (int M : {1,7,8}) {
        auto a = [&](int r, int k) { return r < M ? ((r*13+k*11)%23-11)*0.125f : 0.f; };
        auto b = [](int n, int k) { return ((n*31+k*17)%29-14)*0.25f; };
        Tile<float> partial[8]{};
        for (int sg = 0; sg < 8; ++sg)
            for (int k = sg*32; k < K; k += 256)
                for (int p : {k,k+16})
                    dpas<16>(partial[sg], [&](int r,int i){return a(r,p+i);}, [&](int l,int i){return b(l,p+i);});
        for (int r = 0; r < M; ++r) for (int l = 0; l < 16; ++l) {
            float sum = 0, ref = 0;
            for (auto& tile : partial) sum += tile[r][l];
            for (int k = 0; k < K; ++k) ref += a(r,k)*b(l,k);
            check(sum == ref, "BF16 XMX tile differs");
        }
    }
}

using Candidate = std::pair<float,int>;
bool better(Candidate a, Candidate b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
}
using List = std::array<Candidate,16>;
List xor_stage(List v, int d, int size) {
    List next;
    for (int i = 0; i < 16; ++i) {
        bool want_best = ((i & d) == 0) != ((i & size) != 0);
        next[i] = want_best == better(v[i^d],v[i]) ? v[i^d] : v[i];
    }
    return next;
}

void exact_i8_head() {
    const int V = 267, K = 128, M = 7; // padded 16-channel block and partial final WG
    auto a = [](int r, int k) { return (r*3+k*13)%249-124; };
    auto w = [](int n, int k) { return (n*19+k*7)%251-125; };
    std::vector<uint32_t> vnni(((V+15)/16)*16*K/4);
    for (int n = 0; n < V; ++n) for (int k = 0; k < K; ++k)
        vnni[(n/16*K/4+k/4)*16+n%16] |= uint32_t(uint8_t(w(n,k))) << (8*(k%4));
    for (int m = 0; m < M; ++m) {
        std::vector<Candidate> ref, lists;
        for (int chunk = 0; chunk < (V+127)/128; ++chunk) {
            List best; best.fill({-INFINITY,INT32_MAX});
            for (int sg = 0; sg < 8; ++sg) {
                int nb = chunk*8+sg;
                Tile<int> acc{};
                if (nb*16 < V) for (int k = 0; k < K; k += 32) {
                    dpas<32>(acc, [&](int r,int i){ return r < M ? a(r,k+i) : 0; }, [&](int l,int i){
                        uint32_t u = vnni[nb*K*4 + (k/32)*128 + (i/4)*16 + l];
                        return int(int8_t(u >> ((i%4)*8)));
                    });
                }
                List block;
                for (int l = 0; l < 16; ++l) {
                    int n = nb*16+l;
                    float lg = -INFINITY;
                    if (n < V) {
                        int dot = 0;
                        for (int k = 0; k < K; ++k) dot += a(m,k)*w(n,k);
                        check(acc[m][l] == dot, "INT8 VNNI dot differs");
                        // Include an all-tie row and exact inter-chunk ties.
                        float scale = m && n%5 ? 0.013f : 0.f;
                        lg = float(acc[m][l])*0.75f*scale;
                        ref.emplace_back(float(dot)*0.75f*scale,n);
                    }
                    block[l] = {lg,n};
                }
                for (int sz = 2; sz <= 16; sz *= 2)
                    for (int d = sz/2; d; d /= 2) block = xor_stage(block,d,sz);
                for (int l = 0; l < 16; ++l)
                    if (better(block[15-l],best[l])) best[l] = block[15-l];
                for (int d : {8,4,2,1}) best = xor_stage(best,d,0);
            }
            lists.insert(lists.end(),best.begin(),best.end());
        }
        std::sort(ref.begin(),ref.end(),better);
        std::sort(lists.begin(),lists.end(),better);
        check(std::equal(ref.begin(),ref.begin()+16,lists.begin()), "fused top16 value/id differs");
    }
}

void head_w4_rows() {
    // The far shard has local row indices starting at zero. Rewrite a slot
    // twice across the split, with sentinel rows in the same destination tile.
    const int H = 256, split = 32, slots = 48;
    std::vector<uint32_t> src[2], dst(slots*H/8,0x88888888u);
    std::vector<float> scales(slots*H/128,-1);
    for (auto& s : src) s.resize(split*H/4);
    auto source = [](int id,int k){return k < 128 && id%3 == 0 ? 0 : (id*19+k*13)%255-127;};
    for (int id = 0; id < 2*split; ++id) for (int k = 0; k < H; ++k) {
        const int row = id%split;
        src[id/split][(row/16*H/4+k/4)*16+row%16] |= uint32_t(uint8_t(source(id,k))) << (8*(k%4));
    }
    std::vector<int> map(slots,-1);
    for (auto [slot,id] : {std::pair{17,61}, {0,6}, {33,41}, {17,12}}) {
        map[slot] = id;
        for (int g = 0; g < H/128; ++g) {
            int vals[16][8], peak = 0;
            for (int l = 0; l < 16; ++l) for (int j = 0; j < 8; ++j) {
                int row = id%split, p = row/16*H*4+(g*32+2*l)*16+row%16;
                vals[l][j] = int8_t(src[id/split][p+(j/4)*16] >> ((j%4)*8));
                peak = std::max(peak,std::abs(vals[l][j]));
            }
            int group = (slot/16)*(H/128)+g;
            for (int l = 0; l < 16; ++l) {
                uint32_t word = 0;
                for (int j = 0; j < 8; ++j) {
                    int v = vals[l][j], mag = peak ? (14*std::abs(v)+peak)/(2*peak) : 0;
                    word |= (uint32_t(v < 0 ? -mag : mag)&15) << (4*j);
                }
                dst[group*256+l*16+slot%16] = word;
            }
            scales[group*16+slot%16] = (peak/7.f)*0.125f;
        }
        for (int s = 0; s < slots; ++s) for (int g = 0; g < H/128; ++g) {
            int peak = 0;
            if (map[s] >= 0) for (int j = 0; j < 128; ++j)
                peak = std::max(peak,std::abs(source(map[s],g*128+j)));
            int group = s/16*(H/128)+g;
            check(scales[group*16+s%16] == (map[s] >= 0 ? float(peak*0.125/7) : -1.f), "head W4 group scale");
            for (int j = 0; j < 128; ++j) {
                int expected = map[s] < 0 ? -8 : peak ? int(std::round(7.*source(map[s],g*128+j)/peak)) : 0;
                int q = (dst[group*256+(j/8)*16+s%16] >> ((j%8)*4)) & 15;
                check((q < 8 ? q : q-16) == expected, "head row gather or nibble mismatch");
            }
        }
    }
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
    exact_bf16();
    exact_i8_head();
    head_w4_rows();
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
