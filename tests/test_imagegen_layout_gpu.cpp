// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Checkpoint-free differential checks for the image engine's Xe2 kernels.
#include "imagegen/device.hpp"
#include "host_util.hpp"
#include <algorithm>
#include <bit>
#include <iostream>
#include <random>

namespace {
using namespace xe2;
using namespace xe2::imagegen;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Rows in the two layouts contain identical BF16 values. Test the actual
// importer followed by both GEMMs, so independent layout bugs cannot cancel.
void projection(Device& gpu, int n, int k, int rows, std::mt19937& rng) {
    auto& l0_ = gpu.l0_;
    const auto convert = l0_.get_kernel(gpu.image, "id46_convrot");
    const auto project = l0_.get_kernel(gpu.image, "id46_packed_gemm");
    const size_t count = size_t(n)*k, outputs = size_t(rows)*n;
    constexpr size_t arena = size_t(5400)*hidden;
    require(n%512 == 0 && k%256 == 0 && count <= arena &&
            size_t(rows)*k + 2*outputs <= 3*arena && count+n*sizeof(float) <= 6*arena,
            "projection fixture exceeds device arena");
    std::vector<int8_t> codes(count);
    std::vector<float> factors(n);
    std::vector<uint16_t> input(rows*k), ref(count), packed(count);
    for (auto& v : codes) v = int(rng()%256)-128;
    for (auto& v : factors) v = 1e-4f + float(rng()%10000)/3000000;
    for (auto& v : input) v = (rng() & 0x807fu) | ((rng()%16 + 114)<<7);
    input[0] = 0;
    input[1] = 0x8000;
    input[2] = 1;
    auto* scales = gpu.qkv + count/2;
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(gpu.qkv, codes.data(), count);
    l0_.h2d(scales, factors.data(), n*sizeof(float));
    l0_.launch(convert, k/256,n,1,16,1,1,gpu.qkv,scales,gpu.a,k);
    l0_.launch(convert, k/256,n/16,1,256,1,1,gpu.qkv,scales,gpu.h,k);
    l0_.d2h(ref.data(), gpu.a, count*2);
    l0_.d2h(packed.data(), gpu.h, count*2);
    l0_.sync();
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < k; ++c)
            require(packed[packed_offset(r,c,k)] == ref[r*k+c], "ConvRot layout mismatch");

    ref.resize(outputs);
    packed.resize(outputs);
    auto* y = gpu.qkv + input.size();
    auto* z = y + outputs;
    l0_.h2d(gpu.qkv, input.data(), input.size()*2);
    if (rows < 128)
        l0_.launch(gpu.mm,n/64,(rows+63)/64,1,128,1,1,gpu.qkv,gpu.a,y,rows,n,k);
    else
        l0_.launch(gpu.wide,n/512,(rows+127)/128,1,512,1,1,gpu.qkv,gpu.a,y,rows,n,k,16);
    l0_.launch(project,n/512,(rows+127)/128,1,512,1,1,gpu.qkv,gpu.h,z,rows,n,k);
    l0_.d2h(ref.data(), y, outputs*2);
    l0_.d2h(packed.data(), z, outputs*2);
    l0_.sync();
    require(packed == ref, "packed GEMM mismatch");
    const auto tall = l0_.get_kernel(gpu.image, "id46_packed_tall");
    for (auto& v : packed) v = ~v;
    l0_.h2d(z, packed.data(), outputs*2);
    l0_.launch(tall,n/256,(rows+255)/256,1,512,1,1,gpu.qkv,gpu.h,z,rows,n,k);
    l0_.d2h(packed.data(), z, outputs*2);
    l0_.sync();
    require(packed == ref, "tall packed GEMM mismatch");
}

void rotation(Device& gpu, std::mt19937& rng) {
    auto& l0_ = gpu.l0_;
    const auto original = l0_.get_kernel(gpu.image, "id46_qk_rope");
    const auto blocked = l0_.get_kernel(gpu.image, "id46_qk_rope_block");
    constexpr int rows = 131, n = rows*3*hidden;
    static_assert(n <= 5400*hidden && n+512+rows*512 <= 3*5400*hidden);
    std::vector<uint16_t> input(n + 512), ref(n), output(n);
    std::vector<float> rope(rows*256);
    for (auto& v : input) v = (rng() & 0x807fu) | ((rng()%16 + 114)<<7);
    for (float& v : rope) v = (int(rng()%20001)-10000)/10000.f;
    auto* q = gpu.qkv + n;
    auto* k = q + 256;
    auto* cs = k + 256;
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(gpu.qkv, input.data(), input.size()*2);
    l0_.h2d(cs, rope.data(), rope.size()*4);
    l0_.d2d(gpu.a, gpu.qkv, n*2);
    l0_.launch(original,rows,18,2,16,1,1,gpu.qkv,q,k,cs);
    l0_.launch(blocked,rows*36,1,1,16,1,1,gpu.a,q,k,cs);
    l0_.d2h(ref.data(), gpu.qkv, n*2);
    l0_.d2h(output.data(), gpu.a, n*2);
    l0_.sync();
    require(output == ref, "Q/K rotation or untouched V mismatch");
}

void attention(Device& gpu, int rows, std::mt19937& rng) {
    auto& l0_ = gpu.l0_;
    const auto shared = l0_.get_kernel(gpu.image, "id46_attention_slm");
    require(rows > 0 && rows <= 5400, "attention fixture exceeds device arena");
    const size_t count = size_t(rows)*hidden;
    std::vector<uint16_t> input(3*count), ref(count), output(count);
    for (auto& v : input) v = (rng() & 0x807fu) | ((rng()%10 + 119)<<7);
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(gpu.qkv, input.data(), input.size()*2);
    l0_.launch(gpu.attention,(rows+127)/128,18,1,256,1,1,gpu.qkv,gpu.a,rows);
    l0_.launch(shared,(rows+127)/128,18,1,256,1,1,gpu.qkv,gpu.h,rows);
    l0_.d2h(ref.data(), gpu.a, count*2);
    l0_.d2h(output.data(), gpu.h, count*2);
    l0_.sync();
    require(output == ref, "shared attention mismatch");
    const auto fast = l0_.get_kernel(gpu.image, "id46_attention_speed");
    l0_.launch(fast,(rows+127)/128,18,1,256,1,1,gpu.qkv,gpu.h,rows);
    l0_.d2h(output.data(), gpu.h, count*2);
    l0_.sync();
    require(compare(output,ref).relative_l2 < 0.001, "speed attention drift");
}

// All 65,280 finite BF16 encodings, including subnormals and both zeros.
// A unit up projection isolates SiLU in the original SwiGLU kernel.
void silu_values(Device& gpu) {
    auto& l0_ = gpu.l0_;
    constexpr int entries = 1 << 16;
    std::vector<uint16_t> gate(entries), one(entries,0x3f80), table(entries);
    for (int i = 0; i < entries; ++i) gate[i] = uint16_t(i);
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(gpu.a,gate.data(),entries*2);
    l0_.h2d(gpu.h,one.data(),entries*2);
    l0_.launch(gpu.swiglu,entries/256,1,1,256,1,1,gpu.a,gpu.h);
    l0_.d2h(gate.data(),gpu.a,entries*2);
    l0_.d2h(table.data(),gpu.silu_table(),entries*2);
    l0_.sync();
    for (int i = 0; i < entries; ++i)
        if ((i & 0x7f80) != 0x7f80)
            require(table[i] == gate[i], "SiLU table mismatch");
}

// Ten 256-channel groups exercise a partial final panel. The reference uses
// row-major Qwen GEMMs so a flaw in the shared packed helper cannot cancel.
void packed_swiglu(Device& gpu, std::mt19937& rng) {
    auto& l0_ = gpu.l0_;
    const auto fused = l0_.get_kernel(gpu.image, "id46_packed_swiglu");
    constexpr int n = 2560, k = hidden, max_rows = 129;
    static_assert(2*n*k <= 5400*hidden && max_rows*(k+3*n) <= 3*5400*hidden);
    std::vector<uint16_t> input(max_rows*k), gate(n*k), up(n*k), ref(max_rows*n), output(max_rows*n);
    std::vector<uint16_t> packed(2*n*k);
    for (auto* values : {&input,&gate,&up})
        for (auto& v : *values) v = (rng() & 0x807fu) | ((rng()%12 + 114)<<7);
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < k; ++c) {
            packed[packed_offset(r,c,k)] = gate[r*k+c];
            packed[n*k+packed_offset(r,c,k)] = up[r*k+c];
        }
    auto* g = gpu.qkv + input.size();
    auto* u = g + ref.size();
    auto* y = u + ref.size();
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(gpu.qkv, input.data(), input.size()*2);
    l0_.h2d(gpu.a, gate.data(), gate.size()*2);
    l0_.h2d(gpu.a+n*k, up.data(), up.size()*2);
    l0_.h2d(gpu.h, packed.data(), packed.size()*2);
    for (int rows : {1,64,127,128,max_rows}) {
        const int tiles = (rows+127)/128, count = rows*n;
        l0_.launch(gpu.wide,n/512,tiles,1,512,1,1,gpu.qkv,gpu.a,g,rows,n,k,16);
        l0_.launch(gpu.wide,n/512,tiles,1,512,1,1,gpu.qkv,gpu.a+n*k,u,rows,n,k,16);
        l0_.launch(gpu.swiglu,count/256,1,1,256,1,1,g,u);
        l0_.d2d(y,u,count*2);
        l0_.launch(fused,n/256,tiles,1,512,1,1,gpu.qkv,gpu.h,gpu.h+n*k,y,rows,n,k,gpu.silu_table());
        l0_.d2h(ref.data(), g, count*2);
        l0_.d2h(output.data(), y, count*2);
        l0_.sync();
        require(std::equal(ref.begin(),ref.begin()+count,output.begin()), "packed SwiGLU mismatch");
    }
}

void norm_bridge(Device& gpu, std::mt19937& rng) {
    auto& l0_ = gpu.l0_;
    const auto bridge = l0_.get_kernel(gpu.image, "id46_norm_bridge");
    const auto joined = l0_.get_kernel(gpu.image, "id46_norm_quant");
    const auto quant = l0_.get_kernel(gpu.image, "id46_qkv_quant");
    constexpr int rows = 131, count = rows*hidden;
    static_assert(4*count + 7*hidden <= 3*5400*hidden);
    std::vector<uint16_t> input(2*count+7*hidden), ref(2*count), output(2*count);
    for (auto& v : input) v = (rng() & 0x807fu) | ((rng()%12 + 117)<<7);
    std::fill_n(input.begin(), hidden, 0); // exercise the RMS epsilon
    auto* src = gpu.qkv;
    auto* residual = src + count;
    auto* mod = residual + count;
    auto* post = mod + 5*hidden;
    auto* pre = post + hidden;
    L0Runtime::DmaUnwindGuard guard(l0_);
    for (int gate : {1,3}) for (int prepared : {0,1}) {
        // The last gate of a block is followed by the next block's first scale.
        l0_.h2d(src, input.data(), input.size()*2);
        l0_.launch(gpu.norm,rows,1,1,256,1,1,src,post,mod,residual,gpu.h,gate+4*prepared);
        l0_.launch(gpu.norm,rows,1,1,256,1,1,gpu.h,pre,mod+(gate==3 ? 4*hidden : 0),
                   gpu.h,gpu.a,(gate==3 ? 0 : 2)+4*prepared);
        l0_.d2h(ref.data(), gpu.h, count*2);
        l0_.d2h(ref.data()+count, gpu.a, count*2);
        // Separate outputs, in-place residual, then both inputs overwritten.
        for (int alias : {0,1,2}) {
            auto* h = alias ? residual : pre + hidden;
            auto* a = alias==2 ? src : pre + hidden + count;
            l0_.h2d(src, input.data(), 2*count*2);
            if (h != residual) l0_.d2d(h,residual,count*2);
            if (a != src) l0_.d2d(a,src,count*2);
            l0_.launch(bridge,rows,1,1,256,1,1,src,post,mod+gate*hidden,residual,h,pre,a,prepared);
            l0_.d2h(output.data(), h, count*2);
            l0_.d2h(output.data()+count, a, count*2);
            l0_.sync();
            require(output == ref, "fused residual or pre-norm mismatch");
            if (prepared && alias < 2) {
                // Reference and joined outputs both include row scales.
                std::vector<uint8_t> expected(count+rows*4), actual(count+rows*4);
                L0Runtime::DmaUnwindGuard quant_guard(l0_);
                auto* scales = gpu.h + count/2;
                l0_.launch(quant,rows,1,1,288,1,1,a,gpu.h,scales);
                l0_.d2h(expected.data(),gpu.h,expected.size());
                l0_.h2d(src,input.data(),2*count*2);
                l0_.launch(joined,rows,1,1,288,1,1,src,post,mod+gate*hidden,residual,h,pre,gpu.h,scales);
                l0_.d2h(actual.data(),gpu.h,actual.size());
                l0_.d2h(output.data(),h,count*2);
                l0_.sync();
                require(output == ref && actual == expected, "fused norm or INT8 scale mismatch");
            }
        }
    }
}

void encoder_panel(Device& gpu, int k, std::mt19937& rng) {
    auto& l0_ = gpu.l0_;
    const auto tiled = l0_.get_kernel(gpu.image, "id46_enc_linear_tiled");
    const auto panel = l0_.get_kernel(gpu.image, "id46_enc_linear_panel");
    constexpr int n = 768, max_rows = 386;
    require((k == 4096 || k == 12288) && max_rows*k*2 <= 5400*hidden &&
            n*k+n*4 <= 6*5400*hidden && 4*(max_rows+3)*n <= 5400*hidden,
            "encoder fixture exceeds device arena");
    std::vector<int8_t> codes(n*k);
    std::vector<float> x(max_rows*k), scales(n), residual((max_rows+3)*n);
    for (auto& v : codes) v = int(rng()%256)-128;
    for (auto& v : scales) v = 1e-4f + float(rng()%10000)/3000000;
    for (auto* values : {&x,&residual})
        for (auto& v : *values) v = (int(rng()%20000)-10000)/3711.f;
    auto* scale = gpu.qkv + codes.size()/2;
    auto* out = gpu.h + residual.size()*2;
    std::vector<uint32_t> ref(residual.size()), output(residual.size());
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(gpu.a, x.data(), x.size()*4);
    l0_.h2d(gpu.qkv, codes.data(), codes.size());
    l0_.h2d(scale, scales.data(), scales.size()*4);
    for (int rows : {1,4,15,max_rows}) for (int add : {0,1}) {
        const int tiles = (rows+3)/4, count = (rows+3)*n; // include three untouched guard rows
        l0_.h2d(gpu.h, residual.data(), count*4);
        l0_.d2d(out,gpu.h,count*4);
        l0_.launch(tiled,n/32,tiles,1,64,1,1,gpu.a,gpu.qkv,scale,gpu.h,k,add,rows);
        l0_.launch(panel,8*tiles,n/256,1,64,1,1,gpu.a,gpu.qkv,scale,out,k,add,rows);
        l0_.d2h(ref.data(), gpu.h, count*4);
        l0_.d2h(output.data(), out, count*4);
        l0_.sync();
        require(std::equal(ref.begin(),ref.begin()+count,output.begin()), "encoder panel mismatch");
    }
}

// Verify the quantized computation against integer arithmetic, independently
// of the BF16 path. Row zero is silent. Each other row stresses a different
// H256 group, including the two maxima beyond the first subgroup's 16 lanes.
template<int k>
void check_w8a8(Device& gpu, const char* dir, std::mt19937& rng) {
    auto& l0_ = gpu.l0_;
    const auto quant = k == hidden ? l0_.get_kernel(gpu.image, "id46_qkv_quant")
                                   : l0_.get_kernel(gpu.image, "id46_down_quant");
    const auto pack = l0_.get_kernel(gpu.image, "id46_qkv_pack");
    const auto tiers = l0_.load_module(dir, "qwen4_i8_tiers");
    const auto prefill = l0_.get_kernel(tiers, "qwen4_i8_row_w8a8_prefill");
    constexpr int samples = 1+k/256, n = 512;
    // Cover every 64-row slice of the 512-thread down tile and a second
    // workgroup with a single valid row. Reuse the CPU H256 samples.
    constexpr int rows = k == ffn ? 257 : samples;
    std::vector<uint16_t> input(rows*k), output(rows*n);
    std::vector<int8_t> weights(n*k), vnni(n*k), ref(rows*k), codes(rows*k);
    std::vector<float> scales(n), expected(rows), actual(rows);
    for (auto& v : weights) v = int(rng()%256)-128;
    for (auto& v : scales) v = 1e-4f + float(rng()%10000)/3000000;
    for (int r = 1; r < samples; ++r) {
        int rotated[k] = {}, peak = 0;
        for (int base = 0; base < k; base += 256) {
            const int range = base/256 == r-1 ? 48 : 6;
            for (int i = 0; i < 256; ++i) {
                // Exact BF16 multiples of 1/64. One odd numerator per group
                // gives an odd peak, excluding halfway cases in INT8 rounding.
                const int v = 2*(int(rng()%(2*range+1))-range) + (i == 0);
                input[r*k+base+i] = f32_to_bf16_rn(v/64.f);
                for (int j = 0; j < 256; ++j) {
                    const unsigned x = i ^ j;
                    rotated[base+j] += std::popcount(x & (x>>1) & 0x55u)%2 ? -v : v;
                }
            }
        }
        for (int v : rotated) peak = std::max(peak,std::abs(v));
        expected[r] = peak/(64.f*16*127);
        for (int j = 0; j < k; ++j) {
            const int q = (127*std::abs(rotated[j])+peak/2)/peak;
            ref[r*k+j] = rotated[j] < 0 ? -q : q;
        }
    }
    for (int r = samples; r < rows; ++r) {
        const int from = r % samples;
        std::copy_n(input.data()+from*k,k,input.data()+r*k);
        std::copy_n(ref.data()+from*k,k,ref.data()+r*k);
        expected[r] = expected[from];
    }
    static_assert(n*k+2*n <= 5400*hidden && rows*(k+k/2+2) <= 5400*hidden);
    auto* a8 = gpu.a + rows*k;
    auto* sx = a8 + rows*k/2;
    auto* packed = gpu.h + n*k/2;
    auto* sw = packed + n*k/2;
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(gpu.a, input.data(), input.size()*2);
    l0_.h2d(gpu.h, weights.data(), weights.size());
    l0_.h2d(sw, scales.data(), n*4);
    l0_.launch(quant,rows,1,1,k == hidden ? 288 : 384,1,1,gpu.a,a8,sx);
    l0_.launch(pack,k/256,n,1,64,1,1,gpu.h,packed,k);
    l0_.launch(prefill,n/256,(rows+127)/128,1,256,1,1,a8,sx,packed,sw,gpu.qkv,rows,n,k);
    if constexpr (k == ffn) {
        std::vector<uint16_t> both(rows*n*2);
        L0Runtime::DmaUnwindGuard wide_guard(l0_);
        l0_.launch(prefill,n/256,(rows+255)/256,1,512,1,1,a8,sx,packed,sw,gpu.qkv+rows*n,rows,n,k);
        l0_.d2h(both.data(),gpu.qkv,both.size()*2);
        l0_.sync();
        require(std::equal(both.begin(),both.begin()+rows*n,both.begin()+rows*n), "INT8 down tile mismatch");
    }
    if constexpr (k == hidden) {
        // Compare both 128-column halves of the combined projection to
        // standalone gate, up and SiLU. Include zero input and a row tail.
        const auto gu = l0_.get_kernel(gpu.image, "id46_gu_w8");
        auto* combined = gpu.qkv + rows*n;
        l0_.launch(gu,n/2/128,(rows+127)/128,1,256,1,1,a8,sx,packed,sw,packed+n*k/4,sw+n,combined,rows,n/2,k,gpu.silu_table());
        auto* single = combined + rows*n/2;
        for (int i = 0; i < 2; ++i)
            l0_.launch(prefill,1,(rows+127)/128,1,256,1,1,a8,sx,packed+i*n*k/4,sw+i*n,
                       single+i*rows*n/2,rows,n/2,k);
        l0_.launch(gpu.swiglu,rows*n/2/256,1,1,256,1,1,single,single+rows*n/2);
        std::vector<uint16_t> both(rows*n);
        L0Runtime::DmaUnwindGuard read_guard(l0_);
        l0_.d2h(both.data(),combined,both.size()*2);
        l0_.sync();
        require(std::equal(both.begin(),both.begin()+rows*n/2,both.begin()+rows*n/2), "INT8 gate/up fusion mismatch");
    }
    l0_.d2h(codes.data(), a8, codes.size());
    l0_.d2h(actual.data(), sx, rows*4);
    l0_.d2h(vnni.data(), packed, vnni.size());
    l0_.d2h(output.data(), gpu.qkv, output.size()*2);
    l0_.sync();
    require(codes == ref && actual == expected, "W8A8 H256 activation or scale mismatch");
    for (int c = 0; c < n; ++c) {
        for (int j = 0; j < k; ++j)
            require(vnni[(c/16)*16*k+(j/4)*64+(c%16)*4+j%4] == weights[c*k+j], "W8A8 VNNI mismatch");
        for (int r = 0; r < rows; ++r) {
            int dot = 0;
            for (int j = 0; j < k; ++j) dot += int(ref[r*k+j])*weights[c*k+j];
            require(output[r*n+c] == f32_to_bf16_rn(dot*expected[r]*scales[c]), "W8A8 dot mismatch");
        }
    }
}
}

int main(int argc, char** argv) try {
    const bool q8 = argc == 3 && std::string(argv[2]) == "--qkv-w8a8";
    require(argc == 2 || q8, "usage: test_imagegen_layout_gpu KERNEL_DIR [--qkv-w8a8]");
    Device gpu(5400,argv[1]);
    silu_values(gpu);
    for (unsigned seed : {481u,1349u}) {
        std::mt19937 rng(seed);
        for (int m : {1,63,64,127,128,129,2077})
            projection(gpu,512,12288,m,rng);
        projection(gpu,4608,4608,4125,rng);
        projection(gpu,12288,256,129,rng);
        for (int m : {1,17,127,128,129,597,598,767,768,769,800,4095,4096,4125,5149})
            attention(gpu,m,rng);
        rotation(gpu,rng);
        packed_swiglu(gpu,rng);
        norm_bridge(gpu,rng);
        for (int k : {4096,12288}) encoder_panel(gpu,k,rng);
        if (q8) {
            check_w8a8<hidden>(gpu,argv[1],rng);
            check_w8a8<ffn>(gpu,argv[1],rng);
        }
    }
    if (q8) std::cout << "PASS 4 QKV and FFN W8A8 checks (H256, VNNI and scaled integer products)\n";
    std::cout << "PASS 65280 SiLU table values, 18 H256 imports with both projection tiles, 30 attention comparisons (Quality exact, Speed L2 < 0.001), 2 Q/K rotations, 10 SwiGLU, "
                 "24 residual, 8 fused INT8 norm and pre-norm checks (exact BF16), 32 encoder checks (exact FP32)\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
