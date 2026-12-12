// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Checkpoint-free differential checks for the image-only packed layout.
#include "imagegen/device.hpp"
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
}
}

int main(int argc, char** argv) try {
    require(argc == 2, "usage: test_imagegen_layout_gpu KERNEL_DIR");
    Device gpu(5400,argv[1]);
    for (unsigned seed : {481u,1349u}) {
        std::mt19937 rng(seed);
        for (int m : {1,63,64,127,128,129,2077})
            projection(gpu,512,12288,m,rng);
        projection(gpu,4608,4608,4125,rng);
        projection(gpu,12288,256,129,rng);
        for (int m : {1,17,127,128,129,598,4095,4096,4125,5149})
            attention(gpu,m,rng);
    }
    std::cout << "PASS 18 H256 imports and projections, 20 attention shapes, exact BF16\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
