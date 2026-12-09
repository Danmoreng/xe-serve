// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdint>

// Input and output are USM allocations owned by the caller's in-order torch stream.
extern "C" int group_search(void *stream, const float *w, const float *d,
                            float *err, uint8_t *u, int rows, int k, int ratios, int bits) {
    try {
        auto &q = *static_cast<sycl::queue*>(stream);
        const int ng = k / 16, lo = -(1 << (bits-1)), hi = -lo-1;
        size_t count = size_t(rows) * ratios * k;
        q.parallel_for(sycl::nd_range<1>(count, 128), [=](sycl::nd_item<1> it)
                       [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            auto idx = it.get_global_linear_id();
            int p = idx % k, rr = idx / k;
            float x = w[(rr / ratios) * k + p];
            float dr = d[rr], best = 1.e30f;
            int iu = 0;
            #pragma unroll
            for (int s = 1; s <= 16; ++s) {
                float step = dr * float(s);
                float iq = sycl::clamp(sycl::rint(x / step), float(lo), float(hi));
                float delta = x - iq * step;
                float e = sycl::reduce_over_group(sg, delta * delta, sycl::plus<float>());
                if (e < best) { best = e; iu = s-1; }
            }
            if ((p & 15) == 0) {
                err[rr * ng + p/16] = best;
                u[rr * ng + p/16] = uint8_t(iu);
            }
        });
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "group_search: %s\n", e.what());
        return 1;
    }
}
