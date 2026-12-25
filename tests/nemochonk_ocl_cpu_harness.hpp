// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Minimal OpenCL host harness for running kernels/nemochonk_ops.cl on the Intel OpenCL *CPU* runtime in tests.
// restrict_to_cpu_icd() makes the ICD loader see only the CPU runtime, so no GPU driver is initialised.
// XE_OCL_TEST_DEVICE=gpu runs the same checks on the first OpenCL GPU device instead (a GPU window only):
// the device compiler can build the multi-slot copies differently from the originals, which the CPU run cannot see.

#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nc_ocl {


#define CL_OK(expr)                                                                                     \
    do {                                                                                                \
        const cl_int _e = (expr);                                                                       \
        if (_e != CL_SUCCESS) throw std::runtime_error(std::string(#expr) + " -> " + std::to_string(_e)); \
    } while (0)

inline uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
inline float bf2f(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline bool ocl_test_on_gpu() {
    const char* d = std::getenv("XE_OCL_TEST_DEVICE");
    return d != nullptr && std::string(d) == "gpu";
}

// Load only the Intel CPU ICD so that the GPU driver is never initialised by this test.
// Always overrides OCL_ICD_VENDORS: a caller value could name a directory that also holds the GPU ICD.
inline bool restrict_to_cpu_icd() {
    if (ocl_test_on_gpu()) return true;  // explicit GPU run: keep every ICD
    const std::filesystem::path dir("/etc/OpenCL/vendors");
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) return false;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        std::ifstream f(e.path());
        std::string line;
        std::getline(f, line);
        if (line.find("libintelocl") != std::string::npos) {
            setenv("OCL_ICD_VENDORS", e.path().c_str(), 1);
            return true;
        }
    }
    return false;
}

// No runtime: SKIP (exit 0) unless XE_OCL_TEST_REQUIRE=1, which turns a silent skip into a failure.
inline int skip_or_fail(const char* why) {
    const char* req = std::getenv("XE_OCL_TEST_REQUIRE");
    if (req != nullptr && std::string(req) == "1") {
        std::printf("[FAIL] %s (XE_OCL_TEST_REQUIRE=1)\n", why);
        return 1;
    }
    std::printf("SKIP: %s\n", why);
    return 0;
}

// Replace `old_text` inside kernel `kernel` (first occurrence after its signature) with `new_text`, for in-test
// negative controls: a deliberately perturbed kernel must make the parity checks fail.
inline std::string mutate_kernel(const std::string& src, const std::string& kernel, const std::string& old_text,
                                 const std::string& new_text) {
    const size_t k = src.find("kernel void " + kernel + "(");
    if (k == std::string::npos) throw std::runtime_error("mutate_kernel: no kernel " + kernel);
    const size_t end = src.find("\n}\n", k);
    const size_t i = src.find(old_text, k);
    if (i == std::string::npos || i > end) throw std::runtime_error("mutate_kernel: text not found in " + kernel);
    return src.substr(0, i) + new_text + src.substr(i + old_text.size());
}

inline std::string kernels_include_dir() {
    return (std::filesystem::path(__FILE__).parent_path().parent_path() / "kernels").string();
}

// xe2_common.h defines a helper on the INT4 DPAS builtin, which the CPU runtime does not declare. No kernel under test
// calls it, so on the CPU a stub lets the header compile; a source that does call the helper is refused.
inline std::string with_common_header_stub(const std::string& src) {
    if (ocl_test_on_gpu() || src.find("#include \"xe2_common.h\"") == std::string::npos) return src;
    if (src.find("xe2_dpas_s4_s4_8x8_k64(") != std::string::npos) {
        throw std::runtime_error("the CPU harness does not emulate the INT4 DPAS of xe2_common.h");
    }
    return "inline int8 intel_sub_group_i4_i4_matrix_mad_k64(short8 a, int8 b, int8 acc) { return acc; }\n" + src;
}

struct Cl {
    cl_device_id dev = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue q = nullptr;
    cl_program prog = nullptr;
    // Same options as the nemochonk_ops_decode128 module in kernels/build_all.sh; other programs set their own.
    std::string opts = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DNC_DECODE128_ONLY -I " + kernels_include_dir();

    ~Cl() {
        if (prog) clReleaseProgram(prog);
        if (q) clReleaseCommandQueue(q);
        if (ctx) clReleaseContext(ctx);
    }

    bool init(const std::string& src) {
        cl_uint np = 0;
        if (clGetPlatformIDs(0, nullptr, &np) != CL_SUCCESS || np == 0) return false;
        std::vector<cl_platform_id> ps(np);
        CL_OK(clGetPlatformIDs(np, ps.data(), nullptr));
        for (auto p : ps) {
            cl_uint nd = 0;
            const cl_device_type type = ocl_test_on_gpu() ? CL_DEVICE_TYPE_GPU : CL_DEVICE_TYPE_CPU;
            if (clGetDeviceIDs(p, type, 1, &dev, &nd) == CL_SUCCESS && nd > 0) break;
            dev = nullptr;
        }
        if (!dev) return false;
        cl_int e = CL_SUCCESS;
        ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &e);
        CL_OK(e);
        q = clCreateCommandQueueWithProperties(ctx, dev, nullptr, &e);
        CL_OK(e);
        build(src);
        return true;
    }

    // (Re)build the program from source; kernels created afterwards come from the new program.
    void build(const std::string& src) {
        cl_int e = CL_SUCCESS;
        if (prog) {
            clReleaseProgram(prog);
            prog = nullptr;
        }
        const std::string full = with_common_header_stub(src);
        const char* s = full.c_str();
        const size_t len = full.size();
        prog = clCreateProgramWithSource(ctx, 1, &s, &len, &e);
        CL_OK(e);
        if (clBuildProgram(prog, 1, &dev, opts.c_str(), nullptr, nullptr) != CL_SUCCESS) {
            size_t n = 0;
            clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
            std::string log(n, '\0');
            clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, n, log.data(), nullptr);
            throw std::runtime_error("OpenCL build failed:\n" + log.substr(0, 4000));
        }
    }

    cl_kernel kernel(const char* name) {
        cl_int e = CL_SUCCESS;
        cl_kernel k = clCreateKernel(prog, name, &e);
        CL_OK(e);
        return k;
    }

    cl_mem buf(size_t bytes, const void* init = nullptr) {
        cl_int e = CL_SUCCESS;
        cl_mem m = clCreateBuffer(ctx, CL_MEM_READ_WRITE | (init ? CL_MEM_COPY_HOST_PTR : 0), std::max<size_t>(bytes, 16),
                                  const_cast<void*>(init), &e);
        CL_OK(e);
        return m;
    }
    void write(cl_mem m, const void* src, size_t bytes) { CL_OK(clEnqueueWriteBuffer(q, m, CL_TRUE, 0, bytes, src, 0, nullptr, nullptr)); }
    void read(cl_mem m, void* dst, size_t bytes) { CL_OK(clEnqueueReadBuffer(q, m, CL_TRUE, 0, bytes, dst, 0, nullptr, nullptr)); }
    void run3(cl_kernel k, size_t gx, size_t gy, size_t gz, size_t lx) {
        const size_t g[3] = {gx * lx, gy, gz};
        const size_t l[3] = {lx, 1, 1};
        CL_OK(clEnqueueNDRangeKernel(q, k, 3, nullptr, g, l, 0, nullptr, nullptr));
        CL_OK(clFinish(q));
    }
    void run(cl_kernel k, size_t gx, size_t gy, size_t lx) {
        const size_t g[2] = {gx * lx, gy};
        const size_t l[2] = {lx, 1};
        CL_OK(clEnqueueNDRangeKernel(q, k, 2, nullptr, g, l, 0, nullptr, nullptr));
        CL_OK(clFinish(q));
    }
};

struct Mem {
    cl_mem m = nullptr;
    explicit Mem(cl_mem x) : m(x) {}
    ~Mem() { if (m) clReleaseMemObject(m); }
    Mem(const Mem&) = delete;
    Mem& operator=(const Mem&) = delete;
};

// A kernel argument that is a table of slot base addresses (the cl_mem `tab` of a SlotPool).
struct TabArg {
    cl_mem m;
};
// A null global pointer argument (kernels that test `ptr == 0`, e.g. an absent permutation).
struct NullArg {};

// A raw SVM address passed as a kernel pointer argument (an array inside a slot's range).
struct SvmArg {
    void* p;
};

struct Kern {
    cl_kernel k = nullptr;
    explicit Kern(cl_kernel x) : k(x) {}
    ~Kern() { if (k) clReleaseKernel(k); }
    Kern(const Kern&) = delete;
    Kern& operator=(const Kern&) = delete;
    template <class... A>
    void args(const A&... a) {
        cl_uint i = 0;
        (set(i++, a), ...);
    }
private:
    void set(cl_uint i, const Mem& m) { CL_OK(clSetKernelArg(k, i, sizeof(cl_mem), &m.m)); }
public:
    // SVM allocations the kernel reaches only through a pointer table (CL_KERNEL_EXEC_INFO_SVM_PTRS).
    void svm_ptrs(const std::vector<void*>& ptrs) {
        CL_OK(clSetKernelExecInfo(k, CL_KERNEL_EXEC_INFO_SVM_PTRS, ptrs.size() * sizeof(void*), ptrs.data()));
    }
private:
    void set(cl_uint i, int v) { CL_OK(clSetKernelArg(k, i, sizeof(int), &v)); }
    void set(cl_uint i, const TabArg& t) { CL_OK(clSetKernelArg(k, i, sizeof(cl_mem), &t.m)); }
    void set(cl_uint i, const NullArg&) {
        const cl_mem z = nullptr;
        CL_OK(clSetKernelArg(k, i, sizeof(cl_mem), &z));
    }
    void set(cl_uint i, float v) { CL_OK(clSetKernelArg(k, i, sizeof(float), &v)); }
    void set(cl_uint i, uint32_t v) { CL_OK(clSetKernelArg(k, i, sizeof(uint32_t), &v)); }
    void set(cl_uint i, const SvmArg& a) { CL_OK(clSetKernelArgSVMPointer(k, i, a.p)); }
};

// Per-slot state the way the engine holds it: every slot owns its own range (here inside one SVM allocation, in a
// shuffled order with sentinel-filled gaps between them), reached by the *_slots kernels through `tab`, a device
// table of slot base addresses. check_gaps() proves no kernel wrote outside a slot's range.
struct SlotPool {
    Cl& cl;
    int n_slots = 0;
    size_t slot_bytes = 0, pitch = 0, total = 0;
    void* base = nullptr;
    std::vector<size_t> off;    // byte offset of every slot inside `base`
    cl_mem tab = nullptr;       // [n_slots] ulong slot base addresses
    static constexpr uint8_t kSentinel = 0xA5;

    SlotPool(Cl& c, int slots, size_t bytes_per_slot, uint32_t seed) : cl(c), n_slots(slots), slot_bytes(bytes_per_slot) {
        cl_device_svm_capabilities caps = 0;
        CL_OK(clGetDeviceInfo(cl.dev, CL_DEVICE_SVM_CAPABILITIES, sizeof(caps), &caps, nullptr));
        if (!(caps & CL_DEVICE_SVM_COARSE_GRAIN_BUFFER)) throw std::runtime_error("OpenCL device without SVM buffers");
        pitch = ((slot_bytes + 4095) / 4096) * 4096 + 4096;  // a page of sentinel after every slot
        total = (size_t)n_slots * pitch + 4096;
        base = clSVMAlloc(cl.ctx, CL_MEM_READ_WRITE, total, 0);  // default alignment (the largest built-in type)
        if (!base) throw std::runtime_error("clSVMAlloc failed");
        std::vector<int> order((size_t)n_slots);
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 rng(seed);
        std::shuffle(order.begin(), order.end(), rng);  // slot s is not at s * pitch: no contiguity assumption
        off.resize((size_t)n_slots);
        for (int s = 0; s < n_slots; ++s) off[(size_t)s] = 4096 + (size_t)order[(size_t)s] * pitch;
        std::vector<uint8_t> fill(total, kSentinel);
        CL_OK(clEnqueueSVMMemcpy(cl.q, CL_TRUE, base, fill.data(), total, 0, nullptr, nullptr));
        std::vector<uint64_t> addr((size_t)n_slots);
        for (int s = 0; s < n_slots; ++s) addr[(size_t)s] = (uint64_t)(uintptr_t)(static_cast<uint8_t*>(base) + off[(size_t)s]);
        tab = cl.buf(addr.size() * 8, addr.data());
    }
    ~SlotPool() {
        if (tab) clReleaseMemObject(tab);
        if (base) clSVMFree(cl.ctx, base);
    }
    SlotPool(const SlotPool&) = delete;
    SlotPool& operator=(const SlotPool&) = delete;
    void* slot_ptr(int s, size_t inner = 0) const { return static_cast<uint8_t*>(base) + off[(size_t)s] + inner; }
    void write(int s, const void* src, size_t bytes, size_t inner = 0) {
        CL_OK(clEnqueueSVMMemcpy(cl.q, CL_TRUE, slot_ptr(s, inner), src, bytes, 0, nullptr, nullptr));
    }
    void read(int s, void* dst, size_t bytes, size_t inner = 0) {
        CL_OK(clEnqueueSVMMemcpy(cl.q, CL_TRUE, dst, slot_ptr(s, inner), bytes, 0, nullptr, nullptr));
    }
    // Number of bytes outside every slot's range that no longer hold the sentinel.
    size_t gap_damage() {
        std::vector<uint8_t> all(total);
        CL_OK(clEnqueueSVMMemcpy(cl.q, CL_TRUE, all.data(), base, total, 0, nullptr, nullptr));
        std::vector<uint8_t> in_slot(total, 0);
        for (int s = 0; s < n_slots; ++s) std::fill(in_slot.begin() + (long)off[(size_t)s], in_slot.begin() + (long)(off[(size_t)s] + slot_bytes), 1);
        size_t bad = 0;
        for (size_t i = 0; i < total; ++i) bad += (!in_slot[i] && all[i] != kSentinel);
        return bad;
    }
};

// BF16 values with the edge cases a decode row can carry: zeros, signed zero, subnormals, large magnitudes.
inline uint16_t rand_bf16(std::mt19937& rng, float scale, bool specials) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    if (specials) {
        const int r = (int)(rng() % 64);
        if (r == 0) return 0x0000;
        if (r == 1) return 0x8000;
        if (r == 2) return (uint16_t)(0x0001 + rng() % 0x7F);           // subnormal
        if (r == 3) return f2bf(u(rng) * 3.0e4f);                        // large
        if (r == 4) return f2bf(u(rng) * 1.0e-30f);                      // tiny normal
    }
    return f2bf(u(rng) * scale);
}

inline std::vector<uint16_t> rand_vec(std::mt19937& rng, size_t n, float scale, bool specials) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = rand_bf16(rng, scale, specials);
    return v;
}

inline int g_fail = 0;
inline bool g_quiet = false;  // negative controls: count mismatches without printing them
inline void expect_same(const char* what, const void* a, const void* b, size_t bytes, int step) {
    size_t nd = 0, first = 0;
    const auto* pa = static_cast<const uint8_t*>(a);
    const auto* pb = static_cast<const uint8_t*>(b);
    for (size_t i = 0; i < bytes; ++i) {
        if (pa[i] != pb[i]) {
            if (!nd) first = i;
            ++nd;
        }
    }
    if (nd) {
        if (!g_quiet) std::printf("  [FAIL] %s step %d: ndiff=%zu bytes (first at %zu)\n", what, step, nd, first);
        ++g_fail;
    }
}

// FP8 E4M3FN byte that is never NaN (0x7F / 0xFF are the NaN codes).
inline uint8_t rand_fp8(std::mt19937& rng) {
    uint8_t b;
    do { b = (uint8_t)(rng() & 0xFF); } while ((b & 0x7F) == 0x7F);
    return b;
}

inline std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}


// Locate kernels/nemochonk_ops.cl from argv[1], the working directory, or this source tree.
inline std::string nemochonk_cl_path(int argc, char** argv, const char* this_file) {
    std::string p = (argc > 1) ? argv[1] : "kernels/nemochonk_ops.cl";
    if (!std::filesystem::exists(p)) {
        p = (std::filesystem::path(this_file).parent_path().parent_path() / "kernels" / "nemochonk_ops.cl").string();
    }
    return p;
}

} // namespace nc_ocl
