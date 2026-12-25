// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// CPU-only regression for --vision-sidecar: out-of-process image decode/resize/patch extraction over
// pipes + POSIX shared memory, exact parity with the in-process path, timeout handling and clean respawn.
#include "../src/vision_sidecar.hpp"
#include "../src/qwen4_vision.hpp"
#include "../src/muse_glimmer_vision_cpu.hpp"

#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace xe2;

namespace {

void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::abort();
    }
}

std::vector<uint8_t> make_ppm(int w, int h) {
    std::string header = "P6\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
    std::vector<uint8_t> out(header.begin(), header.end());
    out.reserve(out.size() + (size_t)w * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            out.push_back((uint8_t)((x * 7 + y * 3) & 0xFF));
            out.push_back((uint8_t)((x * 2 + y * 11 + 40) & 0xFF));
            out.push_back((uint8_t)((x * 5 + y * 13 + 90) & 0xFF));
        }
    }
    return out;
}

VisionSidecar::ImageSpec qwen_spec() {
    VisionSidecar::ImageSpec spec;
    spec.model = VisionSidecar::ImageSpec::Model::Qwen4;
    spec.patch_size = 16;
    spec.merge_size = 2;
    spec.temporal_patch_size = 2;
    spec.min_pixels = 65536;
    spec.max_pixels = 4194304;
    return spec;
}

void test_parity_and_payload() {
    const auto ppm = make_ppm(40, 30);
    VisionSidecar sc;
    const auto spec = qwen_spec();
    VisionSidecar::ProbeResult pr;
    std::string err;
    check(sc.probe(ppm.data(), ppm.size(), spec, pr, err), "sidecar probe succeeds");
    check(pr.grid_h > 0 && pr.grid_w > 0 && pr.num_tokens == (pr.grid_h / 2) * (pr.grid_w / 2),
          "sidecar probe returns valid grid geometry");

    VisionSidecar::PreprocessResult pre;
    check(sc.preprocess(ppm.data(), ppm.size(), spec, pre, err), "sidecar preprocess succeeds");
    int sw = 0, sh = 0;
    std::vector<uint8_t> rgb;
    check(vision::decode_image_rgb(ppm.data(), ppm.size(), sw, sh, rgb, err), "in-process decode succeeds");
    int dh = 0, dw = 0;
    check(vision::smart_resize(sh, sw, 16 * 2, spec.min_pixels, spec.max_pixels, dh, dw, err), "local smart_resize");
    std::vector<uint8_t> resized;
    vision::resize_rgb_bicubic(rgb.data(), sw, sh, dw, dh, resized);
    Qwen4VisionConfig cfg;
    int gh = 0, gw = 0;
    std::vector<uint16_t> patches;
    vision::build_vision_patches_bf16(resized.data(), dh, dw, cfg, gh, gw, patches, nullptr);
    check(pre.grid_h == gh && pre.grid_w == gw && pre.num_tokens == pr.num_tokens, "sidecar grid equals in-process grid");
    check(pre.out_w == dw && pre.out_h == dh && pre.rgb == resized, "sidecar resized RGB matches in-process bytes");
    check(pre.patches_bf16 == patches, "sidecar BF16 patches match in-process bytes");

    // Muse and Nemo probe paths share the same isolated worker.
    VisionSidecar::ImageSpec muse = spec;
    muse.model = VisionSidecar::ImageSpec::Model::Muse;
    muse.patch_size = 14;
    muse.merge_size = 2;
    muse.temporal_patch_size = 2;
    muse.max_image_tokens = 4096;
    muse.mean[0] = muse.mean[1] = muse.mean[2] = 0.5f;
    muse.stddev[0] = muse.stddev[1] = muse.stddev[2] = 0.5f;
    VisionSidecar::ProbeResult mp;
    check(sc.probe(ppm.data(), ppm.size(), muse, mp, err), "sidecar Muse probe succeeds");
    const auto [th, tw] = muse_vision::smart_resize(30, 40, 14 * 2, 4096);
    check(mp.grid_h == th / 14 && mp.grid_w == tw / 14, "Muse probe geometry matches local smart_resize");
    VisionSidecar::PreprocessResult mpre;
    check(sc.preprocess(ppm.data(), ppm.size(), muse, mpre, err), "sidecar Muse preprocess succeeds");
    check(mpre.grid_h == mp.grid_h && mpre.grid_w == mp.grid_w && !mpre.patches_bf16.empty(),
          "Muse preprocess returns patches for the probed grid");

    VisionSidecar::ImageSpec nemo = spec;
    nemo.model = VisionSidecar::ImageSpec::Model::Nemo;
    nemo.patch_size = 14;
    nemo.merge_size = 2;
    nemo.max_image_size = 1540;
    VisionSidecar::ProbeResult np;
    check(sc.probe(ppm.data(), ppm.size(), nemo, np, err), "sidecar Nemo probe succeeds");
    check(np.num_tokens == 4 && np.grid_h == 4 && np.grid_w == 4, "Nemo probe geometry for a small image");
}

void test_errors_crash_and_timeout() {
    const auto ppm = make_ppm(32, 32);
    const auto spec = qwen_spec();
    VisionSidecar sc;
    VisionSidecar::ProbeResult pr;
    std::string err;
    check(sc.probe(ppm.data(), ppm.size(), spec, pr, err), "initial probe succeeds");
    const int first_pid = sc.worker_pid();
    check(first_pid > 0, "worker pid exposed");

    // An invalid payload is reported cleanly and does not poison the resident worker.
    const uint8_t garbage[] = {1, 2, 3, 4, 5, 6, 7, 8};
    check(!sc.probe(garbage, sizeof(garbage), spec, pr, err), "corrupt guest image fails cleanly");
    check(!err.empty(), "corrupt image reports an error");
    check(sc.worker_pid() == first_pid, "corrupt image does not kill the worker");
    check(sc.probe(ppm.data(), ppm.size(), spec, pr, err), "worker still serves after corrupt image");

    // Killing the worker is recovered transparently on the next request.
    check(::kill(first_pid, SIGKILL) == 0, "kill worker");
    for (int i = 0; i < 100; ++i) {
        if (sc.worker_pid() != first_pid) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    check(sc.probe(ppm.data(), ppm.size(), spec, pr, err), "probe succeeds after worker crash");
    check(sc.worker_pid() > 0 && sc.worker_pid() != first_pid, "worker respawned with a new pid");
    check(sc.respawns() >= 1, "respawn counter incremented");

    // A hung worker is killed at the timeout and the request returns an error.
    VisionSidecar::Options slow_opts;
    slow_opts.timeout_ms = 50;
    slow_opts.worker_delay_ms = 400;
    VisionSidecar slow(slow_opts);
    check(!slow.probe(ppm.data(), ppm.size(), spec, pr, err), "hung worker times out");
    check(err.find("timed out") != std::string::npos, "timeout error names the timeout");
    check(slow.timeouts() == 1, "timeout counter incremented");
    check(slow.worker_pid() == -1, "timed-out worker is cleaned up");
}

} // namespace

int main() {
    test_parity_and_payload();
    test_errors_crash_and_timeout();
    std::puts("test_vision_sidecar_cpu: PASS");
    return 0;
}
