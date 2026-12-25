// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Optional out-of-process vision front-end (--vision-sidecar): image decode, resize and RGB/patch
// tensor extraction run in a disposable worker process. Control headers travel over pipes and image
// payloads over POSIX shared memory; a hung or crashed worker is killed and respawned cleanly so a
// hostile image cannot take down the serving process.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace xe2 {

class VisionSidecar {
public:
    struct ImageSpec {
        enum class Model : uint32_t { Qwen4 = 0, Muse = 1, Nemo = 2 };
        Model model = Model::Qwen4;
        int patch_size = 16;
        int merge_size = 2;
        int temporal_patch_size = 2;
        int min_pixels = 65536;
        int max_pixels = 2048 * 2048;
        int max_image_tokens = 4096;
        int max_image_size = 1540;
        float mean[3] = {0.5f, 0.5f, 0.5f};
        float stddev[3] = {0.5f, 0.5f, 0.5f};
    };
    struct ProbeResult {
        int grid_h = 0;
        int grid_w = 0;
        int num_tokens = 0;
    };
    struct PreprocessResult {
        int grid_h = 0;
        int grid_w = 0;
        int num_tokens = 0;
        int out_w = 0;
        int out_h = 0;
        std::vector<uint8_t> rgb;       // resized RGB [out_h * out_w * 3] (Qwen4/Muse/Nemo when available)
        std::vector<uint16_t> patches_bf16;
    };

    struct Options {
        int timeout_ms = 15000;
        int max_payload_bytes = 512 * 1024 * 1024;
        // Test-only delay injected inside the worker before replying (used to verify timeouts/respawn).
        int worker_delay_ms = 0;
    };

    VisionSidecar();
    explicit VisionSidecar(Options options);
    ~VisionSidecar();
    VisionSidecar(const VisionSidecar&) = delete;
    VisionSidecar& operator=(const VisionSidecar&) = delete;

    bool probe(const uint8_t* bytes, size_t len, const ImageSpec& spec, ProbeResult& out, std::string& err);
    bool preprocess(const uint8_t* bytes, size_t len, const ImageSpec& spec, PreprocessResult& out, std::string& err);

    int worker_pid() const;
    uint64_t respawns() const { return respawns_.load(std::memory_order_relaxed); }
    uint64_t timeouts() const { return timeouts_.load(std::memory_order_relaxed); }
    uint64_t requests() const { return requests_.load(std::memory_order_relaxed); }

private:
    struct Worker;
    bool ensure_worker_locked(std::string& err);
    void stop_worker_locked();
    bool request_locked(uint32_t action, const uint8_t* bytes, size_t len, const ImageSpec& spec,
                        ProbeResult& probe_out, PreprocessResult& pre_out, std::string& err);

    Options options_;
    mutable std::mutex mu_;
    std::unique_ptr<Worker> worker_;
    std::atomic<uint64_t> respawns_{0};
    std::atomic<uint64_t> timeouts_{0};
    std::atomic<uint64_t> requests_{0};
};

// Process-wide sidecar installed by --vision-sidecar. Null means in-process preprocessing.
std::shared_ptr<VisionSidecar> process_vision_sidecar();
void install_process_vision_sidecar(std::shared_ptr<VisionSidecar> sidecar);

// Worker entry point: reads length-prefixed control headers from stdin and writes replies to stdout.
// Runs in the forked child process; returns only on EOF/error (the child exits immediately after).
int run_vision_sidecar_worker();

// Convenience command-line hook used by main(): true when argv requests the internal worker.
bool is_vision_sidecar_worker_invocation(int argc, char** argv);

} // namespace xe2
