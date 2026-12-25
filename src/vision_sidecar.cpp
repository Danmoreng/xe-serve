// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "vision_sidecar.hpp"
#include "json_mini.hpp"
#include "muse_glimmer_vision_cpu.hpp"
#include "nemochonk_vision_cpu.hpp"
#include "qwen4_vision.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace xe2 {
namespace {

constexpr uint32_t kRequestMagic = 0x56534331u;  // VSC1
constexpr uint32_t kResponseMagic = 0x56535231u; // VSR1
constexpr uint32_t kActionProbe = 0;
constexpr uint32_t kActionPreprocess = 1;
constexpr char kShmPrefix[] = "/xe-vs-";

struct SidecarRequest {
    uint32_t magic = kRequestMagic;
    uint32_t action = kActionProbe;
    uint32_t model = 0;
    uint32_t reserved = 0;
    int32_t patch_size = 16;
    int32_t merge_size = 2;
    int32_t temporal_patch_size = 2;
    int32_t min_pixels = 65536;
    int32_t max_pixels = 2048 * 2048;
    int32_t max_image_tokens = 4096;
    int32_t max_image_size = 1540;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float stddev[3] = {0.5f, 0.5f, 0.5f};
    int32_t worker_delay_ms = 0;
    uint32_t in_len = 0;
    char in_shm[64] = {};
    char out_shm[64] = {};
};

struct SidecarResponse {
    uint32_t magic = kResponseMagic;
    int32_t status = 0; // 0 = ok, 1 = image/config error
    int32_t grid_h = 0;
    int32_t grid_w = 0;
    int32_t num_tokens = 0;
    int32_t out_w = 0;
    int32_t out_h = 0;
    uint32_t out_len = 0;
    uint32_t err_len = 0;
};

bool write_full(int fd, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    while (len > 0) {
        const ssize_t n = ::write(fd, p, len);
        if (n > 0) {
            p += n;
            len -= (size_t)n;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            pollfd pfd{fd, POLLOUT, 0};
            if (::poll(&pfd, 1, 1000) <= 0) return false;
        } else {
            return false;
        }
    }
    return true;
}

bool read_full_fd(int fd, void* data, size_t len) {
    auto* p = static_cast<uint8_t*>(data);
    while (len > 0) {
        const ssize_t n = ::read(fd, p, len);
        if (n > 0) {
            p += n;
            len -= (size_t)n;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

bool read_full_timeout(int fd, void* data, size_t len, int timeout_ms) {
    auto* p = static_cast<uint8_t*>(data);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (len > 0) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return false;
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        pollfd pfd{fd, POLLIN, 0};
        const int pr = ::poll(&pfd, 1, (int)std::max<long long>(1, std::min<long long>(left, 100)));
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pr == 0) continue;
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
            const ssize_t n = ::read(fd, p, len);
            if (n > 0) {
                p += n;
                len -= (size_t)n;
                continue;
            }
            return false;
        }
        const ssize_t n = ::read(fd, p, len);
        if (n > 0) {
            p += n;
            len -= (size_t)n;
        } else if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

std::string unique_shm_name(const char* suffix, uint64_t seq) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s%lld-%llu-%s", kShmPrefix, (long long)::getpid(),
                  (unsigned long long)seq, suffix);
    return buf;
}

struct ShmMapping {
    std::string name;
    uint8_t* ptr = nullptr;
    size_t len = 0;
    ~ShmMapping() {
        if (ptr && ptr != MAP_FAILED) ::munmap(ptr, len);
        if (!name.empty()) ::shm_unlink(name.c_str());
    }
    void release_no_unlink() {
        if (ptr && ptr != MAP_FAILED) ::munmap(ptr, len);
        ptr = nullptr;
        len = 0;
        name.clear();
    }
};

bool shm_create_and_map(const std::string& name, size_t len, ShmMapping& out, std::string& err) {
    const int fd = ::shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) {
        err = std::string("vision sidecar shm_open failed: ") + std::strerror(errno);
        return false;
    }
    const size_t alloc_len = std::max<size_t>(len, 1);
    if (::ftruncate(fd, (off_t)alloc_len) != 0) {
        err = std::string("vision sidecar ftruncate failed: ") + std::strerror(errno);
        ::close(fd);
        ::shm_unlink(name.c_str());
        return false;
    }
    void* p = ::mmap(nullptr, alloc_len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) {
        err = std::string("vision sidecar mmap failed: ") + std::strerror(errno);
        ::shm_unlink(name.c_str());
        return false;
    }
    out.name = name;
    out.ptr = static_cast<uint8_t*>(p);
    out.len = alloc_len;
    return true;
}

bool shm_map_existing(const std::string& name, size_t len, ShmMapping& out, std::string& err) {
    const int fd = ::shm_open(name.c_str(), O_RDWR, 0600);
    if (fd < 0) {
        err = std::string("vision sidecar shm_open(existing) failed: ") + std::strerror(errno);
        return false;
    }
    const size_t alloc_len = std::max<size_t>(len, 1);
    void* p = ::mmap(nullptr, alloc_len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) {
        err = std::string("vision sidecar mmap(existing) failed: ") + std::strerror(errno);
        return false;
    }
    out.name = name;
    out.ptr = static_cast<uint8_t*>(p);
    out.len = alloc_len;
    return true;
}

struct WorkerResult {
    SidecarResponse resp;
    std::vector<uint8_t> payload;
    std::string error;
    bool timed_out = false;
};

WorkerResult process_request(const SidecarRequest& req) {
    WorkerResult out;
    auto fail = [&](const std::string& msg) {
        out.error = msg;
        return out;
    };
    if (req.in_len == 0 || req.in_len > (uint32_t)256 * 1024 * 1024) {
        return fail("vision sidecar: invalid input image length");
    }
    std::vector<uint8_t> bytes(req.in_len);
    ShmMapping in_map;
    std::string m_err;
    if (!shm_map_existing(req.in_shm, req.in_len, in_map, m_err)) return fail(m_err);
    std::memcpy(bytes.data(), in_map.ptr, req.in_len);
    in_map.release_no_unlink();

    if (req.worker_delay_ms > 0) (void)::poll(nullptr, 0, req.worker_delay_ms);

    const auto model = static_cast<VisionSidecar::ImageSpec::Model>(req.model);
    int w = 0, h = 0;
    std::string err;
    auto send_ok = [&](int grid_h, int grid_w, int num_tokens, int out_w, int out_h,
                       const std::vector<uint8_t>* rgb, const std::vector<uint16_t>* patches) -> WorkerResult {
        SidecarResponse resp;
        resp.status = 0;
        resp.grid_h = grid_h;
        resp.grid_w = grid_w;
        resp.num_tokens = num_tokens;
        resp.out_w = out_w;
        resp.out_h = out_h;
        if (req.action == kActionPreprocess) {
            const size_t rgb_len = rgb ? rgb->size() : 0;
            const size_t patch_len = patches ? patches->size() * sizeof(uint16_t) : 0;
            if (rgb_len + patch_len + 8 > (size_t)req.max_pixels * 16 + 512 * 1024 * 1024) {
                // fall through to payload cap below
            }
            const size_t total = 8 + rgb_len + patch_len;
            if (total > (size_t)512 * 1024 * 1024) {
                out.error = "vision sidecar: output payload exceeds cap";
                return out;
            }
            ShmMapping out_map;
            if (!shm_create_and_map(req.out_shm, total, out_map, err)) {
                out.error = err;
                return out;
            }
            const uint32_t rl = (uint32_t)rgb_len, pl = (uint32_t)patch_len;
            std::memcpy(out_map.ptr, &rl, 4);
            std::memcpy(out_map.ptr + 4, &pl, 4);
            if (rgb_len) std::memcpy(out_map.ptr + 8, rgb->data(), rgb_len);
            if (patch_len) std::memcpy(out_map.ptr + 8 + rgb_len, patches->data(), patch_len);
            out_map.release_no_unlink();
            resp.out_len = (uint32_t)total;
        }
        out.resp = resp;
        return out;
    };

    if (req.action == kActionProbe) {
        std::vector<uint8_t> rgb;
        if (!vision::decode_image_rgb(bytes.data(), bytes.size(), w, h, rgb, err)) return fail(err);
        int grid_h = 0, grid_w = 0, tokens = 0;
        if (model == VisionSidecar::ImageSpec::Model::Qwen4) {
            int rh = 0, rw = 0;
            if (!vision::smart_resize(h, w, req.patch_size * req.merge_size, req.min_pixels, req.max_pixels, rh, rw, err))
                return fail(err);
            grid_h = rh / req.patch_size;
            grid_w = rw / req.patch_size;
            tokens = (grid_h / req.merge_size) * (grid_w / req.merge_size);
        } else if (model == VisionSidecar::ImageSpec::Model::Muse) {
            try {
                const auto [th, tw] = muse_vision::smart_resize(h, w, req.patch_size * req.merge_size, req.max_image_tokens);
                grid_h = th / req.patch_size;
                grid_w = tw / req.patch_size;
                tokens = (grid_h / req.merge_size) * (grid_w / req.merge_size);
            } catch (const std::exception& ex) {
                return fail(ex.what());
            }
        } else {
            double wf = w, hf = h;
            const double ratio = std::max(hf / req.max_image_size, wf / req.max_image_size);
            int wi = w, hi = h;
            if (ratio > 1.0) {
                wi = std::max((int)std::nearbyint(wf / ratio), 1);
                hi = std::max((int)std::nearbyint(hf / ratio), 1);
            }
            const int tp = req.patch_size * req.merge_size;
            const int cols = (wi - 1) / tp + 1;
            const int rows = (hi - 1) / tp + 1;
            grid_h = rows * req.merge_size;
            grid_w = cols * req.merge_size;
            tokens = rows * cols;
        }
        return send_ok(grid_h, grid_w, tokens, 0, 0, nullptr, nullptr);
    }

    if (req.action == kActionPreprocess) {
        std::vector<uint8_t> src_rgb;
        if (!vision::decode_image_rgb(bytes.data(), bytes.size(), w, h, src_rgb, err)) return fail(err);
        if (model == VisionSidecar::ImageSpec::Model::Qwen4) {
            int dst_h = 0, dst_w = 0;
            if (!vision::smart_resize(h, w, req.patch_size * req.merge_size, req.min_pixels, req.max_pixels, dst_h, dst_w, err))
                return fail(err);
            std::vector<uint8_t> resized;
            vision::resize_rgb_bicubic(src_rgb.data(), w, h, dst_w, dst_h, resized);
            Qwen4VisionConfig cfg;
            cfg.patch_size = req.patch_size;
            cfg.spatial_merge_size = req.merge_size;
            cfg.temporal_patch_size = req.temporal_patch_size;
            cfg.in_channels = 3;
            cfg.min_pixels = req.min_pixels;
            cfg.max_pixels = req.max_pixels;
            int gh = 0, gw = 0;
            std::vector<uint16_t> patches;
            try {
                vision::build_vision_patches_bf16(resized.data(), dst_h, dst_w, cfg, gh, gw, patches, nullptr);
            } catch (const std::exception& ex) {
                return fail(ex.what());
            }
            const int tokens = (gh / req.merge_size) * (gw / req.merge_size);
            return send_ok(gh, gw, tokens, dst_w, dst_h, &resized, &patches);
        }
        if (model == VisionSidecar::ImageSpec::Model::Muse) {
            const int factor = req.patch_size * req.merge_size;
            int target_h = 0, target_w = 0;
            try {
                const auto sz = muse_vision::smart_resize(h, w, factor, req.max_image_tokens);
                target_h = sz.first;
                target_w = sz.second;
            } catch (const std::exception& ex) {
                return fail(ex.what());
            }
            const int gh = target_h / req.patch_size, gw = target_w / req.patch_size;
            const int tokens = (gh / req.merge_size) * (gw / req.merge_size);
            std::vector<float> rgb_01;
            try {
                muse_vision::resize_rgb_lanczos3(src_rgb.data(), w, h, target_w, target_h, rgb_01);
            } catch (const std::exception& ex) {
                return fail(ex.what());
            }
            std::vector<uint8_t> resized((size_t)target_w * target_h * 3);
            for (size_t i = 0; i < resized.size(); ++i) {
                const long v = std::lround(std::clamp(rgb_01[i], 0.0f, 1.0f) * 255.0f);
                resized[i] = (uint8_t)std::clamp<long>(v, 0, 255);
            }
            const int raw_k = 3 * req.temporal_patch_size * req.patch_size * req.patch_size;
            const int pad_k = ((raw_k + 63) / 64) * 64;
            const float inv_std[3] = {1.0f / req.stddev[0], 1.0f / req.stddev[1], 1.0f / req.stddev[2]};
            std::vector<uint16_t> patches;
            try {
                muse_vision::patchify_rgb_bf16_norm(rgb_01.data(), target_h, target_w, req.patch_size,
                                                     req.temporal_patch_size, pad_k, req.mean, inv_std, patches);
            } catch (const std::exception& ex) {
                return fail(ex.what());
            }
            return send_ok(gh, gw, tokens, target_w, target_h, &resized, &patches);
        }
        // NemoChonk Pixtral path: RGBA over white then OpenCV cubic resize + CLIP normalization.
        NcVisionConfig cfg;
        cfg.patch_size = req.patch_size;
        cfg.spatial_merge_size = req.merge_size;
        cfg.max_image_size = req.max_image_size;
        cfg.num_channels = 3;
        std::vector<float> rgb_f((size_t)w * h * 3);
        for (size_t i = 0; i < rgb_f.size(); ++i) rgb_f[i] = (float)src_rgb[i];
        ncv::NcPreprocessed pp;
        try {
            pp = ncv::preprocess_rgb(rgb_f, w, h, cfg);
        } catch (const std::exception& ex) {
            return fail(ex.what());
        }
        const int tokens = (pp.gh / req.merge_size) * (pp.gw / req.merge_size);
        std::vector<uint8_t> resized;
        return send_ok(pp.gh, pp.gw, tokens, 0, 0, &resized, &pp.patches_bf16);
    }
    return fail("vision sidecar: unknown action");
}

} // namespace

struct VisionSidecar::Worker {
    pid_t pid = -1;
    int write_fd = -1;
    int read_fd = -1;
};

VisionSidecar::VisionSidecar() : options_{} {}
VisionSidecar::VisionSidecar(Options options) : options_(options) {}

VisionSidecar::~VisionSidecar() {
    std::lock_guard lock(mu_);
    stop_worker_locked();
}

void VisionSidecar::stop_worker_locked() {
    if (!worker_) return;
    if (worker_->write_fd >= 0) ::close(worker_->write_fd);
    if (worker_->read_fd >= 0) ::close(worker_->read_fd);
    worker_->write_fd = worker_->read_fd = -1;
    if (worker_->pid > 0) {
        if (::waitpid(worker_->pid, nullptr, WNOHANG) == 0) {
            ::kill(worker_->pid, SIGKILL);
            while (::waitpid(worker_->pid, nullptr, 0) < 0 && errno == EINTR) {}
        }
    }
    worker_.reset();
}

bool VisionSidecar::ensure_worker_locked(std::string& err) {
    if (worker_ && worker_->pid > 0) {
        int status = 0;
        const pid_t wp = ::waitpid(worker_->pid, &status, WNOHANG);
        if (wp == 0) return true; // alive
        // Dead unexpectedly: reap/close and respawn below.
        if (worker_->write_fd >= 0) ::close(worker_->write_fd);
        if (worker_->read_fd >= 0) ::close(worker_->read_fd);
        worker_.reset();
    }
    int in_pipe[2] = {-1, -1}, out_pipe[2] = {-1, -1};
    if (::pipe(in_pipe) != 0 || ::pipe(out_pipe) != 0) {
        err = std::string("vision sidecar pipe failed: ") + std::strerror(errno);
        if (in_pipe[0] >= 0) { ::close(in_pipe[0]); ::close(in_pipe[1]); }
        if (out_pipe[0] >= 0) { ::close(out_pipe[0]); ::close(out_pipe[1]); }
        return false;
    }
    ::signal(SIGPIPE, SIG_IGN);
    std::fflush(nullptr);
    const pid_t pid = ::fork();
    if (pid < 0) {
        err = std::string("vision sidecar fork failed: ") + std::strerror(errno);
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        return false;
    }
    if (pid == 0) {
        // Child: private worker loop over the two pipe ends.
        ::close(in_pipe[1]);
        ::close(out_pipe[0]);
        if (::dup2(in_pipe[0], STDIN_FILENO) < 0 || ::dup2(out_pipe[1], STDOUT_FILENO) < 0) _exit(126);
        if (in_pipe[0] != STDIN_FILENO) ::close(in_pipe[0]);
        if (out_pipe[1] != STDOUT_FILENO) ::close(out_pipe[1]);
        const int rc = run_vision_sidecar_worker();
        _exit(rc == 0 ? 0 : 1);
    }
    ::close(in_pipe[0]);
    ::close(out_pipe[1]);
    auto w = std::make_unique<Worker>();
    w->pid = pid;
    w->write_fd = in_pipe[1];
    w->read_fd = out_pipe[0];
    worker_ = std::move(w);
    if (requests_.load(std::memory_order_relaxed) > 0 || respawns_.load(std::memory_order_relaxed) > 0)
        respawns_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool VisionSidecar::request_locked(uint32_t action, const uint8_t* bytes, size_t len, const ImageSpec& spec,
                                   ProbeResult& probe_out, PreprocessResult& pre_out, std::string& err) {
    if (!bytes || len == 0 || len > (size_t)options_.max_payload_bytes) {
        err = "Empty or oversized image buffer";
        return false;
    }
    static std::atomic<uint64_t> seq_counter{1};
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (!ensure_worker_locked(err)) return false;
        const uint64_t seq = seq_counter.fetch_add(1, std::memory_order_relaxed);
        const std::string in_name = unique_shm_name("in", seq);
        const std::string out_name = unique_shm_name("out", seq);
        struct OutNameCleanup {
            const std::string& name;
            ~OutNameCleanup() { if (!name.empty()) ::shm_unlink(name.c_str()); }
        } out_cleanup{out_name};
        ShmMapping in_map;
        if (!shm_create_and_map(in_name, len, in_map, err)) return false;
        std::memcpy(in_map.ptr, bytes, len);

        SidecarRequest req;
        req.action = action;
        req.model = (uint32_t)spec.model;
        req.patch_size = spec.patch_size;
        req.merge_size = spec.merge_size;
        req.temporal_patch_size = spec.temporal_patch_size;
        req.min_pixels = spec.min_pixels;
        req.max_pixels = spec.max_pixels;
        req.max_image_tokens = spec.max_image_tokens;
        req.max_image_size = spec.max_image_size;
        for (int i = 0; i < 3; ++i) {
            req.mean[i] = spec.mean[i];
            req.stddev[i] = spec.stddev[i];
        }
        req.worker_delay_ms = options_.worker_delay_ms;
        req.in_len = (uint32_t)len;
        std::snprintf(req.in_shm, sizeof(req.in_shm), "%s", in_name.c_str());
        std::snprintf(req.out_shm, sizeof(req.out_shm), "%s", out_name.c_str());
        requests_.fetch_add(1, std::memory_order_relaxed);

        bool transport_failed = false;
        bool timed_out = false;
        if (!write_full(worker_->write_fd, &req, sizeof(req))) {
            transport_failed = true;
        } else {
            SidecarResponse resp;
            if (!read_full_timeout(worker_->read_fd, &resp, sizeof(resp), options_.timeout_ms)) {
                // Distinguish timeout from abrupt worker death by checking liveness.
                int status = 0;
                const pid_t wp = ::waitpid(worker_->pid, &status, WNOHANG);
                if (wp == 0) timed_out = true;
                transport_failed = true;
            } else if (resp.magic != kResponseMagic) {
                err = "vision sidecar: malformed response header";
                stop_worker_locked();
                return false;
            } else if (resp.status != 0) {
                std::string msg((size_t)std::min<uint32_t>(resp.err_len, 64 * 1024), '\0');
                if (resp.err_len > 0 && !read_full_timeout(worker_->read_fd, msg.data(), msg.size(), options_.timeout_ms))
                    msg = "vision sidecar: failed to read error message";
                if (resp.err_len > 64 * 1024) {
                    // Drain any remainder so the stream stays aligned.
                    std::string junk;
                    size_t left = resp.err_len - msg.size();
                    while (left > 0) {
                        char buf[4096];
                        const size_t take = std::min(left, sizeof(buf));
                        if (!read_full_timeout(worker_->read_fd, buf, take, options_.timeout_ms)) break;
                        left -= take;
                    }
                }
                err = msg.empty() ? "vision sidecar: image processing failed" : msg;
                return false;
            } else {
                if (action == kActionPreprocess) {
                    if (resp.out_len < 8 || resp.out_len > (uint32_t)options_.max_payload_bytes) {
                        err = "vision sidecar: invalid output payload length";
                        stop_worker_locked();
                        return false;
                    }
                    ShmMapping out_map;
                    if (!shm_map_existing(out_name, resp.out_len, out_map, err)) {
                        stop_worker_locked();
                        return false;
                    }
                    uint32_t rgb_len = 0, patches_len = 0;
                    std::memcpy(&rgb_len, out_map.ptr, 4);
                    std::memcpy(&patches_len, out_map.ptr + 4, 4);
                    if ((uint64_t)rgb_len + (uint64_t)patches_len + 8 != resp.out_len) {
                        err = "vision sidecar: corrupt output payload lengths";
                        stop_worker_locked();
                        return false;
                    }
                    pre_out.grid_h = resp.grid_h;
                    pre_out.grid_w = resp.grid_w;
                    pre_out.num_tokens = resp.num_tokens;
                    pre_out.out_w = resp.out_w;
                    pre_out.out_h = resp.out_h;
                    pre_out.rgb.assign(out_map.ptr + 8, out_map.ptr + 8 + rgb_len);
                    pre_out.patches_bf16.resize(patches_len / sizeof(uint16_t));
                    if (patches_len) std::memcpy(pre_out.patches_bf16.data(), out_map.ptr + 8 + rgb_len, patches_len);
                } else {
                    probe_out.grid_h = resp.grid_h;
                    probe_out.grid_w = resp.grid_w;
                    probe_out.num_tokens = resp.num_tokens;
                }
                return true;
            }
        }
        if (timed_out) {
            timeouts_.fetch_add(1, std::memory_order_relaxed);
            err = "vision sidecar: worker timed out";
            stop_worker_locked();
            return false;
        }
        if (transport_failed) {
            stop_worker_locked();
            if (attempt == 0) continue; // crashed worker: respawn and retry once
            err = "vision sidecar: worker exited unexpectedly";
            return false;
        }
    }
    err = "vision sidecar: request failed";
    return false;
}

bool VisionSidecar::probe(const uint8_t* bytes, size_t len, const ImageSpec& spec, ProbeResult& out, std::string& err) {
    std::lock_guard lock(mu_);
    PreprocessResult unused;
    return request_locked(kActionProbe, bytes, len, spec, out, unused, err);
}

bool VisionSidecar::preprocess(const uint8_t* bytes, size_t len, const ImageSpec& spec, PreprocessResult& out, std::string& err) {
    std::lock_guard lock(mu_);
    ProbeResult unused;
    return request_locked(kActionPreprocess, bytes, len, spec, unused, out, err);
}

int VisionSidecar::worker_pid() const {
    std::lock_guard lock(mu_);
    return worker_ ? (int)worker_->pid : -1;
}

int run_vision_sidecar_worker() {
    for (;;) {
        SidecarRequest req;
        if (!read_full_fd(STDIN_FILENO, &req, sizeof(req))) return 0;
        if (req.magic != kRequestMagic) return 2;
        WorkerResult result = process_request(req);
        SidecarResponse resp = result.resp;
        if (result.resp.magic != kResponseMagic) {
            resp = SidecarResponse{};
            resp.status = 1;
            resp.err_len = (uint32_t)result.error.size();
        } else if (!result.error.empty()) {
            resp = SidecarResponse{};
            resp.status = 1;
            resp.err_len = (uint32_t)result.error.size();
        }
        if (!write_full(STDOUT_FILENO, &resp, sizeof(resp))) return 3;
        if (resp.status != 0 && resp.err_len > 0) {
            if (!write_full(STDOUT_FILENO, result.error.data(), result.error.size())) return 3;
        }
    }
}

bool is_vision_sidecar_worker_invocation(int argc, char** argv) {
    return argc >= 2 && argv && argv[1] && std::strcmp(argv[1], "--vision-sidecar-worker") == 0;
}

namespace {
std::mutex g_sidecar_mu;
std::shared_ptr<VisionSidecar> g_sidecar;
} // namespace

std::shared_ptr<VisionSidecar> process_vision_sidecar() {
    std::lock_guard lock(g_sidecar_mu);
    return g_sidecar;
}

void install_process_vision_sidecar(std::shared_ptr<VisionSidecar> sidecar) {
    std::lock_guard lock(g_sidecar_mu);
    g_sidecar = std::move(sidecar);
}

} // namespace xe2
