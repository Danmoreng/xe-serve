// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Design-C multi-process Router Mode (`xe-serve router --profiles <file.json>`, Issue #525).
// Owns one stable HTTP listener, spawns isolated `xe-serve serve` loopback workers per canonical
// profile, enforces device-overlap LRU eviction, single-flight lazy loading, bounded queue caps,
// transparent SSE streaming proxy, router-owned `previous_response_id` continuations, and
// opt-in loopback controller routes (`/v1/router/*`).

#include "router_config.hpp"
#include "router_responses_store.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace xe2::router {

struct RouterServerConfig {
    std::string host = "127.0.0.1";
    int port = 8000;
    std::string profiles_path;
    std::string xe_serve_exe;
    std::string kernels_dir;
    std::string api_key;
    std::string control_api_key;
    bool allow_control = false;
    std::string cors_origin;
    std::string default_model_override;
    int max_queue_override = 0;       // > 0 overrides catalog max_queue.
    int load_timeout_s_override = 0;  // > 0 overrides catalog load_timeout_s.
    int idle_timeout_s_override = -1; // >= 0 overrides catalog idle_timeout_s.
    size_t max_stored_responses = 512;
    size_t max_stored_response_bytes = RouterResponsesStore::kDefaultMaxBytes;
    int64_t response_ttl_s = 3600;
    int stop_grace_ms = 4000;
};

enum class WorkerPhase {
    Stopped,
    Starting,
    Ready,
    Draining,
    Error,
};

inline const char* worker_phase_name(WorkerPhase p) noexcept {
    switch (p) {
        case WorkerPhase::Stopped:  return "stopped";
        case WorkerPhase::Starting: return "starting";
        case WorkerPhase::Ready:    return "ready";
        case WorkerPhase::Draining: return "draining";
        case WorkerPhase::Error:    return "error";
    }
    return "stopped";
}

// Handle for one running worker backend (real child process in production; loopback mock in tests).
struct WorkerHandle {
    int port = 0;
    int64_t pid = 0;
    std::string internal_api_key;
    uint64_t generation = 0;
    std::shared_ptr<void> opaque; // Spawner-owned state (pipe reader thread, mock server, etc.).
};

// Injectable spawner interface so CPU tests can exercise the complete router state machine,
// HTTP/SSE proxy, eviction, reload, and failover without a GPU or external binaries.
class WorkerSpawner {
public:
    virtual ~WorkerSpawner() = default;

    // Pre-eviction fail-closed validation of a canonical profile (model path, config files,
    // and worker CLI flags). Called before startup, reload/validate, and before evicting any
    // healthy worker so broken profiles never cause collateral eviction.
    virtual bool validate_profile(const ProfileSpec& canonical,
                                  const RouterServerConfig& cfg,
                                  std::string& error) const {
        (void)cfg;
        return validate_worker_args(canonical.args, error);
    }

    // Start a worker for `canonical` and wait until its `/health` is ready (or `cancel` / deadline).
    // Returns true with `out` populated on success; false with `error` set on failure/timeout.
    virtual bool start(const ProfileSpec& canonical,
                       const RouterServerConfig& cfg,
                       int timeout_ms,
                       const std::atomic<bool>& cancel,
                       WorkerHandle& out,
                       std::string& error) = 0;

    // Gracefully stop and reap the worker; returns true iff exit/release was confirmed.
    virtual bool stop(WorkerHandle& handle, int grace_ms, std::string& error) = 0;

    // Non-blocking liveness check for an already-started worker.
    virtual bool is_alive(const WorkerHandle& handle) = 0;
};

std::unique_ptr<WorkerSpawner> make_process_worker_spawner();

// Parse `xe-serve router` CLI arguments. Returns 0 on OK, 1 on --help, 2 on error.
int parse_router_args(int argc, char** argv, RouterServerConfig& out, std::string& error);
std::string router_usage();

class RouterServer {
public:
    RouterServer(RouterServerConfig cfg,
                 RouterCatalog initial_catalog,
                 std::unique_ptr<WorkerSpawner> spawner = nullptr);
    ~RouterServer();

    RouterServer(const RouterServer&) = delete;
    RouterServer& operator=(const RouterServer&) = delete;

    // Validate profiles, bind socket, and start accepting requests.
    // If `cfg.port == 0`, call `bound_port()` afterwards.
    bool start(std::string& error);

    // Block until `request_stop()` / `request_stop_signal_safe()` is called (or server exits).
    void wait();

    // Signal shutdown, close listener, drain connections, and reap all workers.
    void request_stop();
    // Async-signal-safe stop trigger for POSIX signal handlers (no mutex/condvar operations).
    void request_stop_signal_safe() noexcept;
    void stop();

    int bound_port() const noexcept { return bound_port_.load(std::memory_order_acquire); }
    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }

private:
    struct WorkerSlot {
        std::string canonical_id;
        ProfileSpec spec;
        WorkerPhase phase = WorkerPhase::Stopped;
        WorkerHandle handle;
        int active_requests = 0;
#if defined(XE_SERVE_REALTIME)
        int realtime_connections = 0;
#endif
        int64_t ready_since_ms = 0;
        int64_t last_used_ms = 0;
        std::string last_error;
        uint64_t catalog_revision = 0;
        uint64_t attempt_epoch = 0;
        bool removed = false;
        bool stale_spec = false;
    };

    void accept_loop();
    void reaper_loop();
    void handle_client(int client_fd, std::string peer_addr);
    void proxy_worker_probe(int client_fd, const std::string& model, const std::string& path);
    void apply_cli_overrides_locked();
    bool validate_catalog_profiles(const RouterCatalog& cat, std::string& err_out) const;
    bool devices_transition_busy_locked(const std::vector<int>& devs, const std::string& self_id) const;

    // Worker lifecycle helpers.
    bool acquire_worker(const std::string& canonical_id,
                        int client_fd,
                        bool allow_lazy_load,
                        int& http_status_out,
                        std::string& error_code_out,
                        std::string& error_msg_out,
                        WorkerHandle& handle_out,
                        uint64_t& revision_out);
    enum class RequestKind { Inference, Realtime, Probe };
    void release_worker(const std::string& canonical_id, RequestKind kind = RequestKind::Inference);
    bool activate_canonical(const std::string& canonical_id, int& http_status_out, std::string& err_out);
    bool should_reap_locked(const WorkerSlot& slot, int64_t now) const;
    bool unload_canonical(const std::string& canonical_id, int& http_status_out, std::string& err_out,
                          uint64_t if_generation = 0, bool automatic = false);
    bool stop_conflicting_workers(const ProfileSpec& target,
                                  int client_fd,
                                  int64_t deadline_ms,
                                  std::string& err_out,
                                  bool& client_cancelled_out);
    void stop_all_workers();
    void preload_configured_profiles();

    // JSON / Prometheus status builders (never trigger worker loads).
    std::string build_health_json() const;
    std::string build_models_json() const;
    std::string build_single_model_json(const std::string& model_id) const;
    std::string build_capabilities_json(const std::string& model_filter) const;
    std::string build_router_status_json() const;
    std::string build_metrics_text() const;

    RouterServerConfig cfg_;
    std::unique_ptr<WorkerSpawner> spawner_;
    RouterResponsesStore responses_;
    int64_t created_epoch_s_ = 0;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    RouterCatalog catalog_;
    std::unordered_map<std::string, WorkerSlot> workers_;
    std::unordered_map<int, std::string> device_transition_owner_;
    int waiting_requests_ = 0;
    uint64_t next_generation_ = 1;
    std::string last_transition_error_;

    std::atomic<uint64_t> requests_total_{0};
    std::atomic<uint64_t> evictions_total_{0};
    std::atomic<uint64_t> worker_starts_total_{0};
    std::atomic<uint64_t> worker_start_failures_total_{0};

    std::atomic<int> listen_fd_{-1};
    std::atomic<int> bound_port_{0};
    std::atomic<bool> stop_flag_{false};
    std::atomic<bool> running_{false};
    std::thread accept_thread_;
    std::thread reaper_thread_;

    std::mutex conn_mu_;
    std::condition_variable conn_cv_;
    int active_connections_ = 0;
};

} // namespace xe2::router
