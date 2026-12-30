// SPDX-License-Identifier: Apache-2.0
#include "muse_batch.hpp"
#include <array>
#include <cassert>
#include <future>
#include <latch>

namespace {
using Model = xe2::MuseGlimmerModel;
using Row = xe2::MuseGlimmerTopKRow;
struct Events {
    // Only the GPU worker advances the window clock. Timing metrics still
    // use steady_clock, but a paused test never consumes a decode window.
    xe2::muse_batch::Clock::time_point now{std::chrono::seconds(10)};
    auto window_now() const noexcept { return now; }
    mutable std::latch cancelled_once{1}, stalled_once{1};
    void cancelled() const noexcept {
        if (!cancelled_once.try_wait()) cancelled_once.count_down();
    }
    void stalled() const noexcept {
        if (!stalled_once.try_wait()) stalled_once.count_down();
    }
    void pending_pushed() const noexcept {}
};
struct Fake {
    std::function<void(const xe2::MuseGlimmerVisionContext*)> on_vision;
    std::function<void()> on_forward;
    std::function<void(Model::Span)> on_prefill;
    std::vector<Model::Span> layout_rows;
    std::vector<int> committed;
    std::vector<std::vector<int>> commit_history;
    std::vector<int> slot_positions = std::vector<int>(32, 0);
    std::vector<int> prefill_starts;
    std::vector<int> prefill_slots;
    int captures = 0, restores = 0, resets = 0;
    int token = 7;
    bool forward_extend = false;
    std::vector<std::vector<int>> forward_script;
    size_t forward_call = 0;
    int chunk_limit() const { return 64; }
    int slot_pos(int slot) const { return slot_positions.at((size_t)slot); }
    bool kv_zc_enabled() const { return false; }
    void zc_release_slot(int) {}
    void reset_slot_kv(int slot) {
        slot_positions.at((size_t)slot) = 0;
        ++resets;
    }
    Model::StagePrefixSnap capture_slot_prefix_snapshot(int slot) {
        ++captures;
        Model::StagePrefixSnap s;
        s.cur_pos = slot_positions.at((size_t)slot);
        s.has_dflash = true;
        s.df_ctx_pos = s.cur_pos;
        s.swa_rings.resize(1);
        s.swa_rings[0].valid_rows = 1;
        s.swa_rings[0].k_ring.assign(8, (uint8_t)slot);
        return s;
    }
    void restore_slot_prefix_snapshot(int slot, const Model::StagePrefixSnap& snap) {
        ++restores;
        slot_positions.at((size_t)slot) = snap.cur_pos;
    }
    Row row() const {
        Row r{};
        r.count = 1;
        r.idx[0] = token;
        return r;
    }
    void prefill_batch(Model::Span part, const std::vector<int>&, int total, std::vector<Row>& out,
                       const xe2::MuseGlimmerVisionContext* vision, bool /*capture_dflash_full*/ = false) {
        prefill_starts.push_back(part.position);
        prefill_slots.push_back(part.slot);
        if (on_vision) on_vision(vision);
        if (on_prefill) on_prefill(part);
        slot_positions.at((size_t)part.slot) = part.position + part.rows;
        if (part.position + part.rows == total) out.assign(1, row());
    }
    void propose_batch(const std::vector<Model::Proposal>& proposals) {
        for (auto& p : proposals) {
            const int k = p.span.rows - 1;
            p.drafts->assign(k, token);
            if (p.ids && p.probs) {
                p.ids->assign(k, {token});
                p.probs->assign(k, {1.0f});
            }
        }
    }
    void layout(const std::vector<Model::Span>& spans) { layout_rows = spans; }
    void forward_topk(const std::vector<int>& tokens, int, void*, bool, std::vector<Row>& out) {
        if (on_forward) on_forward();
        out.clear();
        out.reserve(tokens.size());
        const std::vector<int>* scripted = nullptr;
        if (forward_call < forward_script.size()) scripted = &forward_script[forward_call];
        ++forward_call;
        for (size_t i = 0; i < tokens.size(); ++i) {
            Row r = row();
            if (scripted && i < scripted->size()) r.idx[0] = (*scripted)[i];
            else if (forward_extend) r.idx[0] = tokens[i] + 1;
            out.push_back(r);
        }
    }
    void read_last_logits_row(int, std::vector<float>&) { throw std::logic_error("unexpected full row"); }
    void commit_batch(const std::vector<int>& counts) {
        assert(counts.size() == layout_rows.size());
        for (size_t i = 0; i < counts.size(); ++i) {
            assert(counts[i] >= 0 && counts[i] <= layout_rows[i].rows);
            slot_positions.at((size_t)layout_rows[i].slot) += counts[i];
        }
        committed = counts;
        commit_history.push_back(counts);
    }
};

struct ZcFake : Fake {
    int release_calls = 0;
    bool throw_on_release = false;
    bool kv_zc_enabled() const { return true; }
    void zc_release_slot(int) {
        ++release_calls;
        if (throw_on_release) throw std::runtime_error("injected zc release failure");
    }
};

GenerateRequest request(int n) {
    GenerateRequest req;
    req.prompt_ids = {42};
    req.max_tokens = n;
    return req;
}
bool emit(int token, const xe2::TokenLogprobInfo*) { return token == 7; }

void test_adaptive_draft_ceiling() {
    using namespace xe2::muse_batch;
    assert(adaptive_draft_ceiling() == 7);
    for (auto [value, ceiling] : {std::pair{"11", 11}, {"3", 7}, {"40", 15}}) {
        setenv("XE_MUSE_C1_K", value, 1);
        assert(adaptive_draft_ceiling() == ceiling);
    }
    unsetenv("XE_MUSE_C1_K");
}

void test_decode_window() {
    using namespace std::chrono_literals;
    using xe2::muse_batch::Clock;
    xe2::muse_batch::DecodeWindow window;
    const auto t = Clock::time_point{} + 10s;
    for (bool pressure : {false, true}) {
        window.after_chunk(true, false, pressure, t);
        window.short_ready(65536, 128, t + 10ms);
        assert(window.defer(true, true, t + 4009ms));
        assert(!window.defer(true, true, t + 4010ms));
    }
    window.after_chunk(true, true, true, t);
    window.short_ready(65536, 128, t + 10ms);
    assert(!window.defer(true, true, t + 4s));
    assert(!window.defer(true, false, t));
    window.short_ready(32767, 128, t);
    assert(!window.defer(true, true, t));
    window.short_ready(32768, 128, t);
    assert(window.defer(true, true, t + 3999ms));
    window.short_ready(65536, 8, t + 3999ms);
    assert(!window.defer(true, true, t + 4s));
    window.short_ready(65536, 8, t + 4s);
    assert(!window.defer(true, true, t + 4s));
    assert(!window.defer(true, false, t));
    assert(!window.under_pressure(16383, 128));
    assert(window.under_pressure(16384, 128));
    assert(!window.under_pressure(16384, 512));
    assert(!window.under_pressure(16384, 0));
    window.after_chunk(true, true, false, t - 1s);
    assert(!window.defer(true, true, t));
    window.after_chunk(true, true, true, t);
    assert(window.defer(true, true, t + 3999ms));
    assert(!window.defer(false, true, t + 3999ms));
    window.after_chunk(false, true, true, t + 3999ms);
    assert(!window.defer(true, true, t + 4s));
    window.after_chunk(true, false, true, t + 5s);
    assert(window.defer(true, true, t + 5399ms));
    assert(!window.defer(true, true, t + 5400ms));
    window.after_chunk(true, true, true, t + 6s);
    assert(!window.defer(true, false, t + 6s));
    assert(!window.defer(true, true, t + 6s));
    // The gap follows the chunk time, between 100 ms and 1 s.
    for (auto [chunk, gap] : {std::pair{0, 100}, {600, 600}, {5000, 1000}}) {
        xe2::muse_batch::DecodeWindow w;
        const std::chrono::steady_clock::time_point t{};
        w.after_chunk(true, false, false, t, std::chrono::milliseconds(chunk));
        assert(w.defer(true, true, t + std::chrono::milliseconds(gap - 1)));
        assert(!w.defer(true, true, t + std::chrono::milliseconds(gap)));
    }
}

GenerateRequest image_request(int n) {
    auto req = request(n);
    req.images.resize(2);
    req.prompt_ids.assign(128, 42);
    req.prompt_ids[1] = req.prompt_ids[65] = 77;
    for (auto& im : req.images) im.num_tokens = 1;
    auto v = std::make_shared<xe2::muse_batch::Vision>();
    v->hidden = 1;
    v->align(req, 77);
    v->inputs.resize(2);
    v->encode = [](const auto&) { return std::make_shared<std::vector<uint16_t>>(1, 42); };
    req.muse_vision = std::move(v);
    return req;
}

void test_cancel_vision(bool during_prefill) {
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    Events events;
    Fake model;
    std::latch blocked{1};
    int images = 0, chunks = 0;
    auto r = image_request(8);
    auto pause = [&] {
        blocked.count_down();
        events.cancelled_once.wait();
    };
    r.muse_vision->encode = [&](const auto&) {
        if (++images == 1 && !during_prefill) pause();
        return std::make_shared<std::vector<uint16_t>>(1, 42);
    };
    model.on_vision = [&](auto ctx) {
        if (ctx && ++chunks == 1 && during_prefill) pause();
    };
    r.abort_probe = [&] { return blocked.try_wait(); };
    xe2::muse_batch::run(model, cfg, {}, 3, false, [&](auto submit) {
        assert(submit(r, emit).completion_tokens == 0);
        assert(r.muse_vision->inputs.empty() && r.muse_vision->owners.empty());
        assert(images == (during_prefill ? 2 : 1) && chunks == int(during_prefill));
        assert(submit(request(4), emit).completion_tokens == 4);
        return 0;
    }, events);
}

// A short image response must keep decoding even when all other work is
// prefill. The clock stands still and the next large chunk must resume as
// soon as the short response ends.
void test_short_decoder() {
    Fake model;
    Events events;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 65536;
    std::latch entered(1), ready(1);
    bool started = false, resumed = false;
    int rounds = 0;
    model.on_forward = [&] { ++rounds; };
    model.on_prefill = [&](auto part) {
        if (part.slot == 0 && !part.position) {
            entered.count_down();
            ready.wait();
        } else if (part.slot == 1) {
            started = true;
        } else if (started && !resumed) {
            assert(rounds == 7);
            resumed = true;
        }
    };
    xe2::muse_batch::run(model, cfg, {}, 0, false, [&](auto submit) {
        auto first = std::async(std::launch::async, [&] {
            auto r = request(1);
            r.prompt_ids.assign(33000, 42);
            return submit(r, emit);
        });
        entered.wait();
        auto r = image_request(8);
        r.prompt_ids.resize(32);
        r.images.resize(1);
        r.muse_vision->inputs.resize(1);
        r.muse_vision->context.spans.resize(1);
        bool queued = false;
        r.abort_probe = [&] {
            if (!queued) { queued = true; ready.count_down(); }
            return false;
        };
        assert(submit(r, emit).completion_tokens == 8);
        assert(first.get().completion_tokens == 1);
        return 0;
    }, events);
    assert(started && resumed);
}

void test_scheduler() {
    Fake model;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    auto rc = xe2::muse_batch::run(model, cfg, {}, 3, false, [&](auto submit) {
        for (int n : {1, 2, 4, 5, 6, 20}) {
            auto result = submit(request(n), emit);
            assert(result.finish_reason == "length" && result.completion_tokens == n);
        }
        for (int i = 0; i < 2; ++i) {
            auto req = request(10);
            if (i) req.sampling.max_generation_seconds = 1;
            else req.sampling.repetition_guard = true;
            bool rejected = false;
            try { submit(req, emit); } catch (const std::invalid_argument&) { rejected = true; }
            assert(rejected);
        }
        // Block a client callback until the worker has filled its output queue.
        // Another slot must continue and the stalled slot must resume on drain.
        std::promise<void> blocked, drain;
        auto drained = drain.get_future();
        auto slow = std::async(std::launch::async, [&] {
            bool first = true;
            return submit(request(256), [&](int, auto*) {
                if (first) {
                    first = false;
                    blocked.set_value();
                    drained.wait();
                }
                return true;
            });
        });
        blocked.get_future().wait();
        auto fast = submit(image_request(128), emit);
        assert(fast.completion_tokens == 128);
        drain.set_value();
        auto resumed = slow.get();
        assert(resumed.completion_tokens == 256);
        auto cancelled = submit(request(128), [](int, auto*) { return false; });
        assert(cancelled.completion_tokens == 1 && cancelled.finish_reason == "stop");
        auto reused = submit(request(6), emit);
        assert(reused.completion_tokens == 6);
        return 42;
    });
    assert(rc == 42);
    assert(!model.committed.empty() && model.committed.back() == 0);
    model.token = 9;
    xe2::muse_batch::run(model, cfg, {9}, 0, false, [&](auto submit) {
        auto result = submit(request(9), [](int, auto*) { throw std::logic_error("EOS emitted"); return false; });
        assert(result.completion_tokens == 1 && result.finish_reason == "stop");
        return 0;
    });
}

// Hold the first chunk until a second request has entered the scheduler.
// This makes the queue order deterministic without sleeps or GPU timing.
void test_prefill(bool cancel, bool both_long = false) {
    Fake model;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    std::latch entered(1), queued(1);
    Events events;
    std::vector<int> order;
    model.on_prefill = [&](auto part) {
        if (both_long && part.slot == 1 && order.size() == 3) {
            // The first short answer fits in the initial decode window.
            assert(model.committed == std::vector<int>{0});
        }
        order.push_back(part.slot);
        if (order.size() == 1) {
            entered.count_down();
            queued.wait();
            if (cancel) events.cancelled_once.wait();
        }
    };
    xe2::muse_batch::run(model, cfg, {}, 3, false, [&](auto submit) {
        auto first = std::async(std::launch::async, [&] {
            auto req = request(10);
            req.prompt_ids.assign(192, 42);
            req.abort_probe = [&] {
                if (!entered.try_wait()) return false;
                return cancel;
            };
            return submit(req, emit);
        });
        entered.wait();
        auto req = request(2);
        if (both_long) req.prompt_ids.assign(1152, 42);
        // Signal admission even when the GPU worker cannot pick up the request yet.
        bool signalled{false};
        req.abort_probe = [&] {
            if (!signalled) { queued.count_down(); signalled = true; }
            return false;
        };
        auto second = submit(req, emit);
        auto result = first.get();
        assert(second.completion_tokens == 2);
        assert(result.completion_tokens == (cancel ? 0 : 10));
        return 0;
    }, events);
    if (cancel) assert((order == std::vector<int>{0, 1}));
    else if (both_long) {
        std::vector<int> expected(3, 0);
        expected.insert(expected.end(), 18, 1);
        assert(order == expected);
    }
    else assert((order == std::vector<int>{0, 1, 0, 0}));
}

enum class PriorityCase { LongTail, TwoShort, WindowExpiry };

// Slot 0 decodes while other slots compete for prefill. Hold its first
// and last chunks to control admission without relying on thread timing.
void test_priority(PriorityCase scenario) {
    const bool short_arrivals = scenario != PriorityCase::LongTail;
    using namespace std::chrono_literals;
    Fake model;
    Events events;
    HttpServerConfig cfg;
    cfg.max_concurrent = 4;
    cfg.max_seq = 4096;
    std::latch entered(1), ready(1), last_chunk(1), shorts_ready(1);
    std::vector<int> order;
    int rounds = 0;
    model.on_forward = [&] {
        ++rounds;
        if (!short_arrivals) events.now += 100ms;
        if (scenario == PriorityCase::WindowExpiry && rounds == 1) events.now += 4s;
    };
    model.on_prefill = [&](auto part) {
        order.push_back(part.slot);
        if (part.slot == 0 && !part.position) {
            entered.count_down();
            ready.wait();
        } else if (part.slot == 0 && short_arrivals) {
            last_chunk.count_down();
            shorts_ready.wait();
        }
        // Both short prompts must start before the long decoder finishes.
        if (scenario == PriorityCase::TwoShort && part.slot >= 2) assert(rounds < 2);
    };
    xe2::muse_batch::run(model, cfg, {}, 0, false, [&](auto submit) {
        auto launch = [&](int rows, int tokens, std::latch* queued) {
            return std::async(std::launch::async, [&, rows, tokens, queued] {
                auto req = request(tokens);
                req.prompt_ids.assign(rows, 42);
                bool signalled = false;
                req.abort_probe = [&] {
                    if (queued && !signalled) {
                        signalled = true;
                        queued->count_down();
                    }
                    return false;
                };
                return submit(req, emit);
            });
        };
        auto active = launch(128, 10, nullptr);
        entered.wait();
        std::latch one(1), two(1), three(1);
        auto first = launch(short_arrivals ? 1152 : 128, 1, &one);
        one.wait();
        if (short_arrivals) {
            ready.count_down();
            last_chunk.wait();
        }
        auto second = launch(short_arrivals ? 64 : 192, 1, &two);
        two.wait();
        if (short_arrivals) {
            auto third = launch(1, 1, &three);
            three.wait();
            shorts_ready.count_down();
            third.get();
        } else {
            ready.count_down();
        }
        second.get();
        first.get();
        active.get();
        return 0;
    }, events);
    assert(order.size() >= 4);
    if (scenario == PriorityCase::LongTail) {
        // Slot 1 has one 64-row chunk left. It must not bypass slot 2.
        assert(order[2] == 1 && order[3] == 2);
    } else if (scenario == PriorityCase::TwoShort) {
        assert(order[2] == 2 && order[3] == 3);
    } else {
        // At expiry the waiting long prompt wins over the second arrival.
        assert(order[2] == 2 && order[3] == 1);
    }
}

// A prompt of a few chunks takes turns with a much longer one instead of waiting for its end.
void test_medium_prompt_takes_turns() {
    Fake model;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    std::latch entered(1), queued(1);
    std::vector<int> order;
    model.on_prefill = [&](auto part) {
        order.push_back(part.slot);
        if (order.size() == 1) { entered.count_down(); queued.wait(); }
    };
    xe2::muse_batch::run(model, cfg, {}, 0, false, [&](auto submit) {
        auto first = std::async(std::launch::async, [&] {
            auto req = request(1);
            req.prompt_ids.assign(1280, 42);
            return submit(req, emit);
        });
        entered.wait();
        auto req = request(1);
        req.prompt_ids.assign(192, 42);
        bool signalled = false;
        req.abort_probe = [&] {
            if (!signalled) { queued.count_down(); signalled = true; }
            return false;
        };
        assert(submit(req, emit).completion_tokens == 1);
        assert(first.get().completion_tokens == 1);
        return 0;
    });
    std::vector<int> expected{0, 1, 0, 1, 0, 1};
    expected.resize(23, 0);
    assert(order == expected);
}

// A new prompt replaces a tiny cached conversation first, then the one that was idle longest, whatever its length.
void test_slot_replacement_order() {
    Fake m;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 131072;
    xe2::muse_batch::PrefixCacheOptions pc;
    pc.enabled = true;
    pc.total_budget_bytes = 4096;
    xe2::muse_batch::run(m, cfg, {}, 0, false, [&](auto submit) {
        auto turn = [&](int rows, int token) {
            auto r = request(1);
            r.prompt_ids.assign(rows, token);
            return submit(r, emit).cached_tokens;
        };
        assert(turn(32768, 10) == 0); // idle longest, but the larger one
        assert(turn(4096, 20) == 0);
        assert(turn(8192, 30) == 0);    // replaces the 32K conversation
        assert(turn(4097, 20) == 4096); // still cached
        assert(turn(2, 40) == 0);       // replaces the 8K conversation
        assert(turn(16384, 50) == 0);   // replaces the tiny one
        assert(turn(4098, 20) == 4097);
        return 0;
    }, xe2::muse_batch::NoEvents{}, pc);
}

// The sole consumer cannot drain until the worker has checked the wait
// predicate under the queue mutex. No new request can wake it incidentally.
void test_idle_wakeup() {
    Fake model;
    Events events;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    std::latch consuming(1);
    model.on_forward = [&] { consuming.wait(); };
    xe2::muse_batch::run(model, cfg, {}, 3, false, [&](auto submit) {
        int seen = 0;
        auto result = submit(request(128), [&](int, auto*) {
            if (++seen == 1) {
                consuming.count_down();
                events.stalled_once.wait();
            }
            return true;
        });
        assert(seen == 128 && result.completion_tokens == 128);
        return 0;
    }, events);
}

void test_spec_partial_wrong_and_terminal_eos() {
    Fake model;
    model.token = 8;
    model.forward_script = {{8, 10, 10}, {9, 9, 9}};
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    xe2::muse_batch::PrefixCacheOptions pc;
    pc.enabled = true;
    pc.total_budget_bytes = 0;
    xe2::muse_batch::run(model, cfg, {9}, 2, false, [&](auto submit) {
        std::vector<int> emitted;
        auto st = submit(request(10), [&](int t, auto*) {
            if (t >= 0) emitted.push_back(t);
            return true;
        });
        assert(st.completion_tokens == 4 && st.finish_reason == "stop");
        assert(st.spec_rounds == 2 && st.spec_drafted == 4 && st.spec_accepted == 1);

        // Only the first speculative round was committed before the terminal EOS step.
        // The committed prefix is prompt + exactly the first two emitted tokens, so a
        // follow-up extending that prefix must hit the live cache at that length.
        assert(emitted.size() >= 2);
        GenerateRequest ext;
        ext.prompt_ids = {42, emitted[0], emitted[1], 31};
        ext.max_tokens = 1;
        auto st_ext = submit(ext, [](int, auto*) { return true; });
        assert(st_ext.cached_tokens == 3 && st_ext.prefix_result == PrefixCacheResult::Live);
        return 0;
    }, xe2::muse_batch::NoEvents{}, pc);
    assert(model.commit_history.size() >= 2);
    assert((model.commit_history[0] == std::vector<int>{2}));
    assert((model.commit_history[1] == std::vector<int>{0}));
}

void run_committed_prefix_scenario(int probe_token, int expected_cached, PrefixCacheResult expected) {
    Fake model;
    model.forward_extend = true;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    xe2::muse_batch::PrefixCacheOptions pc;
    pc.enabled = true;
    pc.total_budget_bytes = 0;
    xe2::muse_batch::run(model, cfg, {}, 0, false, [&](auto submit) {
        GenerateRequest first;
        first.prompt_ids.assign(16, 10);
        first.max_tokens = 3;
        auto st0 = submit(first, [](int, auto*) { return true; });
        assert(st0.completion_tokens == 3);

        // History is prompt + [7,8,9]. A probe of P+7+31 matches exactly the seventeen
        // committed tokens P+7 before the divergence; P+8+31 diverges immediately.
        GenerateRequest probe;
        probe.prompt_ids.assign(16, 10);
        probe.prompt_ids.push_back(probe_token);
        probe.prompt_ids.push_back(31);
        probe.max_tokens = 3;
        auto st = submit(probe, [](int, auto*) { return true; });
        assert(st.cached_tokens == expected_cached && st.prefix_result == expected);
        return 0;
    }, xe2::muse_batch::NoEvents{}, pc);
}

void test_committed_tokens_live_prefix() {
    run_committed_prefix_scenario(7, 17, PrefixCacheResult::Live);
    run_committed_prefix_scenario(8, 0, PrefixCacheResult::Miss);
}

void test_disconnect_during_decode() {
    Fake model;
    Events events;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    std::latch verifying(1);
    int rounds = 0;
    model.on_forward = [&] {
        if (++rounds == 2) {
            verifying.count_down();
            events.cancelled_once.wait();
        }
    };
    xe2::muse_batch::run(model, cfg, {}, 3, false, [&](auto submit) {
        int seen = 0;
        auto result = submit(request(128), [&](int, auto*) {
            if (++seen == 1) return true;
            verifying.wait();
            return false;
        });
        assert(result.completion_tokens == 2 && result.finish_reason == "stop");
        return 0;
    }, events);
    // Inspect after worker join, before any other job can overwrite the count.
    assert(rounds == 2 && model.committed == std::vector<int>{0});
}

struct QueuedEvents {
    mutable std::latch pushes{2};
    auto window_now() const noexcept { return xe2::muse_batch::Clock::now(); }
    void cancelled() const noexcept {}
    void stalled() const noexcept {}
    void pending_pushed() const noexcept {
        if (!pushes.try_wait()) pushes.count_down();
    }
};

void test_zc_release_failure_fails_all(bool use_abort_probe) {
    ZcFake model;
    model.throw_on_release = true;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    std::latch entered(1), open_prefill(1);
    model.on_prefill = [&](auto) {
        entered.count_down();
        open_prefill.wait();
    };
    std::string active_err, peer_err;
    const auto begin = std::chrono::steady_clock::now();
    QueuedEvents events;
    xe2::muse_batch::run(model, cfg, {}, 0, false, [&](auto submit) {
        auto client = [&](int tokens, bool probe) {
            try {
                auto req = request(tokens);
                if (probe) req.abort_probe = [] { return false; };
                (void)submit(req, emit);
                return std::string("unexpected success");
            } catch (const std::runtime_error& e) {
                return std::string(e.what());
            }
        };
        auto active = std::async(std::launch::async, client, 1, false);
        entered.wait();
        // The peer is deterministically inside the pending queue before the active job
        // can reach its throwing completion: the events hook fires after pending.push_back.
        auto peer = std::async(std::launch::async, client, 4, use_abort_probe);
        events.pushes.wait();
        open_prefill.count_down();
        assert(active.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
        assert(peer.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
        active_err = active.get();
        peer_err = peer.get();
        return 0;
    }, events);
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - begin).count();
    assert(active_err == "injected zc release failure");
    assert(peer_err == "injected zc release failure");
    assert(model.release_calls == 1);
    assert(elapsed_ms < 3000.0);
}

void test_failed_worker(bool vision) {
    Fake model;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    std::latch entered(1), release(1), queued(16);
    auto fail = [&](auto) -> xe2::Qwen4ImageCache::Embeddings {
        entered.count_down();
        release.wait();
        throw std::runtime_error("injected device failure");
    };
    if (!vision) model.on_prefill = fail;
    xe2::muse_batch::run(model, cfg, {}, 0, false, [&](auto submit) {
        auto client = [&](bool wait) {
            auto req = vision && !wait ? image_request(10) : request(10);
            if (req.muse_vision) req.muse_vision->encode = fail;
            bool signalled = false;
            req.abort_probe = [&] {
                if (wait && !signalled) { queued.count_down(); signalled = true; }
                return false;
            };
            try { submit(req, emit); }
            catch (const std::runtime_error& e) { return std::string(e.what()); }
            return std::string("unexpected success");
        };
        auto active = std::async(std::launch::async, client, false);
        entered.wait();
        std::vector<std::future<std::string>> waiting;
        for (int i = 0; i < 16; ++i) waiting.push_back(std::async(std::launch::async, client, true));
        queued.wait();
        auto overflow = client(false);
        release.count_down();
        assert(overflow == "scheduler unavailable");
        auto failure = active.get();
        assert(failure == "injected device failure");
        for (auto& f : waiting) {
            auto message = f.get();
            assert(message == failure);
        }
        auto rejected = client(false);
        assert(rejected == "scheduler unavailable");
        return 0;
    });
}
// The encoder's buffers do not fit: that request fails, a request that is already decoding
// and later ones (text and image) keep their exact tokens.
void test_vision_vram_budget() {
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    auto tokens_of = [](auto& submit, const GenerateRequest& req) {
        std::vector<int> out;
        submit(req, [&](int token, auto*) { out.push_back(token); return true; });
        return out;
    };
    std::vector<int> want_text, want_image;
    {
        Fake model;
        xe2::muse_batch::run(model, cfg, {}, 3, false, [&](auto submit) {
            want_text = tokens_of(submit, request(200));
            want_image = tokens_of(submit, image_request(8));
            return 0;
        });
    }
    assert(want_text.size() == 200 && want_image.size() == 8);
    for (int fail_at : {1, 2}) { // before any prompt row, and with the prompt partly in the slot
        Fake model;
        std::latch decoding(1), failed(1);
        xe2::muse_batch::run(model, cfg, {}, 3, false, [&](auto submit) {
            auto peer = std::async(std::launch::async, [&] {
                std::vector<int> out;
                submit(request(200), [&](int token, auto*) {
                    out.push_back(token);
                    if (out.size() == 1) {
                        decoding.count_down();
                        failed.wait(); // still active when the image request fails
                    }
                    return true;
                });
                return out;
            });
            decoding.wait();
            auto req = image_request(8);
            int images = 0;
            req.muse_vision->encode = [&](const auto&) -> xe2::Qwen4ImageCache::Embeddings {
                if (++images == fail_at) throw xe2::VramBudgetError("VRAM budget exceeded");
                return std::make_shared<std::vector<uint16_t>>(1, 42);
            };
            std::string error;
            try { submit(req, emit); }
            catch (const std::runtime_error& e) { error = e.what(); }
            failed.count_down();
            assert(error == "VRAM budget exceeded" && images == fail_at);
            assert(peer.get() == want_text);
            assert(tokens_of(submit, request(200)) == want_text);
            assert(tokens_of(submit, image_request(8)) == want_image);
            return 0;
        });
    }
}

void test_vision() {
    using namespace xe2::muse_batch;
    GenerateRequest r = request(12);
    r.prompt_ids.assign(134, 42);
    r.images.resize(2);
    for (int i : {63, 127}) r.prompt_ids[i] = r.prompt_ids[i + 1] = 77;
    for (auto& im : r.images) im.num_tokens = 2;
    for (int i : {0, 63, 127}) {
        auto bad = r;
        bad.prompt_ids[i] = i ? 42 : 77;
        bool rejected = false;
        try { Vision{}.align(bad, 77); }
        catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }
    auto cached = image_request(8);
    auto& hit = *cached.muse_vision;
    hit.encode = {};
    hit.inputs[0].cached = std::make_shared<std::vector<uint16_t>>(1, 21);
    hit.attach_cached();
    assert(hit.pending() && hit.context.spans[0].embeds_bf16[0] == 21);
    hit.inputs[1].cached = std::make_shared<std::vector<uint16_t>>(2, 22);
    bool invalid = false;
    try { hit.attach_cached(); }
    catch (const std::runtime_error&) { invalid = true; }
    assert(invalid);
    hit.inputs[1].cached = std::make_shared<std::vector<uint16_t>>(1, 22);
    hit.attach_cached();
    assert(!hit.pending() && hit.context.spans[1].embeds_bf16[0] == 22);
    auto budget = std::make_shared<VisionBudget>();
    for (int i = 0; i < 4; ++i) assert(budget->permits.try_acquire());
    assert(!budget->permits.try_acquire());
    int starts = 0, calls = 0, chunks = 0;
    r.on_start = [&] { ++starts; };
    auto& v = r.muse_vision = std::make_shared<Vision>();
    v->budget = budget;
    v->align(r, 77);
    v->hidden = 3;
    v->inputs.resize(2);
    xe2::Qwen4ImageCache cache(12);
    v->encode = [&](const auto&) {
        xe2::Sha256Digest digest{};
        digest[0] = ++calls;
        auto out = std::make_shared<std::vector<uint16_t>>(6, calls);
        cache.remember(digest, out);
        return cache.recheck(digest);
    };
    Fake model;
    model.on_vision = [&](const auto* ctx) {
        if (!ctx) return;
        ++chunks;
        assert(ctx->spans.size() == 2 && cache.stats().evictions == 1);
        for (int i : {0, 1}) {
            const auto& span = ctx->spans[i];
            assert(span.prompt_pos == 63 + i * 64 && span.num_tokens == 2);
            assert(span.embeds_bf16[5] == i + 1);
        }
    };
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    xe2::muse_batch::run(model, cfg, {}, 3, false, [&](auto submit) {
        auto result = submit(r, emit);
        assert(result.completion_tokens == 12 && result.prefill_tokens == 134);
        assert(starts == 1 && calls == 2 && chunks == 3);
        assert(!v->budget && v->owners.empty() && budget->permits.try_acquire());
        assert(!budget->permits.try_acquire());
        assert(submit(request(4), emit).completion_tokens == 4 && chunks == 3);
        return 0;
    });
}

void test_deferred_vision_history() {
    using namespace xe2::muse_batch;
    Fake model;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 16384;
    PrefixCacheOptions pc;
    pc.enabled = true;
    pc.total_budget_bytes = 1 << 20;
    struct Encoder {
        std::vector<int> prepared, encoded;
        std::weak_ptr<const std::vector<uint16_t>> previous;
        int image_token_id() const { return 77; }
        int out_hidden_size() const { return 1; }
        xe2::MusePreparedImage prepare_image(const uint8_t* bytes, size_t len) {
            assert(previous.expired() && len == 1);
            const auto tag = bytes[0];
            prepared.push_back(tag);
            if (tag == 5) throw std::runtime_error("invalid deferred image");
            xe2::MusePreparedImage image;
            image.digest = xe2::sha256_bytes({bytes, len});
            image.num_tokens = tag <= 2 ? 4096 : 1;
            image.grid_h = image.grid_w = tag <= 2 ? 128 : 2;
            image.patches.push_back(tag);
            return image;
        }
        xe2::Qwen4ImageCache::Embeddings encode_prepared(const xe2::MusePreparedImage& image) {
            auto tag = image.patches.at(0);
            encoded.push_back(tag);
            auto data = std::make_shared<std::vector<uint16_t>>(image.num_tokens, tag);
            previous = data;
            return data;
        }
    } encoder;
    auto& prepared = encoder.prepared;
    auto& encoded = encoder.encoded;
    auto& previous = encoder.previous;
    auto budget = std::make_shared<VisionBudget>();
    auto history = [&](int count, uint8_t last = 0) {
        auto req = request(1);
        // 4096 + 4096 + 1 image tokens, with a text-only chunk before the
        // first patch and room to retire one image before the next arrives.
        for (int i = 1; i <= count; ++i) {
            auto& im = req.images.emplace_back();
            im.grid_h = im.grid_w = i <= 2 ? 128 : 2;
            im.num_tokens = i <= 2 ? 4096 : 1;
            im.bytes.push_back((i == count && last) ? last : uint8_t(i));
            req.prompt_ids.insert(req.prompt_ids.end(), 64, 42);
            req.prompt_ids.insert(req.prompt_ids.end(), im.num_tokens, 77);
            req.prompt_ids.push_back(42);
        }
        assert(prepare_vision(req, encoder, budget));
        assert(req.muse_vision->image_tags.size() == size_t(count));
        return req;
    };
    {
        auto eager = history(2);
        assert((prepared == std::vector<int>{1, 2}) && eager.muse_vision->deferred.empty());
        prepared.clear();
        auto a = history(3), b = history(3, 6);
        assert(prepared.empty() && a.muse_vision->deferred.size() == 3);
        // RAM prefix reuse must stop at a replacement image of identical size.
        const int boundary = a.muse_vision->image_tags.back().prompt_pos;
        assert(xe2::muse_prefix_lcp(a.prompt_ids, a.muse_vision->image_tags,
                                  b.prompt_ids, b.muse_vision->image_tags, int(a.prompt_ids.size())) == boundary);
        a.muse_vision->skip_before(boundary);
        assert(a.muse_vision->deferred[0].empty() && a.muse_vision->deferred[1].empty());
        assert(!a.muse_vision->needs_image(boundary) && a.muse_vision->needs_image(boundary + 1));
    }
    model.on_vision = [&](const auto* ctx) {
        if (!ctx) return;
        const int start = model.prefill_starts.back();
        if (start == 0) assert(prepared.empty());
        for (size_t i = 0; i < ctx->spans.size(); ++i) {
            const auto& span = ctx->spans[i];
            const bool overlaps = span.prompt_pos < start + model.chunk_limit() &&
                                  span.prompt_pos + span.num_tokens > start;
            assert((span.embeds_bf16 != nullptr) == overlaps);
            if (overlaps) assert(span.embeds_bf16[span.num_tokens - 1] == i + 1);
        }
    };
    run(model, cfg, {}, 0, false, [&](auto submit) {
        auto cold = history(3);
        auto first = submit(cold, emit);
        assert(first.cached_tokens == 0 && first.prefill_tokens == (int)cold.prompt_ids.size());
        assert((prepared == std::vector<int>{1, 2, 3}) && encoded == prepared);
        assert(previous.expired() && cold.muse_vision->deferred.empty());

        prepared.clear();
        encoded.clear();
        auto warm = history(4);
        auto next = submit(warm, emit);
        assert(next.cached_tokens == (int)cold.prompt_ids.size());
        assert(prepared == std::vector<int>{4} && encoded == prepared);
        assert(previous.expired() && warm.muse_vision->deferred.empty());

        prepared.clear();
        encoded.clear();
        auto bad = history(5);
        std::string error;
        try { submit(bad, emit); }
        catch (const std::exception& e) { error = e.what(); }
        assert(error.find("invalid deferred image") != std::string::npos);
        assert(prepared == std::vector<int>{5} && encoded.empty());
        assert(bad.muse_vision->deferred.empty() && bad.muse_vision->owners.empty());
        // A CPU decode failure must not stop the shared worker.
        assert(submit(request(4), emit).completion_tokens == 4);
        return 0;
    }, NoEvents{}, pc);
}

void test_high_concurrency_slots() {
    // 1. Validate fail-closed bounds (>32 slots, K>15, explicit budget >64 rows, adaptive with K=0).
    for (auto [n_slots, k, adaptive] : std::vector<std::tuple<int, int, bool>>{
             {1, 0, false}, {33, 0, false}, {4, 16, false}, {16, 4, false}, {32, 2, false}, {8, 0, true}}) {
        Fake model;
        HttpServerConfig cfg;
        cfg.max_concurrent = n_slots;
        cfg.max_seq = 4096;
        bool rejected = false;
        try {
            xe2::muse_batch::run(model, cfg, {}, k, adaptive, [](auto) { return 0; });
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        assert(rejected);
    }

    // 2. Adaptive DFlash depth for active=5..32: single-wave M<=16 budget (5->2, 6..8->1, 9+->0 by default).
    {
        using xe2::muse_batch::Job;
        GenerateRequest req = request(128);
        Job j(req, 7);
        assert(j.depth(5, 7, true) == 2);
        assert(j.depth(6, 7, true) == 1);
        assert(j.depth(7, 7, true) == 1);
        assert(j.depth(8, 7, true) == 1);
        assert(j.depth(9, 7, true) == 0);
        assert(j.depth(16, 7, true) == 0);
        assert(j.depth(32, 7, true) == 0);
        assert(j.depth(16, 3, false) == 3);
        assert(j.depth(32, 1, false) == 1);
        assert(j.depth(32, 0, false) == 0);
    }

    // 3. Run 16 concurrent clients with adaptive DFlash (K=7): verifies multi-slot scheduling,
    //    step-down past 6 active decoders, and slot-ID coverage across 0..15.
    {
        Fake model;
        std::atomic<int> max_batch{0};
        std::atomic<uint32_t> slot_mask{0};
        model.on_forward = [&] {
            int sz = (int)model.layout_rows.size();
            int prev = max_batch.load();
            while (sz > prev && !max_batch.compare_exchange_weak(prev, sz)) {}
            for (const auto& sp : model.layout_rows) slot_mask.fetch_or(1u << sp.slot);
        };
        // Batch overlap must not depend on submission timing: hold the first prefill until
        // every client sits in the pending queue, so admissions cannot lag a fast decoder.
        std::latch prefill_entered(1), all_queued(1);
        std::atomic<int> pushes{0};
        model.on_prefill = [&](auto) {
            if (!prefill_entered.try_wait()) {
                prefill_entered.count_down();
                all_queued.wait();
            }
        };
        struct HeldEvents {
            std::atomic<int>* pushes;
            std::latch* all_queued;
            int total;
            auto window_now() const noexcept { return xe2::muse_batch::Clock::now(); }
            void cancelled() const noexcept {}
            void stalled() const noexcept {}
            void pending_pushed() const noexcept {
                if (pushes->fetch_add(1, std::memory_order_relaxed) + 1 >= total)
                    if (!all_queued->try_wait()) all_queued->count_down();
            }
        } events{&pushes, &all_queued, 16};
        HttpServerConfig cfg;
        cfg.max_concurrent = 16;
        cfg.max_seq = 4096;
        xe2::muse_batch::run(model, cfg, {}, 7, true, [&](auto submit) {
            std::vector<std::future<GenerateStats>> futs;
            for (int i = 0; i < 16; ++i) {
                futs.push_back(std::async(std::launch::async, [&submit] {
                    return submit(request(12), emit);
                }));
            }
            for (auto& f : futs) {
                auto st = f.get();
                assert(st.completion_tokens == 12 && st.finish_reason == "length");
            }
            return 0;
        }, events);
        assert(max_batch.load() >= 2);
        assert(slot_mask.load() != 0);
    }

    // 4. Run 32 concurrent clients target-only (K=0) to confirm 32-slot bitmask/indexing & queue depth >= 64.
    {
        Fake model;
        HttpServerConfig cfg;
        cfg.max_concurrent = 32;
        cfg.max_seq = 4096;
        xe2::muse_batch::run(model, cfg, {}, 0, false, [&](auto submit) {
            std::vector<std::future<GenerateStats>> futs;
            for (int i = 0; i < 32; ++i) {
                futs.push_back(std::async(std::launch::async, [&submit] {
                    return submit(request(6), emit);
                }));
            }
            for (auto& f : futs) {
                auto st = f.get();
                assert(st.completion_tokens == 6 && st.finish_reason == "length");
            }
            return 0;
        });
    }
}
// Keep the clock fixed and queue both follow-ups before the next scheduling
// decision. Only real prefill work should keep the second decoder waiting.
void test_cached_admission(int suffix) {
    Fake m;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 131072;
    xe2::muse_batch::PrefixCacheOptions pc;
    pc.enabled = true;
    pc.total_budget_bytes = 4096;
    struct AdmissionEvents : Events {
        mutable std::latch submissions{4};
        void pending_pushed() const noexcept { submissions.count_down(); }
    } events;
    std::latch first(1);
    xe2::muse_batch::run(m, cfg, {}, 0, false, [&](auto submit) {
        auto a = request(1), b = request(1);
        a.prompt_ids.assign(32768, 10);
        b.prompt_ids.assign(32768, 20);
        for (auto *r : {&a, &b}) {
            auto initial = submit(*r, emit);
            assert(initial.prefill_tokens == 32768 && !initial.cached_tokens);
            r->prompt_ids.insert(r->prompt_ids.end(), suffix, 30);
            r->max_tokens = 8;
        }
        m.on_prefill = [&](auto) {
            if (!first.try_wait()) {
                first.count_down();
                events.submissions.wait();
            }
        };
        auto x = std::async(std::launch::async, [&] { return submit(a, emit); });
        first.wait();
        auto y = submit(b, emit);
        auto z = x.get();
        for (auto *r : {&y, &z}) {
            assert(r->cached_tokens == 32768 && r->prefill_tokens == suffix);
            assert(r->completion_tokens == 8);
        }
        return 0;
    }, events, pc);
    bool joint = false;
    for (const auto &row : m.commit_history) joint |= row.size() == 2;
    assert(joint == (suffix <= m.chunk_limit()));
}
void test_vision_prefix_cache() {
    auto make_keyed_image_req = [](const std::vector<int>& prompt, const std::vector<int>& patch_positions,
                                   const std::vector<uint8_t>& digest_tags, int max_toks,
                                   std::vector<int>& encoded_tags) {
        GenerateRequest req;
        req.prompt_ids = prompt;
        req.max_tokens = max_toks;
        req.images.resize(patch_positions.size());
        for (size_t i = 0; i < patch_positions.size(); ++i) {
            req.prompt_ids[(size_t)patch_positions[i]] = 77;
            req.images[i].num_tokens = 1;
        }
        auto v = std::make_shared<xe2::muse_batch::Vision>();
        v->hidden = 1;
        v->align(req, 77);
        v->inputs.resize(patch_positions.size());
        for (size_t i = 0; i < patch_positions.size(); ++i) {
            v->inputs[i].num_tokens = 1;
            v->inputs[i].digest.fill(digest_tags[i]);
        }
        v->build_cache_key(req.prompt_ids);
        v->encode = [&encoded_tags](const xe2::MusePreparedImage& im) {
            encoded_tags.push_back((int)im.digest[0]);
            return std::make_shared<std::vector<uint16_t>>(1, (uint16_t)im.digest[0]);
        };
        req.muse_vision = std::move(v);
        return req;
    };

    Fake m;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    xe2::muse_batch::PrefixCacheOptions pc;
    pc.enabled = true;
    pc.total_budget_bytes = 4096;
    pc.think_open_id = 99;

    std::vector<int> encoded;
    xe2::muse_batch::run(m, cfg, {}, 0, false, [&](auto submit) {
        // Turn 1 (Conv A on slot 0): Image A at pos 4, ends with <think>=99 at pos 15.
        std::vector<int> p1(16, 10);
        p1.back() = 99;
        auto r1 = make_keyed_image_req(p1, {4}, {0xA1}, 2, encoded);
        auto st1 = submit(r1, emit);
        assert(st1.cached_tokens == 0 && st1.prefill_tokens == 16);
        assert(encoded.size() == 1 && encoded[0] == 0xA1);
        assert(m.prefill_slots.back() == 0 && m.captures >= 1);

        // Turn 2 (Conv A strips trailing <think> -> snapshot restore at pos 15, skips Image A!).
        encoded.clear();
        std::vector<int> p2(15, 10);
        p2.push_back(30);
        p2.push_back(31);
        auto r2 = make_keyed_image_req(p2, {4}, {0xA1}, 1, encoded);
        auto st2 = submit(r2, emit);
        assert(st2.cached_tokens == 15 && st2.prefill_tokens == 2);
        assert(encoded.empty()); // Image A was completely skipped!
        assert(m.restores >= 1 && m.prefill_slots.back() == 0);

        // Turn 3 (Conv A live extension + brand-new Image C at pos 18 -> skips Image A, encodes ONLY Image C!).
        encoded.clear();
        const int prev_restores = m.restores;
        std::vector<int> p3 = p2;
        p3.push_back(32);
        p3.push_back(77); // Image C at pos 18
        p3.push_back(33);
        auto r3 = make_keyed_image_req(p3, {4, 18}, {0xA1, 0xC3}, 1, encoded);
        auto st3 = submit(r3, emit);
        assert(st3.cached_tokens == (int)p2.size() && st3.prefill_tokens == 3);
        assert(encoded.size() == 1 && encoded[0] == 0xC3); // Only Image C encoded!
        assert(m.restores == prev_restores && m.prefill_slots.back() == 0);

        // Turn 4 (Different Image B at the exact same pos 4 & identical prompt_ids -> MUST NOT hit Conv A!).
        encoded.clear();
        auto r4 = make_keyed_image_req(p2, {4}, {0xB2}, 1, encoded);
        auto st4 = submit(r4, emit);
        assert(st4.cached_tokens == 0 && st4.prefill_tokens == (int)p2.size());
        assert(encoded.size() == 1 && encoded[0] == 0xB2);
        assert(m.prefill_slots.back() == 1); // Lands on empty slot 1, leaving Conv A on slot 0 intact!

        // Turn 5 (Conv A continues again on slot 0 -> still hits live VRAM with 0 encodes!).
        encoded.clear();
        std::vector<int> p5 = p3;
        p5.push_back(34);
        auto r5 = make_keyed_image_req(p5, {4, 18}, {0xA1, 0xC3}, 1, encoded);
        auto st5 = submit(r5, emit);
        assert(st5.cached_tokens == (int)p3.size() && st5.prefill_tokens == 1);
        assert(encoded.empty() && m.prefill_slots.back() == 0);
        return 0;
    }, xe2::muse_batch::NoEvents{}, pc);
}

// By default plan_prefill aligns only on LineageBreakpoints so cold prefill never
// slices short turns into 16-token decode chunks and live KV hits after >128-token
// assistant replies are preserved. Opt-in strict_replay replays short turns in
// 16-token chunks and rejects mid-bulk-reply resume via can_resume().
void test_replay_assistant_history() {
    using xe2::muse_batch::plan_prefill;
    using Cache = xe2::LineagePrefixCache<int>;
    std::vector<int> ids(1335, 11);
    for (int p : {100, 171, 1330}) {
        ids[p] = 99;
        ids[p + 1] = 42;
    }
    ids[180] = 99;
    ids[181] = 12; // user

    // Default mode: only LineageBreakpoints, no 16-token cold slicing.
    auto def_plan = plan_prefill(ids, 1027, 99, 42);
    assert((def_plan.ends == std::vector<int>{1027, 1330}));
    assert(def_plan.can_resume(144) && def_plan.can_resume(177));
    assert(def_plan.next_checkpoint(0) == 1027 && def_plan.next_checkpoint(1027) == 1330);
    assert(def_plan.checkpoint(1027) && def_plan.checkpoint(1330));
    assert(!def_plan.checkpoint(100) && !def_plan.checkpoint(180));
    assert(def_plan.bp.capture_prompt_end);
    assert(plan_prefill(ids, 0, -1, -1).ends.empty());

    // Strict diagnostic replay: short turn replays in 16-token chunks.
    auto plan = plan_prefill(ids, 1027, 99, 42, /*strict_replay=*/true);
    assert((plan.ends == std::vector<int>{100, 116, 132, 148, 164, 180, 1027, 1330}));
    assert(plan.can_resume(144) && plan.can_resume(177));
    assert(plan.next_checkpoint(0) == 1027 && plan.next_checkpoint(1027) == 1330);
    assert(!plan.checkpoint(100) && !plan.checkpoint(180));
    assert(plan.bp.capture_prompt_end);

    // Long forced-tool header. The last segment still produces logits.
    ids.resize(1371, 11);
    plan = plan_prefill(ids, 0, 99, 42, /*strict_replay=*/true);
    assert(plan.ends.back() == 1362);
    ids.back() = 99;
    assert(plan_prefill(ids, 0, 99, 42, /*strict_replay=*/true).ends.back() == 1370);

    // A long (>128-token) generated answer:
    // - Default mode MUST keep the live KV hit at 395 (no Turn 2+ regression).
    // - Strict diagnostic mode rejects mid-turn resume and restores ancestor 100.
    ids[180] = 11;
    ids[400] = 99;
    ids[401] = 12;
    ids.resize(1335);
    auto prefix = [&](int n) { return std::vector<int>(ids.begin(), ids.begin() + n); };

    def_plan = plan_prefill(ids, 0, 99, 42);
    assert((def_plan.ends == std::vector<int>{1330}));
    assert(def_plan.can_resume(100) && def_plan.can_resume(395) && def_plan.can_resume(1330));
    {
        Cache live_cache;
        assert(live_cache.record_checkpoint(prefix(100), true, 4, 100));
        live_cache.set_live(prefix(395), true);
        int snap = -1;
        auto hit = live_cache.match_and_prepare(ids, true, &snap,
                                                [&](int n) { return def_plan.can_resume(n); });
        assert(hit.kind == Cache::MatchKind::Live && hit.matched_len == 395);
    }

    plan = plan_prefill(ids, 0, 99, 42, /*strict_replay=*/true);
    assert((plan.ends == std::vector<int>{100, 400, 1330}));
    assert(plan.can_resume(100) && !plan.can_resume(399) && plan.can_resume(1330));
    Cache cache;
    assert(cache.record_checkpoint(prefix(100), true, 4, 100));
    assert(cache.record_checkpoint(prefix(105), true, 4, 105));
    cache.set_live(prefix(395), true);
    int snap = -1;
    auto hit = cache.match_and_prepare(ids, true, &snap, [&](int n) { return plan.can_resume(n); });
    assert(hit.kind == Cache::MatchKind::Snapshot && hit.matched_len == 100 && snap == 100);
    assert(cache.num_checkpoints() == 1 && cache.saved_tokens == 100);
}

// The last Muse message header can leave only five prefill tokens. Changing
// the checkpoint budget must not change the compute segments on a cold miss.
void test_cache_independent_prefill() {
    for (int mode : {0, 1, 2}) {
        Fake m;
        HttpServerConfig cfg;
        cfg.max_concurrent = 4;
        cfg.max_seq = 4096;
        xe2::muse_batch::PrefixCacheOptions pc;
        pc.enabled = mode != 0;
        pc.total_budget_bytes = mode == 2 ? 4096 : 0;
        pc.think_open_id = 99;
        xe2::muse_batch::run(m, cfg, {}, 0, false, [&](auto submit) {
            GenerateRequest r;
            r.prompt_ids.assign(90, 10);
            r.prompt_ids[85] = 99;
            r.max_tokens = 2;
            auto cold = submit(r, emit);
            assert(cold.cached_tokens == 0 && cold.prefill_tokens == 90);
            assert((m.prefill_starts == std::vector<int>{0, 64, 85}));
            assert((m.captures > 0) == (mode == 2));
            m.prefill_starts.clear();
            auto repeat = submit(r, emit);
            if (mode == 2) {
                assert(repeat.cached_tokens == 85 && repeat.prefill_tokens == 5);
                assert((m.prefill_starts == std::vector<int>{85}));
            } else {
                assert(repeat.cached_tokens == 0 && m.captures == 0);
                assert((m.prefill_starts == std::vector<int>{0, 64, 85}));
            }
            // An unaligned system boundary starts a fresh segment. A prior
            // message header and a final open marker must both be honored.
            m.prefill_starts.clear();
            r.prompt_ids.assign(1190, 11);
            r.system_prefix_tokens = 1027;
            r.prompt_ids[1110] = r.prompt_ids.back() = 99;
            auto changed = submit(r, emit);
            assert(changed.cached_tokens == 0 && changed.prefill_tokens == 1190);
            std::vector<int> expected;
            for (int p = 0; p < 1027; p += 64) expected.push_back(p);
            expected.insert(expected.end(), {1027, 1091, 1110, 1174, 1189});
            assert(m.prefill_starts == expected);
            return 0;
        }, xe2::muse_batch::NoEvents{}, pc);
    }
}

// Rows depend on the input token only, so a serial reference is easy to state. Once penalties have hit every token of a
// flat row's list, a token outside the list can win: only the full row decides those.
struct PenaltyFake : Fake {
    static constexpr int V = 160, kList = 4; // short list, so that penalties exhaust it
    std::vector<int> last_tokens;
    int full_reads = 0;
    static std::vector<float> logits(int tok) {
        std::vector<float> v((size_t)V);
        const float step = tok % 4 == 0 ? 0.001f : 0.4f;
        for (int i = 0; i < V; ++i) v[(size_t)((tok * 7 + i * 3) % V)] = 10.0f - step * (float)i;
        return v;
    }
    static Row top(int tok) {
        const auto v = logits(tok);
        std::vector<int> id((size_t)V);
        for (int i = 0; i < V; ++i) id[(size_t)i] = i;
        std::sort(id.begin(), id.end(), [&](int a, int b) { return v[(size_t)a] > v[(size_t)b]; });
        Row r{};
        r.count = kList;
        for (int i = 0; i < kList; ++i) { r.idx[i] = id[(size_t)i]; r.val[i] = v[(size_t)id[(size_t)i]]; }
        r.tail_bound = r.val[kList - 1];
        return r;
    }
    void prefill_batch(Model::Span part, const std::vector<int>& ids, int total, std::vector<Row>& out,
                       const xe2::MuseGlimmerVisionContext*, bool = false) {
        slot_positions.at((size_t)part.slot) = part.position + part.rows;
        if (part.position + part.rows != total) return;
        last_tokens = {ids.back()};
        out.assign(1, top(ids.back()));
    }
    // Drafts follow the unpenalized argmax: right as long as no penalty changes the choice.
    void propose_batch(const std::vector<Model::Proposal>& proposals) {
        for (auto& p : proposals) {
            p.drafts->clear();
            if (p.ids) { p.ids->clear(); p.probs->clear(); }
            int t = p.anchor;
            for (int d = 0; d + 1 < p.span.rows; ++d) {
                t = top(t).idx[0];
                p.drafts->push_back(t);
                if (p.ids) { p.ids->push_back({t}); p.probs->push_back({1.0f}); }
            }
        }
    }
    void forward_topk(const std::vector<int>& tokens, int, void*, bool, std::vector<Row>& out) {
        last_tokens = tokens;
        out.clear();
        for (int t : tokens) out.push_back(top(t));
    }
    void read_last_logits_row(int row, std::vector<float>& out) {
        ++full_reads;
        out = logits(last_tokens.at((size_t)row));
    }
};

void test_penalties_match_serial() {
    auto make = [](int first, float temperature) {
        GenerateRequest r;
        r.prompt_ids = {first, first + 1, first + 2};
        r.max_tokens = 48;
        r.sampling.temperature = temperature;
        r.sampling.top_k = 1; // sampled with one candidate: deterministic, but takes the rejection sampling path
        r.sampling.presence_penalty = 1.5f;
        r.sampling.frequency_penalty = 0.25f;
        return r;
    };
    auto serial = [](const GenerateRequest& r) {
        xe2::Sampler s(r.sampling, r.prompt_ids);
        std::vector<int> out;
        int t = r.prompt_ids.back();
        while ((int)out.size() < r.max_tokens) {
            const auto v = PenaltyFake::logits(t);
            out.push_back(t = s.sample_one(v.data(), PenaltyFake::V, r.sampling));
        }
        return out;
    };
    for (int K : {0, 3}) {
        for (float temperature : {0.0f, 1.0f}) {
            PenaltyFake model;
            HttpServerConfig cfg;
            cfg.max_concurrent = 3;
            cfg.max_seq = 4096;
            xe2::muse_batch::run(model, cfg, {}, K, false, [&](auto submit) {
                std::vector<std::future<void>> clients;
                for (int first : {4, 21, 90}) {
                    clients.push_back(std::async(std::launch::async, [&, first] {
                        const auto r = make(first, temperature);
                        std::vector<int> got;
                        submit(r, [&](int t, auto*) { got.push_back(t); return true; });
                        assert(got == serial(r));
                    }));
                }
                for (auto& c : clients) c.get();
                // A bias can raise a token outside the list: refused, as before.
                auto bad = make(5, 0.0f);
                bad.sampling.logit_bias = {{3, 5.0f}};
                bool refused = false;
                try { submit(bad, [](int, auto*) { return true; }); } catch (const std::exception&) { refused = true; }
                assert(refused);
                return 0;
            });
            assert(model.full_reads > 0);
        }
    }
}

struct TreeFake : Fake {
    xe2::MuseGlimmerConfig cfg_val{};
    int tree_propose_calls = 0;
    int tree_argmax_calls = 0;
    int tree_topk_calls = 0;
    int single_topk_calls = 0;
    int post_commit_calls = 0;
    int compact_commits = 0;
    TreeFake() { cfg_val.quant_format = xe2::MuseQuantFormat::EXL3_MUL1; }
    bool can_spec_tree() const { return true; }
    int dflash_max_k() const { return 15; }
    const xe2::MuseGlimmerConfig& config() const { return cfg_val; }
    int dflash_propose_tree_slot(int /*slot*/, int anchor_tok, int /*anchor_pos*/, int k_depth, int tree_width,
                                 const xe2::SamplingParams&, float, bool, uint64_t,
                                 xe2::MuseTreePlan& out_plan, float) {
        ++tree_propose_calls;
        out_plan = xe2::MuseTreePlan{};
        out_plan.tokens[0] = anchor_tok;
        out_plan.parents[0] = -1;
        out_plan.depths[0] = 0;
        out_plan.anc_mask[0] = 1u;
        // Build a 3-node branching tree: 0 -> 1 (wrong tok 99), 0 -> 2 (right tok 7), 2 -> 3 (right tok 7)
        // so walking 0 -> 2 -> 3 exercises non-identity KV compaction (path = {0, 2, 3})!
        int n = 1;
        if (k_depth >= 1 && tree_width >= 2) {
            out_plan.tokens[1] = 99; out_plan.parents[1] = 0; out_plan.depths[1] = 1; out_plan.anc_mask[1] = 0b0011u;
            out_plan.tokens[2] = token; out_plan.parents[2] = 0; out_plan.depths[2] = 1; out_plan.anc_mask[2] = 0b0101u;
            n = 3;
            if (k_depth >= 2 && tree_width >= 3) {
                out_plan.tokens[3] = token; out_plan.parents[3] = 2; out_plan.depths[3] = 2; out_plan.anc_mask[3] = 0b1101u;
                n = 4;
            }
        }
        out_plan.num_nodes = n;
        return n;
    }
    void forward_argmax_tree_slot(int /*slot*/, const xe2::MuseTreePlan& plan, int /*start_pos*/,
                                  std::vector<int>& out_toks) {
        ++tree_argmax_calls;
        out_toks.assign((size_t)plan.num_nodes, token);
    }
    void forward_topk_tree_slot(int /*slot*/, const xe2::MuseTreePlan& plan, int /*start_pos*/,
                                std::vector<Row>& out_rows) {
        ++tree_topk_calls;
        out_rows.clear();
        for (int n = 0; n < plan.num_nodes; ++n) {
            Row r{};
            r.count = 2;
            r.idx[0] = token; r.val[0] = 2.0f;
            r.idx[1] = 99;    r.val[1] = 1.5f;
            out_rows.push_back(r);
        }
    }
    void forward_topk_slot(int /*slot*/, const std::vector<int32_t>& tokens, int /*start_pos*/,
                           bool all_rows, std::vector<Row>& out_rows) {
        ++single_topk_calls;
        const int nrows = all_rows ? (int)tokens.size() : 1;
        out_rows.clear();
        for (int i = 0; i < nrows; ++i) {
            Row r{};
            r.count = 2;
            r.idx[0] = token; r.val[0] = 2.0f;
            r.idx[1] = 99;    r.val[1] = 1.5f;
            out_rows.push_back(r);
        }
    }
    void post_verify_commit_slot(int slot, int pos0, const int32_t* /*path_nodes*/,
                                 int n_commit, bool do_compact) {
        ++post_commit_calls;
        if (do_compact) ++compact_commits;
        slot_positions.at((size_t)slot) = pos0 + n_commit;
    }
};

void test_single_active_tree_turbo() {
    static_assert(xe2::muse_batch::HasSingleSlotTreeTurbo<xe2::MuseGlimmerModel>);
    static_assert(xe2::muse_batch::HasSingleSlotTreeTurbo<xe2::MuseGlimmerPipeline>);
    // 1. Greedy single-active slot uses tree verify + non-identity compaction + live prefix cache!
    {
        setenv("XE_MUSE_SPEC_POLICY", "0", 1);
        unsetenv("XE_MUSE_DFLASH_SERIAL");
        TreeFake m;
        HttpServerConfig cfg;
        cfg.max_concurrent = 4;
        cfg.max_seq = 4096;
        xe2::muse_batch::PrefixCacheOptions pc;
        pc.enabled = true;
        pc.total_budget_bytes = 4096;
        xe2::muse_batch::run(m, cfg, {}, 7, true, [&](auto submit) {
            auto r1 = request(10);
            r1.prompt_ids.assign(12, 5);
            std::vector<int> out1;
            auto st1 = submit(r1, [&](int t, auto*) { out1.push_back(t); return true; });
            assert(st1.completion_tokens == 10 && out1.size() == 10);

            // Turn 2 extends Turn 1 prompt + emitted prefix -> must hit live VRAM prefix cache!
            auto r2 = request(4);
            r2.prompt_ids = r1.prompt_ids;
            for (int k = 0; k < 5; ++k) r2.prompt_ids.push_back(out1[(size_t)k]);
            r2.prompt_ids.push_back(88);
            auto st2 = submit(r2, emit);
            assert(st2.cached_tokens >= 12 && st2.completion_tokens == 4);
            return 0;
        }, xe2::muse_batch::NoEvents{}, pc);
        // Assert mock state after run() returns so gpu.join() synchronizes worker writes.
        assert(m.tree_propose_calls > 0 && m.tree_argmax_calls > 0);
        assert(m.post_commit_calls > 0 && m.compact_commits > 0);
        assert(m.commit_history.empty()); // Never fell back to multi-slot commit_batch!
        unsetenv("XE_MUSE_SPEC_POLICY");
    }

    // 2. Sampled T=1.0 top_k=64: tree verify matches XE_MUSE_DFLASH_SERIAL=1 bit-for-bit!
    {
        setenv("XE_MUSE_SPEC_POLICY", "0", 1);
        HttpServerConfig cfg;
        cfg.max_concurrent = 4;
        cfg.max_seq = 4096;
        auto run_one = [&](bool serial) {
            setenv("XE_MUSE_DFLASH_SERIAL", serial ? "1" : "0", 1);
            TreeFake m;
            std::vector<int> toks;
            xe2::muse_batch::run(m, cfg, {}, 7, true, [&](auto submit) {
                auto r = request(16);
                r.prompt_ids.assign(8, 3);
                r.sampling.temperature = 1.0f;
                r.sampling.top_k = 64;
                r.sampling.top_p = 0.95f;
                r.sampling.seed = 42;
                auto st = submit(r, [&](int t, auto*) { toks.push_back(t); return true; });
                assert(st.completion_tokens == 16);
                return 0;
            });
            if (serial) assert(m.tree_topk_calls == 0 && m.single_topk_calls >= 15);
            else assert(m.tree_topk_calls > 0 && m.post_commit_calls > 0);
            return toks;
        };
        auto tree_toks = run_one(false);
        auto serial_toks = run_one(true);
        assert(tree_toks == serial_toks);
        unsetenv("XE_MUSE_DFLASH_SERIAL");
        unsetenv("XE_MUSE_SPEC_POLICY");
    }

    // 3. Stochastic sampling with XE_MUSE_COUPLED_GUMBEL=0 falls back cleanly to batched Sampler!
    {
        setenv("XE_MUSE_SPEC_POLICY", "0", 1);
        setenv("XE_MUSE_COUPLED_GUMBEL", "0", 1);
        unsetenv("XE_MUSE_DFLASH_SERIAL");
        TreeFake m;
        HttpServerConfig cfg;
        cfg.max_concurrent = 4;
        cfg.max_seq = 4096;
        xe2::muse_batch::run(m, cfg, {}, 7, true, [&](auto submit) {
            auto r = request(6);
            r.prompt_ids.assign(8, 3);
            r.sampling.temperature = 0.8f;
            r.sampling.top_k = 64;
            r.sampling.seed = 7;
            auto st = submit(r, emit);
            assert(st.completion_tokens == 6);
            return 0;
        });
        assert(m.tree_propose_calls == 0 && m.tree_argmax_calls == 0 && m.tree_topk_calls == 0);
        assert(!m.commit_history.empty());
        unsetenv("XE_MUSE_COUPLED_GUMBEL");
        unsetenv("XE_MUSE_SPEC_POLICY");
    }
}
} // namespace

int main() {
    test_single_active_tree_turbo();
    test_penalties_match_serial();
    test_medium_prompt_takes_turns();
    test_slot_replacement_order();
    test_vision_prefix_cache();
    test_replay_assistant_history();
    test_cache_independent_prefill();
    test_cached_admission(1);
    test_cached_admission(32768);
    using xe2::muse_exl3_prefill_compatible;
    // Tiny pre-think tails can run together, but never inside a larger prefill.
    assert(muse_exl3_prefill_compatible(2, 2, 8));
    assert(muse_exl3_prefill_compatible(5, 5, 15));
    assert(muse_exl3_prefill_compatible(8, 8, 16));
    assert(!muse_exl3_prefill_compatible(5, 5, 20));
    assert(!muse_exl3_prefill_compatible(5, 186, 191));
    assert(!muse_exl3_prefill_compatible(186, 5, 191));
    assert(!muse_exl3_prefill_compatible(17, 18, 35));
    assert(!muse_exl3_prefill_compatible(64, 65, 129));
    assert(muse_exl3_prefill_compatible(65, 65, 130));
    assert(!muse_exl3_prefill_compatible(128, 129, 257));
    assert(muse_exl3_prefill_compatible(181, 192, 559));
    assert(!muse_exl3_prefill_compatible(255, 256, 511));
    assert(muse_exl3_prefill_compatible(256, 1024, 2048));
    assert(!muse_exl3_prefill_compatible(1535, 1536, 3071));
    assert(muse_exl3_prefill_compatible(1536, 2048, 3584));
    // TP2 changes the INT8 exchange format when overlap becomes available.
    assert(!muse_exl3_prefill_compatible(1537, 2047, 3584, true));
    assert(!muse_exl3_prefill_compatible(1536, 1537, 3073, true));
    assert(!muse_exl3_prefill_compatible(1537, 1536, 3073, true));
    assert(muse_exl3_prefill_compatible(1536, 2048, 3584, true));
    assert(muse_exl3_prefill_compatible(1537, 1537, 3074, true));
    assert(muse_exl3_prefill_compatible(1537, 2047, 3584, false));

    using xe2::muse_batch::prefill_rows;
    assert(prefill_rows(4096, 0, 8192, false) == 4096);
    assert(prefill_rows(4096, 0, 8192, true) == 2048);
    assert(prefill_rows(4096, 2048, 6144, false) == 2048);
    assert(prefill_rows(4096, 4096, 3584, true) == 2048);
    assert(prefill_rows(4096, 6144, 1536, true) == 1536);
    assert(prefill_rows(4096, 4096, 3583, true) == 3583);
    assert(prefill_rows(2048, 0, 4096, true) == 2048);
    assert(prefill_rows(8192, 0, 16384, false) == 8192);
    assert(prefill_rows(8192, 0, 16384, true) == 2048);
    assert(prefill_rows(8192, 2048, 14336, true) == 2048);
    assert(prefill_rows(8192, 4096, 3584, true) == 2048);
    assert(prefill_rows(8192, 6144, 2048, false) == 2048);
    test_vision();
    test_deferred_vision_history();
    test_high_concurrency_slots();
    test_adaptive_draft_ceiling();
    test_decode_window();
    test_priority(PriorityCase::LongTail);
    test_priority(PriorityCase::TwoShort);
    test_priority(PriorityCase::WindowExpiry);
    test_idle_wakeup();
    test_spec_partial_wrong_and_terminal_eos();
    test_committed_tokens_live_prefix();
    test_disconnect_during_decode();
    test_short_decoder();
    test_scheduler();
    test_cancel_vision(false);
    test_cancel_vision(true);
    test_zc_release_failure_fails_all(false);
    test_zc_release_failure_fails_all(true);
    test_failed_worker(false);
    test_failed_worker(true);
    test_vision_vram_budget();
    test_prefill(false);
    test_prefill(true);
    test_prefill(false, true);
    using xe2::muse_batch::Job;
    GenerateRequest req;
    req.prompt_ids = {42};
    req.max_tokens = 128;
    int reported = 0;
    req.on_generated_token = [&] { ++reported; };
    Job j(req, 7);
    for (int active = 1; active <= 4; ++active) {
        const int depth = j.depth(active, 7, true);
        assert(depth > 0 && active * (depth + 1) <= 64);
        constexpr int limits[] = {7, 7, 4, 3};
        assert(depth == limits[active - 1]);
        assert(j.depth(active, 3, false) == 3);
        j.reduced = true;
        assert(j.depth(active, 7, true) == (active == 1 ? 7 : 3));
        j.reduced = false;
    }
    assert(j.depth(1, 15, true) == 7);
    j.stats.completion_tokens = 126;
    assert(j.depth(1, 7, true) == 1);
    j.stats.completion_tokens = 127;
    assert(j.depth(1, 7, true) == 0);

    // A slow reader may fill the queue to exactly 64 during a K=7 step.
    j.tokens.assign(56, 1);
    assert(j.writable());
    j.tokens.insert(j.tokens.end(), 8, 2);
    assert(!j.writable());
    j.finish();
    int removed = 0;
    auto stop = j.consume([](int, auto*) { return false; }, [&](bool cancel) { removed += cancel; });
    assert(removed == 1 && j.cancelled && reported == 1);
    assert(stop.completion_tokens == 1 && stop.finish_reason == "stop");

    // A cancelled queue entry can be finished from the callback. No output lock held.
    req.abort_probe = [] { return true; };
    Job waiting(req, 3);
    // A non-copyable lvalue cannot be wrapped in std::function or copied
    // after admission. The consumer must borrow it directly.
    struct Wake {
        Job& job;
        explicit Wake(Job& j) : job(j) {}
        Wake(const Wake&) = delete;
        void operator()(bool cancel) {
            assert(cancel);
            job.finish();
        }
    } wake(waiting);
    auto cancelled = waiting.consume([](int, auto*) { return true; }, wake);
    assert(cancelled.completion_tokens == 0 && waiting.cancelled);

    Job eos(req, 3);
    eos.tokens = {7, -1};
    eos.finish();
    int emitted = 0;
    int eos_cancels = 0;
    auto stats = eos.consume([&](int t, auto*) { ++emitted; return t == 7; },
                             [&](bool cancel) { eos_cancels += cancel; });
    assert(emitted == 1 && stats.completion_tokens == 2 && stats.finish_reason == "stop" && reported == 3);
    assert(!eos.cancelled && eos_cancels == 0);

    // Per-slot lineage prefix cache: live hit, slot affinity, checkpoint restore, and vision isolation.
    {
        Fake m;
        HttpServerConfig cfg;
        cfg.max_concurrent = 2;
        cfg.max_seq = 4096;
        xe2::muse_batch::PrefixCacheOptions pc;
        pc.enabled = true;
        pc.total_budget_bytes = 4096; // enough for Fake snapshots (8 B each)
        pc.think_open_id = 99;
        xe2::muse_batch::run(m, cfg, {}, 0, false, [&](auto submit) {
            // Conv A turn 1: lands on slot 0 (16 tokens, ends with think_open_id=99 -> pre_think snapshot at 15).
            GenerateRequest a1;
            a1.prompt_ids.assign(16, 10);
            a1.prompt_ids.back() = 99;
            a1.max_tokens = 2;
            auto st_a1 = submit(a1, emit);
            assert(st_a1.cached_tokens == 0 && st_a1.prefill_tokens == 16);
            assert(m.captures >= 1);

            // Conv B turn 1 (concurrent-free slot 1): distinct tokens -> lands on slot 1, does not evict slot 0.
            GenerateRequest b1;
            b1.prompt_ids.assign(20, 20);
            b1.max_tokens = 2;
            auto st_b1 = submit(b1, emit);
            assert(st_b1.cached_tokens == 0 && st_b1.prefill_tokens == 20);
            assert(m.prefill_slots.back() == 1);

            // Conv A turn 2: strips trailing <think> (diverges at pos 15) -> slot affinity picks slot 0 & restores snapshot!
            GenerateRequest a2;
            a2.prompt_ids.assign(15, 10);
            a2.prompt_ids.push_back(30);
            a2.prompt_ids.push_back(31);
            a2.max_tokens = 1;
            auto st_a2 = submit(a2, emit);
            assert(st_a2.cached_tokens == 15 && st_a2.prefill_tokens == 2);
            assert(m.restores >= 1 && m.prefill_slots.back() == 0);

            // Conv A turn 3: exact live extension of a2's prompt -> 0 restores, live VRAM hit!
            const int prev_restores = m.restores;
            GenerateRequest a3;
            a3.prompt_ids = a2.prompt_ids;
            a3.prompt_ids.push_back(32);
            a3.max_tokens = 1;
            auto st_a3 = submit(a3, emit);
            assert(st_a3.cached_tokens == (int)a2.prompt_ids.size() && st_a3.prefill_tokens == 1);
            assert(m.restores == prev_restores && m.prefill_slots.back() == 0);

            // Conv B turn 2: live extension of b1 (slot 1 held b1; slot 0 now holds a3) -> picks slot 1!
            GenerateRequest b2;
            b2.prompt_ids = b1.prompt_ids;
            b2.prompt_ids.push_back(21);
            b2.max_tokens = 1;
            auto st_b2 = submit(b2, emit);
            assert(st_b2.cached_tokens == (int)b1.prompt_ids.size() && st_b2.prefill_tokens == 1);
            assert(m.prefill_slots.back() == 1);

            // Both conversations are tiny: the vision turn takes the shorter one (slot 0: 18, slot 1: 21) and invalidates only that slot.
            auto vis = image_request(1);
            auto st_v = submit(vis, emit);
            assert(st_v.cached_tokens == 0);
            assert(m.prefill_slots.back() == 0);

            // Slot 1's cached Conv B turn 3 is untouched!
            GenerateRequest b3;
            b3.prompt_ids = b2.prompt_ids;
            b3.prompt_ids.push_back(22);
            b3.max_tokens = 1;
            auto st_b3 = submit(b3, emit);
            assert(st_b3.cached_tokens == (int)b2.prompt_ids.size() && m.prefill_slots.back() == 1);
            return 0;
        }, xe2::muse_batch::NoEvents{}, pc);
    }

    // Multi-slot concurrent prefill packing test (HasMultiPrefill)
    auto check_packing = [](xe2::MuseQuantFormat quant, std::array<int, 3> sizes, int max_spans, bool use_tp = false) {
        struct MultiFake : Fake {
            xe2::MuseGlimmerConfig cfg_val;
            bool tensor_parallel = false;
            bool tp2() const { return tensor_parallel; }
            const xe2::MuseGlimmerConfig& config() const { return cfg_val; }
            int limit = 4096;
            int chunk_limit() const { return limit; }
            int multi_calls = 0;
            int max_packed_spans = 0;
            int total_packed_rows = 0;
            int single_vision_calls = 0;
            void prefill_batch(Model::Span part, const std::vector<int>& ids, int total, std::vector<Row>& out,
                               const xe2::MuseGlimmerVisionContext* vision, bool cap_full = false) {
                if (vision) ++single_vision_calls;
                Fake::prefill_batch(part, ids, total, out, vision, cap_full);
            }
            void prefill_batch_multi(const std::vector<Model::PrefillSpanReq>& reqs,
                                     const std::vector<int>& ids,
                                     std::vector<Row>& fin_rows,
                                     std::vector<int>& fin_indices) {
                ++multi_calls;
                max_packed_spans = std::max(max_packed_spans, (int)reqs.size());
                total_packed_rows += (int)ids.size();
                int sum = 0;
                fin_rows.clear();
                fin_indices.clear();
                for (size_t i = 0; i < reqs.size(); ++i) {
                    const auto& sp = reqs[i].span;
                    // The three test prompts fit individually, even when their sum does not.
                    if (cfg_val.quant_format != xe2::MuseQuantFormat::BF16) {
                        assert(sp.position == 0 && sp.rows == reqs[i].total);
                    }
                    sum += sp.rows;
                    slot_positions.at((size_t)sp.slot) = sp.position + sp.rows;
                    if (sp.position + sp.rows == reqs[i].total) {
                        fin_indices.push_back((int)i);
                        Row r = row();
                        r.idx[0] = 100 + sp.slot;
                        fin_rows.push_back(r);
                    }
                }
                assert(sum == (int)ids.size());
                assert(sum <= limit);
            }
        } mf;
        mf.cfg_val.quant_format = quant;
        mf.tensor_parallel = use_tp;
        struct PackEvents : Events {
            mutable std::latch submitted{4};
            void pending_pushed() const noexcept { submitted.count_down(); }
        } events;
        mf.limit = 4096;
        HttpServerConfig cfg;
        cfg.max_concurrent = 4;
        cfg.max_seq = 8192;
        xe2::muse_batch::run(mf, cfg, {}, 0, false, [&](auto submit) {
            std::vector<std::thread> ths;
            std::atomic<int> done_cnt{0};
            std::latch vis_entered{1};
            mf.on_vision = [&](const xe2::MuseGlimmerVisionContext* v) {
                if (v) {
                    vis_entered.count_down();
                    events.submitted.wait();
                }
            };
            std::thread tvis([&] {
                auto vr = image_request(1);
                vr.max_tokens = 1;
                auto st = submit(vr, [](int, const xe2::TokenLogprobInfo*) { return true; });
                assert(st.completion_tokens == 1);
                ++done_cnt;
            });
            vis_entered.wait();
            for (int i = 0; i < 3; ++i) {
                ths.emplace_back([&, i] {
                    auto rq = request(1);
                    rq.prompt_ids.assign(sizes[i], 10 + i);
                    auto st = submit(rq, [](int, const xe2::TokenLogprobInfo*) { return true; });
                    assert(st.completion_tokens == 1);
                    assert(st.prefill_tokens == sizes[i]);
                    ++done_cnt;
                });
            }
            tvis.join();
            for (auto& t : ths) t.join();
            assert(done_cnt == 4);
            return 0;
        }, events);
        assert(mf.single_vision_calls == 1);
        assert(mf.max_packed_spans == max_spans);
        assert(mf.multi_calls == (max_spans ? 1 : 0));
        if (max_spans) assert(mf.total_packed_rows == std::min(mf.limit, max_spans * sizes[0]));
    };
    constexpr auto exl3 = xe2::MuseQuantFormat::EXL3_MUL1;
    check_packing(exl3, {1024, 1024, 1024}, 3);
    check_packing(exl3, {5, 5, 5}, 3);           // short pre-think tails
    check_packing(exl3, {192, 192, 192}, 3);     // packed sum crosses the INT8 threshold
    check_packing(exl3, {255, 256, 5}, 0);       // three incompatible single-prompt paths
    check_packing(exl3, {1535, 1535, 1535}, 2);  // never take a partial third prompt
    check_packing(xe2::MuseQuantFormat::BF16, {1535, 1535, 1535}, 3);
    constexpr auto int4 = xe2::MuseQuantFormat::FRACTIONAL_Q4;
    check_packing(int4, {1535, 1535, 1535}, 2);  // INT4 keeps every prompt's own chunk boundaries too
    check_packing(int4, {256, 256, 256}, 3);     // whole prompts still share a chunk
    check_packing(exl3, {1792, 1792, 5}, 2);        // TP1 can pack the two large chunks
    check_packing(exl3, {1792, 1792, 5}, 0, true);  // only the joined shape is sliced on TP2
    check_packing(exl3, {1536, 1536, 5}, 2, true);  // sliced before and after packing

    // Regression: MuseSpecPolicy observes first_tok and emitted tokens (including bonus) so
    // context-copy matches on the current anchor token (not 1 token behind) in both multi-slot
    // batching and single-active-slot tree turbo.
    {
        struct CopyObserveFake : Fake {
            std::vector<std::vector<int>> seen_verify_tokens;
            int propose_calls = 0;
            void prefill_batch(Model::Span part, const std::vector<int>&, int total, std::vector<Row>& out,
                               const xe2::MuseGlimmerVisionContext*, bool = false) {
                slot_positions.at((size_t)part.slot) = part.position + part.rows;
                if (part.position + part.rows == total) {
                    Row r{};
                    r.count = 1;
                    r.idx[0] = 104; // completes 5-gram [100,101,102,103,104] -> expected continuation [105,106,107,108,109]
                    out.assign(1, r);
                }
            }
            void propose_batch(const std::vector<Model::Proposal>& proposals) {
                propose_calls += (int)proposals.size();
                for (auto& p : proposals) p.drafts->assign(p.span.rows - 1, 999);
            }
            void forward_topk(const std::vector<int>& tokens, int, void*, bool, std::vector<Row>& out) {
                seen_verify_tokens.push_back(tokens);
                out.clear();
                for (int tok : tokens) {
                    Row r{};
                    r.count = 1;
                    r.idx[0] = tok + 1;
                    out.push_back(r);
                }
            }
        } cf;
        HttpServerConfig cfg;
        cfg.max_concurrent = 2;
        cfg.max_seq = 512;
        xe2::muse_batch::run(cf, cfg, {}, 4, false, [&](auto submit) {
            GenerateRequest req;
            // Prompt contains [100..112], filler, then [100,101,102,103]; prefill emits first_tok=104.
            // With observe(first_tok), context-copy immediately proposes [105,106,107,108] on round 1!
            req.prompt_ids = {100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112,
                              500, 501, 502, 100, 101, 102, 103};
            req.max_tokens = 6;
            std::vector<int> out_toks;
            auto st = submit(req, [&](int tok, const xe2::TokenLogprobInfo*) {
                out_toks.push_back(tok);
                return true;
            });
            assert(st.completion_tokens == 6);
            assert((out_toks == std::vector<int>{104, 105, 106, 107, 108, 109}));
            assert(st.spec_accepted == 4); // all 4 copied drafts [105..108] accepted on round 1!
            return 0;
        });
        assert(!cf.seen_verify_tokens.empty());
        assert((cf.seen_verify_tokens[0] == std::vector<int>{104, 105, 106, 107, 108}));
        assert(cf.propose_calls == 0);
    }

    // Same anchor-alignment regression on the single-active-slot Tree-DFlash turbo path.
    {
        struct TurboCopyFake : Fake {
            std::vector<std::vector<int32_t>> seen_slot_tokens;
            int tree_propose_calls = 0;
            bool can_spec_tree() const { return true; }
            int dflash_max_k() const { return 15; }
            struct Cfg { xe2::MuseQuantFormat quant_format = xe2::MuseQuantFormat::EXL3_MUL1; };
            Cfg config() const { return {}; }
            void prefill_batch(Model::Span part, const std::vector<int>&, int total, std::vector<Row>& out,
                               const xe2::MuseGlimmerVisionContext*, bool = false) {
                slot_positions.at((size_t)part.slot) = part.position + part.rows;
                if (part.position + part.rows == total) {
                    Row r{};
                    r.count = 1;
                    r.idx[0] = 204;
                    out.assign(1, r);
                }
            }
            int dflash_propose_tree_slot(int, int, int, int, int, const xe2::SamplingParams&,
                                         float, bool, uint64_t, xe2::MuseTreePlan& plan, float) {
                ++tree_propose_calls;
                plan.init_root(204);
                return 1;
            }
            void forward_argmax_tree_slot(int, const xe2::MuseTreePlan&, int, std::vector<int>& argmax) {
                argmax.assign(1, 205);
            }
            void forward_topk_tree_slot(int, const xe2::MuseTreePlan&, int, std::vector<Row>& tk) {
                tk.assign(1, row());
            }
            void forward_topk_slot(int, const std::vector<int32_t>& toks, int, bool, std::vector<Row>& tk) {
                seen_slot_tokens.push_back(toks);
                tk.clear();
                for (int32_t t : toks) {
                    Row r{};
                    r.count = 1;
                    r.idx[0] = t + 1;
                    tk.push_back(r);
                }
            }
            void post_verify_commit_slot(int slot, int pos0, const int32_t*, int n_commit, bool) {
                slot_positions.at((size_t)slot) = pos0 + n_commit;
            }
        } tcf;
        HttpServerConfig cfg;
        cfg.max_concurrent = 2;
        cfg.max_seq = 512;
        xe2::muse_batch::run(tcf, cfg, {}, 15, true, [&](auto submit) {
            GenerateRequest req;
            req.prompt_ids = {200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212,
                              600, 601, 602, 200, 201, 202, 203};
            req.max_tokens = 8;
            std::vector<int> out_toks;
            auto st = submit(req, [&](int tok, const xe2::TokenLogprobInfo*) {
                out_toks.push_back(tok);
                return true;
            });
            assert(st.completion_tokens == 8);
            assert((out_toks == std::vector<int>{204, 205, 206, 207, 208, 209, 210, 211}));
            assert(st.spec_accepted == 6); // [205..210] copied & accepted in 1 round, bonus=211!
            return 0;
        });
        assert(!tcf.seen_slot_tokens.empty());
        assert((tcf.seen_slot_tokens[0] == std::vector<int32_t>{204, 205, 206, 207, 208, 209, 210}));
        assert(tcf.tree_propose_calls == 0);
    }
}
