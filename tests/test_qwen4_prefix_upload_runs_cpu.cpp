// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only validation of the copy runs of a Qwen4 prefix upload (qwen4_prefix_upload_runs.hpp).
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_qwen4_prefix_upload_runs_cpu.cpp -o /tmp/test_qwen4_prefix_upload_runs_cpu
//   /tmp/test_qwen4_prefix_upload_runs_cpu
#include "qwen4_prefix_upload_runs.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <string>

namespace {

int failures = 0;

void check(bool ok, const std::string& name) {
    if (ok) std::printf("[PASS] %s\n", name.c_str());
    else {
        std::printf("[FAIL] %s\n", name.c_str());
        ++failures;
    }
}

// A fake card: one address range that holds every destination buffer. Buffers are separate allocations, some of them back to back.
struct Card {
    struct Buf { size_t base, bytes; };
    std::vector<uint8_t> mem, want;
    std::vector<Buf> bufs;
    std::vector<std::vector<uint8_t>> blocks; // sources, kept alive like the snapshot entry does
    std::vector<xe2::Q4UploadCopy> copies;

    explicit Card(size_t bytes) : mem(bytes, 0xEE), want(bytes, 0xEE) {}

    // Adds a buffer at `base` whose content arrives in blocks of the given sizes.
    void buffer(size_t base, const std::vector<size_t>& sizes, std::mt19937& rng) {
        size_t off = 0;
        bool head = true;
        for (size_t n : sizes) {
            blocks.emplace_back(n);
            for (auto& b : blocks.back()) b = static_cast<uint8_t>(rng());
            std::memcpy(want.data() + base + off, blocks.back().data(), n);
            copies.push_back({mem.data() + base + off, blocks.back().data(), n, head}); // a moved vector keeps its storage
            head = false;
            off += n;
        }
        bufs.push_back({base, off});
    }
    const Buf* owner(size_t addr) const {
        for (const auto& b : bufs) if (addr >= b.base && addr < b.base + b.bytes) return &b;
        return nullptr;
    }
};

struct Result {
    size_t emits = 0, spanning = 0, early = 0, flips = 0;
    bool exact = false;
};

// Runs the walk the way the engine does: two staging halves, copies applied when emitted.
Result run(Card& card, size_t half_bytes) {
    Result r;
    std::vector<uint8_t> stage(2 * half_bytes, 0);
    int half = 0;
    size_t filled = 0;
    xe2::q4_walk_prefix_upload(card.copies, half_bytes,
        [&](const xe2::Q4UploadCopy& c, size_t off, size_t fill, size_t n) {
            std::memcpy(stage.data() + half * half_bytes + fill, c.src + off, n);
            filled = fill + n;
        },
        [&](uint8_t* dst, size_t run0, size_t n) {
            ++r.emits;
            const size_t addr = static_cast<size_t>(dst - card.mem.data());
            const Card::Buf* first = card.owner(addr);
            const Card::Buf* last = card.owner(addr + n - 1);
            if (!first || first != last) ++r.spanning;
            if (run0 + n > filled) ++r.early; // reads staging bytes that were never written
            std::memcpy(dst, stage.data() + half * half_bytes + run0, n);
        },
        [&] {},
        [&] { ++r.flips; half ^= 1; filled = 0; });
    r.exact = card.mem == card.want;
    return r;
}

} // namespace

int main() {
    std::mt19937 rng(20261221);

    {
        // The case that failed on a card: a 256 KiB buffer directly followed by a 2 MiB buffer.
        Card card(4u << 20);
        card.buffer(1u << 20, {256u << 10}, rng);
        card.buffer((1u << 20) + (256u << 10), {2u << 20}, rng);
        const Result r = run(card, 32u << 20);
        check(r.emits == 2 && r.spanning == 0, "adjacent buffers are two copies");
        check(r.exact, "adjacent buffers: card content exact");

        for (auto& c : card.copies) c.head = false; // what the upload did before
        std::fill(card.mem.begin(), card.mem.end(), 0xEE);
        const Result old = run(card, 32u << 20);
        check(old.emits == 1 && old.spanning == 1, "without the buffer mark the two buffers would share one copy");
    }
    {
        // Blocks of one buffer still go as one copy; a gap between buffers ends the run as before.
        Card card(8u << 20);
        card.buffer(0, {1u << 20, 1u << 20, 1u << 20}, rng);
        card.buffer(5u << 20, {4096, 4096}, rng);
        const Result r = run(card, 32u << 20);
        check(r.emits == 2 && r.spanning == 0 && r.exact, "blocks of one buffer are merged");
    }
    {
        // A buffer larger than a staging half is cut at the half, and only there.
        Card card(8u << 20);
        card.buffer(4096, {3u << 20, 2u << 20}, rng);
        const Result r = run(card, 1u << 20);
        check(r.emits == 5 && r.flips == 4 && r.spanning == 0 && r.early == 0 && r.exact, "a large buffer is cut at the staging half");
    }
    {
        // Random layouts: buffers back to back or apart, uneven blocks, small halves.
        bool ok = true;
        size_t emits = 0, buffers = 0;
        for (int round = 0; round < 400 && ok; ++round) {
            Card card(1u << 20);
            size_t at = rng() % 512;
            const int n_buf = 1 + static_cast<int>(rng() % 12);
            for (int b = 0; b < n_buf; ++b) {
                std::vector<size_t> sizes(1 + rng() % 5);
                for (auto& s : sizes) s = 1 + rng() % 20000;
                card.buffer(at, sizes, rng);
                at += card.bufs.back().bytes + (rng() % 3 == 0 ? rng() % 4096 : 0); // two of three follow directly
            }
            const size_t half_bytes = 1 + rng() % 50000;
            const Result r = run(card, half_bytes);
            ok = r.exact && r.spanning == 0 && r.early == 0 && r.emits >= card.bufs.size();
            emits += r.emits;
            buffers += card.bufs.size();
        }
        check(ok, "400 random layouts: exact content, no copy across a buffer boundary");
        std::printf("       (%zu copies for %zu buffers)\n", emits, buffers);
    }
    {
        Card card(4096);
        const Result r = run(card, 4096);
        check(r.emits == 0 && r.exact, "no blocks, no copy");
    }

    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("test_qwen4_prefix_upload_runs_cpu: PASS\n");
    return 0;
}
