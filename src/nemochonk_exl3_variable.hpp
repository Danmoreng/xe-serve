// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

// Variable-rate NemoChonk EXL3. There is one logical tier, not one decode
// wave/stripe per bitrate. Physical slots on each tier retain their own
// (up, down) sizes; only the transient probation slots take the maximum.
#include "nemochonk_exl3.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <list>
#include <vector>

namespace xe2 {

struct NcExl3VariablePool {
    using Rate = NcExl3Rate;
    // The kernel contract is restricted to the two Nano projection shapes.
    static constexpr size_t unit = 768 * 4096 / 16;  // bytes for one half-bit
    static constexpr size_t scales = (768 + 4096) * sizeof(uint16_t);
    static constexpr size_t header = 128;             // aligned rate tag and padding
    static constexpr size_t w_off = header + 2 * scales;
    static constexpr Rate largest{8, 8};
    static constexpr size_t payload(Rate r) { return (r.up + r.down) * unit; }
    static constexpr size_t record(Rate r) { return w_off + payload(r); }

    struct Slot {
        uint32_t offset[2]; // in units, into separate up and down device slabs
        Rate rate;
    };

    std::vector<Slot> gpu;
    std::vector<Rate> host;
    std::vector<uint8_t*> host_ptr;
    // Eviction candidates must fit both projections. A single global LRU
    // starts in bitrate order, starving most pairs until its tail rotates.
    std::array<std::list<uint64_t>, 256> lru_by_rate;
    uint64_t weights[2]{}, host_bytes = 0;
    int main_slots = 0;
    size_t ram_count = 0;

    static size_t average_bytes(const std::vector<Rate>& rates) {
        if (rates.empty()) nc_exl3_fail("empty variable-rate pool");
        uint64_t total = 0;
        for (auto r : rates) {
            if (!r.supported()) nc_exl3_fail("invalid variable expert rate");
            total += payload(r) + 2 * scales;
        }
        return (total + rates.size() - 1) / rates.size();
    }

    // Assign equally hot experts in profile order within each pair. The
    // cumulative floor, largest records first, makes the total size of the
    // selected records <= main_slots * average even at a rounding boundary.
    NcExl3VariablePool(std::vector<Rate> rates, const NcExl3TierPlan& p) : main_slots(p.main_slots) {
        const size_t average = average_bytes(rates);
        if (p.total_experts != (int)rates.size() || main_slots < 0 || main_slots > p.total_experts ||
            p.vram_slots != main_slots + p.prob_slots || p.prob_slots < 0 || p.ram_experts != p.total_experts - main_slots ||
            p.host_slots < p.ram_experts)
            nc_exl3_fail("invalid variable tier plan");
        std::sort(rates.begin(), rates.end(), [](Rate a, Rate b) {
            if (payload(a) != payload(b)) return payload(a) > payload(b);
            return a.key() < b.key();
        });
        auto add_slot = [&](Rate r) {
            if (std::max(weights[0], weights[1]) / unit > 0x07ffffffu)
                nc_exl3_fail("variable expert descriptor overflow");
            gpu.push_back({{(uint32_t)(weights[0] / unit), (uint32_t)(weights[1] / unit)}, r});
            weights[0] += r.up * unit;
            weights[1] += r.down * unit;
        };
        std::vector<Rate> classes;
        for (size_t i = 0; i < rates.size(); ++i) {
            const auto r = rates[i];
            if (classes.empty() || classes.back() != r) classes.push_back(r);
            if ((i + 1) * (size_t)main_slots / rates.size() > gpu.size()) add_slot(r);
            else host.push_back(r);
        }
        if (gpu.size() != (size_t)main_slots || weights[0] + weights[1] + gpu.size() * 2 * scales > gpu.size() * average)
            nc_exl3_fail("variable expert split exceeds VRAM plan");
        ram_count = host.size();
        for (int i = 0; i < p.prob_slots; ++i) add_slot(largest);
        // Keep compatible swap capacity for rare pairs as well as common ones.
        const size_t spare = (size_t)p.host_slots - host.size();
        for (size_t i = 0; i < spare; ++i)
            host.push_back(i < classes.size() ? classes[i] : rates[(i - classes.size()) * rates.size() / (spare - classes.size())]);
        for (const auto& r : host) host_bytes += record(r);
        host_ptr.resize(host.size());
    }

    uint64_t device_bytes() const { return weights[0] + weights[1] + 2 * scales * gpu.size(); }

    // Permute the ordered source list into the exact slots on both tiers.
    // No disk cache, bit inflation or nearest-codeword search.
    std::vector<size_t> source_order(const std::vector<Rate>& rates) const {
        if (rates.size() != (size_t)main_slots + ram_count) nc_exl3_fail("unexpected source count");
        std::array<std::vector<size_t>, 256> by_rate;
        for (size_t i = rates.size(); i > 0; --i) {
            const auto r = rates[i - 1];
            if (!r.supported()) nc_exl3_fail("unsupported source rate");
            by_rate[r.key()].push_back(i - 1);
        }
        std::vector<size_t> order;
        for (size_t i = 0; i < rates.size(); ++i) {
            const auto r = i < (size_t)main_slots ? gpu[i].rate : host.at(i - main_slots);
            auto& entries = by_rate[r.key()];
            if (entries.empty()) nc_exl3_fail("expert shape changed during load");
            order.push_back(entries.back());
            entries.pop_back();
        }
        return order;
    }

    bool select_spare(Rate r, std::vector<int>& free_slots) const {
        for (auto it = free_slots.rbegin(); it != free_slots.rend(); ++it) {
            if (host.at(*it) != r) continue;
            std::swap(*it, free_slots.back());
            return true;
        }
        return false;
    }

    int32_t descriptor(int slot, int proj) const {
        const auto& g = gpu.at(slot);
        return (int32_t)((g.offset[proj] << 4) | (uint32_t)(proj ? g.rate.down : g.rate.up));
    }

    void assign(int slot, Rate r) {
        auto& g = gpu.at(slot);
        if (!r.supported() || (slot < main_slots && r != g.rate))
            nc_exl3_fail("incompatible variable-rate VRAM slot");
        g.rate = r;
    }

    static void set_rate(uint8_t* dst, Rate r) {
        dst[0] = (uint8_t)r.up;
        dst[1] = (uint8_t)r.down;
    }
    static Rate read_rate(const uint8_t* src) { return {src[0], src[1]}; }

    static void pack(const SafetensorsStore& st, const NemoChonkConfig& cfg, const std::string& base,
                     uint8_t* dst, Rate r) {
        set_rate(dst, r);
        nc_exl3_pack_expert(st, cfg, base, dst + w_off, dst + header,
                            dst + w_off + unit * r.up, dst + header + scales, r.up, r.down);
    }
};
} // namespace xe2
