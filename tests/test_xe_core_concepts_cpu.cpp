// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only compile-time & runtime contract tests for src/xe_core/linear_desc.hpp and
// src/xe_core/engine_concepts.hpp. Zero GPU, zero Level-Zero dependency, zero vtables.
#include "qwen4_exl3.hpp"
#include "xe_core/engine_concepts.hpp"
#include "xe_core/linear_desc.hpp"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <type_traits>
#include <vector>

using namespace xe2::core;

namespace {

int g_pass = 0;
int g_fail = 0;
void check(bool ok, const char* what) {
    if (ok) ++g_pass;
    else {
        ++g_fail;
        std::printf("[FAIL] %s\n", what);
    }
}

// ---------------------------------------------------------------- XeLinear & XeExl3Part contracts
static_assert(std::is_trivially_copyable_v<XeExl3Part>);
static_assert(!std::is_polymorphic_v<XeExl3Part>);
static_assert(!std::is_polymorphic_v<XeLinear>);
static_assert(std::is_same_v<xe2::Q4Exl3Part, XeExl3Part>, "Q4Exl3Part must alias XeExl3Part");

constexpr XeLinear make_i8_row_vnni() {
    XeLinear l;
    l.bits = 8;
    l.group_size = 0;
    l.had_block = 0;
    return l;
}
constexpr XeLinear make_i8_g32_vnni(void* scales) {
    XeLinear l;
    l.bits = 8;
    l.group_size = 32;
    l.had_block = 0;
    l.s_g32 = scales;
    return l;
}
constexpr XeLinear make_i8_g128_tier() {
    XeLinear l;
    l.bits = 8;
    l.group_size = 128;
    l.had_block = 0;
    return l;
}
constexpr XeLinear make_i8_had128_tier() {
    XeLinear l;
    l.bits = 8;
    l.group_size = 0;
    l.had_block = 128;
    return l;
}

static_assert(xe_linear_is_vnni_row_i8(make_i8_row_vnni()));
static_assert(!xe_linear_is_i8_tier(make_i8_row_vnni()));
static_assert(xe_linear_is_vnni_hc_i8(make_i8_row_vnni()));

static_assert(xe_linear_is_i8_tier(make_i8_g128_tier()));
static_assert(!xe_linear_is_vnni_row_i8(make_i8_g128_tier()));
static_assert(!xe_linear_is_vnni_hc_i8(make_i8_g128_tier()));

static_assert(xe_linear_is_i8_tier(make_i8_had128_tier()));
static_assert(!xe_linear_is_vnni_row_i8(make_i8_had128_tier()));
static_assert(!xe_linear_is_vnni_hc_i8(make_i8_had128_tier()));

static_assert(!xe_linear_is_i8_tier(XeLinear{}));
static_assert(!xe_linear_is_vnni_row_i8(XeLinear{}));
static_assert(!xe_linear_is_vnni_g32_i8(XeLinear{}));

// ---------------------------------------------------------------- Engine concepts (positive & negative)
struct EmptyType {};

struct MissingTopk {
    void forward_batch(const int*, const int*, int, int*) {}
    void read_all_logits(float*, int) {}
};

struct SerialOnly {
    void forward_batch(const int*, const int*, int, int*, bool = true, float* = nullptr) {}
    void read_topk_logits(int, int, float*, int*) {}
    void read_all_logits(float*, int) {}
};

struct BatchEngine : SerialOnly {
    void prefill_slot(int, const int*, const int*, int, int*, bool = true, float* = nullptr) {}
    void decode_slots(int, const int*, const int*, const int*, int*, float* = nullptr) {}
};

struct DFlashTarget : SerialOnly {
    void enable_dflash_taps(const std::vector<int>&) {}
};

struct AuxTapTarget : SerialOnly {
    void enable_aux_taps(const std::vector<int>&) {}
};

struct GenericTapTarget : SerialOnly {
    void enable_taps(const std::vector<int>&) {}
};

struct SnapEngine : SerialOnly {
    struct Snap {};
    Snap capture_prefix_snapshot() { return {}; }
    void restore_prefix_snapshot(const Snap&) {}
};

struct EntryEngine : SerialOnly {
    struct Entry {};
    std::shared_ptr<Entry> capture_prefix_entry(const std::vector<int32_t>&, bool) { return {}; }
    void restore_prefix_entry(const Entry&) {}
};

struct T2Engine : SerialOnly {
    struct Hit {};
    void t2_capture(const std::vector<int>&) {}
    Hit t2_restore(const std::vector<int>&, int) { return {}; }
};

struct NonPrefixEngine : SerialOnly {
    void reset_state() {}
};

// Negative checks
static_assert(!SerialEngineLike<EmptyType>);
static_assert(!SerialEngineLike<MissingTopk>);
static_assert(!BatchEngineLike<SerialOnly>);
static_assert(!SpecTargetLike<SerialOnly>);
static_assert(!SpecTargetLike<BatchEngine>);
static_assert(!PrefixSnapshotLike<NonPrefixEngine>);
static_assert(!PrefixEntryLike<NonPrefixEngine>);
static_assert(!PrefixCacheableLike<NonPrefixEngine>);
static_assert(!PrefixCacheableLike<EmptyType>);

// Positive checks
static_assert(SerialEngineLike<SerialOnly>);
static_assert(SerialEngineLike<BatchEngine>);
static_assert(BatchEngineLike<BatchEngine>);
static_assert(SpecTargetLike<DFlashTarget>);
static_assert(SpecTargetLike<AuxTapTarget>);
static_assert(SpecTargetLike<GenericTapTarget>);
static_assert(PrefixSnapshotLike<SnapEngine>);
static_assert(PrefixCacheableLike<SnapEngine>);
static_assert(!PrefixEntryLike<SnapEngine>);
static_assert(PrefixEntryLike<EntryEngine>);
static_assert(PrefixCacheableLike<EntryEngine>);
static_assert(!PrefixSnapshotLike<EntryEngine>);
static_assert(PrefixCacheableLike<T2Engine>);

// Zero vtables on all mock/concept carriers
static_assert(!std::is_polymorphic_v<SerialOnly>);
static_assert(!std::is_polymorphic_v<BatchEngine>);
static_assert(!std::is_polymorphic_v<DFlashTarget>);
static_assert(!std::is_polymorphic_v<SnapEngine>);
static_assert(!std::is_polymorphic_v<EntryEngine>);
static_assert(!std::is_polymorphic_v<T2Engine>);

template <SerialEngineLike E>
void invoke_serial_smoke(E& e, int* out_tok, float* out_val, int* out_idx, float* dst) {
    const int tok = 1;
    const int pos = 0;
    e.forward_batch(&tok, &pos, 1, out_tok);
    e.read_topk_logits(1, 1, out_val, out_idx);
    e.read_all_logits(dst, 1);
}

}  // namespace

int main() {
    int dummy_scale = 0;
    const XeLinear g32 = make_i8_g32_vnni(&dummy_scale);
    check(xe_linear_is_vnni_g32_i8(g32), "XeLinear g32 VNNI recognized when s_g32 != nullptr");
    check(xe_linear_is_vnni_hc_i8(g32), "XeLinear g32 VNNI satisfies vnni_hc");
    check(!xe_linear_is_i8_tier(g32), "XeLinear g32 VNNI never aliases checkpoint i8 tier");

    XeLinear g32_no_scale;
    g32_no_scale.bits = 8;
    g32_no_scale.group_size = 32;
    g32_no_scale.s_g32 = nullptr;
    check(!xe_linear_is_vnni_g32_i8(g32_no_scale), "XeLinear g32 without s_g32 rejected by vnni_g32");
    check(xe_linear_is_i8_tier(g32_no_scale), "XeLinear group_size != 0 without s_g32 is i8 tier");

    XeLinear def;
    check(def.bits == 16 && def.K == 0 && def.N == 0 && !def.is_exl3 && def.exl3_parts.empty(),
          "XeLinear default state matches BF16 empty descriptor");
    def.exl3_parts.push_back(XeExl3Part{8, 128, 128, 0, nullptr, nullptr, nullptr});
    check(def.exl3_parts.size() == 1 && def.exl3_parts[0].bits2 == 8, "XeLinear holds XeExl3Part vector");

    SerialOnly eng;
    int out_tok = 0, out_idx = 0;
    float out_val = 0.0f, dst = 0.0f;
    invoke_serial_smoke(eng, &out_tok, &out_val, &out_idx, &dst);

    std::printf("test_xe_core_concepts_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
