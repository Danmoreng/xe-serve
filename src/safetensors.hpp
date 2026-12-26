// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe2 {

class L0Runtime;

struct TensorView {
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    std::string dtype;
    std::vector<int64_t> shape;
    uint32_t file_idx = 0;   // shard index: SafetensorsStore::file_path(file_idx)
    uint64_t file_off = 0;   // absolute byte offset of the tensor data inside that shard (8 + header length + data_offsets[0])
};

class SafetensorsStore {
    struct MappedFile {
        std::string path;
        int fd = -1;
        void* base = nullptr;
        size_t size = 0;
    };
    std::vector<MappedFile> files_;
    std::unordered_map<std::string, TensorView> tensors_;
    std::unordered_map<std::string, std::string> metadata_;
    std::vector<std::function<void(void*)>> virtuals_;

    struct FileByteRange {
        uint32_t file_idx = 0;
        uint64_t begin = 0;
        uint64_t end = 0;
    };
    const std::function<void(void*)>& virtual_fill(const TensorView& tv) const;
    std::vector<FileByteRange> prefix_ranges(const std::string& prefix, uint64_t merge_gap = (1ULL << 20)) const;

public:
    SafetensorsStore() = default;
    ~SafetensorsStore();
    SafetensorsStore(const SafetensorsStore&) = delete;
    SafetensorsStore& operator=(const SafetensorsStore&) = delete;

    void open_dir(const std::string& model_dir);
    void open_file(const std::string& file_path);
    void close_all();
    void drop_pages() const;
    // Evicts only the pages backing tensors whose names start with `prefix` (both this store's
    // mappings and the shared page-cache copy). Used by layer-pipelined EXL3 loads so a next-layer
    // prefetch already in flight is never dropped.
    void drop_pages_prefix(const std::string& prefix) const;
    // Non-blocking OS page-cache readahead hint (POSIX_FADV_WILLNEED) for every byte range matching `prefix`.
    // Zero threads, zero temporary buffers, no-op cost when warm.
    void advise_prefix_willneed(const std::string& prefix) const;
    // Sequentially warms the page-cache ranges backing every tensor whose name starts with `prefix`.
    // Large contiguous ranges are split across a small number of pread workers; bytes are discarded
    // after the read, leaving the existing mmap views zero-copy. This is a load-time hint/prefetch,
    // never a format or geometry contract.
    void prefetch_prefix(const std::string& prefix, int max_threads = 4) const;

    // Virtual tensor: registered under `name`, its nbytes are produced on demand by `fill` (a decoded or renamed view
    // of stored tensors). upload(), read_host() and read_tensor() serve it like a stored tensor; data is null.
    static constexpr uint32_t kVirtualFile = UINT32_MAX;
    static bool is_virtual(const TensorView& tv) { return tv.file_idx == kVirtualFile; }
    void add_virtual(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape, size_t nbytes,
                     std::function<void(void*)> fill);

    // Bounded-RAM streaming uploader for large resident tensors. Two aligned 16 MiB host banks alternate
    // pread() (O_DIRECT when the file system accepts it, POSIX_FADV_DONTNEED on buffered fallback) with
    // the previous bank's H2D copy, so checkpoint bytes never pass through the demand-paged mmap or the
    // host page cache as an unbounded resident footprint. The stream owns its banks; upload() returns
    // after the tensor's final DMA has completed.
    class H2DStream {
    public:
        static constexpr size_t kChunkBytes = 16ULL << 20;
        static constexpr size_t kMinStreamBytes = 4ULL << 20;

        explicit H2DStream(L0Runtime& l0);
        ~H2DStream();
        H2DStream(const H2DStream&) = delete;
        H2DStream& operator=(const H2DStream&) = delete;

        void upload(const SafetensorsStore& st, const TensorView& tv, void* dst_dev);
        // O_DIRECT/bounded-page-cache variant of read_tensor() for cold expert-tier fills.
        void read_host(const SafetensorsStore& st, const TensorView& tv, void* dst_host);

    private:
        struct Fds { int dir = -1, buf = -1; };
        static constexpr size_t kIoAlign = 4096;
        static constexpr size_t kStageCap = kChunkBytes + kIoAlign;

        L0Runtime& l0_;
        uint8_t* stage_[2] = {nullptr, nullptr};
        bool imported_[2] = {false, false};
        bool direct_ok_ = true;
        std::unordered_map<std::string, Fds> fds_;

        void ensure_stage();
        const Fds& fds_for(const SafetensorsStore& st, uint32_t file_idx);
    };

    // Convenience one-tensor form. Callers that upload several large tensors should keep one H2DStream
    // alive across the load and call stream.upload() so the pinned/aligned banks and shard fds are reused.
    void h2d_from_tensor(L0Runtime& l0, const TensorView& tv, void* dst_dev) const;
    void read_tensor(const TensorView& tv, void* dst_host) const;

    bool has(const std::string& name) const { return tensors_.count(name) > 0; }
    const TensorView& get(const std::string& name) const;
    const auto& tensors() const { return tensors_; }
    size_t num_tensors() const { return tensors_.size(); }
    size_t num_files() const { return files_.size(); }
    const std::unordered_map<std::string, std::string>& metadata() const { return metadata_; }
    const std::string& file_path(uint32_t idx) const { return files_.at(idx).path; }
};

enum class QuantFormatTag : uint8_t { Unknown = 0, Native = 1, Exl3Mul1 = 2, XeFitqV4 = 3, XeFitqV4p1 = 4 };

inline constexpr bool is_kroq_format_tag(QuantFormatTag tag) noexcept {
    return tag == QuantFormatTag::XeFitqV4 || tag == QuantFormatTag::XeFitqV4p1;
}

struct XeFitqDetectResult {
    QuantFormatTag tag = QuantFormatTag::Unknown;
    uint32_t wire_ver_u32 = 0;    // 40 or 41 (KRQ1 wire_ver=1 normalizes to 41)
    bool has_zipf_lmhead = false; // any *.kroq*_zipf.header ("KRZ1") or *.xefitq_v4p1_zipf.header ("XEZ4")
    bool zeroslm_3600 = false;    // 0 B warped_lut_s8 when true
    bool is_canonical_kroq = false; // true when canonical KRQ1/KRZ1 headers detected
    std::string wire_magic;       // "KRQ1", "KRZ1", "XEV4", or "XEZ4"
    std::string error;            // non-empty on fail-closed conflict
    bool ok() const noexcept { return error.empty(); }
};

inline const char* quant_format_display_name(const XeFitqDetectResult& r) noexcept {
    switch (r.tag) {
        case QuantFormatTag::XeFitqV4p1:
            if (r.is_canonical_kroq) return r.has_zipf_lmhead ? "KroQ (KRQ1+KRZ1)" : "KroQ (KRQ1)";
            return r.has_zipf_lmhead ? "KroQ (XEV4+XEZ4 compat)" : "KroQ (XEV4 compat)";
        case QuantFormatTag::XeFitqV4:
            return "KroQ (XEV4 v4.0 compat)";
        case QuantFormatTag::Exl3Mul1:
            return "EXL3 (mul1)";
        case QuantFormatTag::Native:
            return "Native";
        default:
            return "Unknown";
    }
}

XeFitqDetectResult detect_xefitq_format(const SafetensorsStore& st);
XeFitqDetectResult detect_xefitq_format_or_throw(const SafetensorsStore& st);

} // namespace xe2
