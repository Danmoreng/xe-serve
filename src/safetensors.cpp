#include "safetensors.hpp"
#include "json_mini.hpp"
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace xe2 {

namespace {
size_t dtype_itemsize(const std::string& dt) {
    if (dt == "F32" || dt == "I32" || dt == "U32") return 4;
    if (dt == "BF16" || dt == "F16" || dt == "I16" || dt == "U16") return 2;
    if (dt == "I8" || dt == "U8" || dt == "F8_E4M3" || dt == "F8_E5M2" || dt == "BOOL") return 1;
    if (dt == "F64" || dt == "I64" || dt == "U64") return 8;
    throw std::runtime_error("Unsupported safetensors dtype: " + dt);
}
} // namespace

SafetensorsStore::~SafetensorsStore() { close_all(); }

void SafetensorsStore::drop_pages() const {
    for (auto& mf : files_) {
        if (mf.base && mf.base != MAP_FAILED) {
            madvise(mf.base, mf.size, MADV_DONTNEED);
        }
    }
}

void SafetensorsStore::close_all() {
    const bool evict = (std::getenv("XE_EVICT_WEIGHTS") != nullptr);
    for (auto& mf : files_) {
        if (mf.base && mf.base != MAP_FAILED) {
            if (evict) madvise(mf.base, mf.size, MADV_DONTNEED);
            munmap(mf.base, mf.size);
        }
        if (mf.fd >= 0) {
            if (evict) posix_fadvise(mf.fd, 0, 0, POSIX_FADV_DONTNEED);
            close(mf.fd);
        }
    }
    files_.clear();
    tensors_.clear();
}

void SafetensorsStore::open_dir(const std::string& model_dir) {
    close_all();
    std::vector<std::string> shards;
    std::string index_path = model_dir + "/model.safetensors.index.json";
    std::ifstream idx_in(index_path);
    if (idx_in) {
        std::string txt((std::istreambuf_iterator<char>(idx_in)), std::istreambuf_iterator<char>());
        JsonVal j = JsonParser::parse(txt);
        std::set<std::string> uniq;
        for (const auto& kv : j.at("weight_map").obj) {
            uniq.insert(kv.second.as_str());
        }
        for (const auto& s : uniq) shards.push_back(model_dir + "/" + s);
    } else {
        shards.push_back(model_dir + "/model.safetensors");
    }

    for (const auto& path : shards) open_file(path);
}

void SafetensorsStore::open_file(const std::string& path) {
    {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open safetensors shard: " + path);
        struct stat st{};
        if (fstat(fd, &st) != 0) { close(fd); throw std::runtime_error("fstat failed: " + path); }
        if (st.st_size < 8) { close(fd); throw std::runtime_error("Truncated safetensors (<8 B): " + path); }
        size_t fsz = (size_t)st.st_size;
        void* base = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) { close(fd); throw std::runtime_error("mmap failed: " + path); }
        madvise(base, fsz, MADV_SEQUENTIAL);
        files_.push_back({path, fd, base, fsz});

        const uint8_t* ptr = static_cast<const uint8_t*>(base);
        uint64_t hlen = 0;
        std::memcpy(&hlen, ptr, 8);
        if (hlen > fsz - 8) {
            throw std::runtime_error("Corrupt safetensors header length in " + path);
        }
        JsonVal hdr = JsonParser::parse(reinterpret_cast<const char*>(ptr + 8), (size_t)hlen);
        const uint8_t* data_base = ptr + 8 + hlen;
        const uint64_t data_sz = (uint64_t)(fsz - 8 - hlen);

        for (const auto& kv : hdr.obj) {
            if (kv.first == "__metadata__") continue;
            const auto& info = kv.second;
            TensorView tv;
            tv.dtype = info.at("dtype").as_str();
            size_t item_sz = dtype_itemsize(tv.dtype);

            size_t numel = 1;
            for (const auto& d : info.at("shape").arr) {
                int64_t dim = d.as_int();
                if (dim < 0) throw std::runtime_error("Negative shape dim in tensor: " + kv.first);
                if (dim > 0 && numel > std::numeric_limits<size_t>::max() / (size_t)dim) {
                    throw std::runtime_error("Shape overflow in tensor: " + kv.first);
                }
                numel *= (size_t)dim;
                tv.shape.push_back(dim);
            }
            if (numel > std::numeric_limits<size_t>::max() / item_sz) {
                throw std::runtime_error("Byte size overflow in tensor: " + kv.first);
            }
            size_t expected_bytes = numel * item_sz;

            const auto& offs = info.at("data_offsets").arr;
            if (offs.size() != 2) {
                throw std::runtime_error("Invalid data_offsets array size in tensor: " + kv.first);
            }
            int64_t off0_s = offs[0].as_int();
            int64_t off1_s = offs[1].as_int();
            if (off0_s < 0 || off1_s < off0_s || (uint64_t)off1_s > data_sz) {
                throw std::runtime_error("Out-of-bounds data_offsets in tensor: " + kv.first);
            }
            uint64_t off0 = (uint64_t)off0_s;
            uint64_t off1 = (uint64_t)off1_s;
            tv.data = data_base + off0;
            tv.nbytes = (size_t)(off1 - off0);
            tv.file_idx = (uint32_t)(files_.size() - 1);
            tv.file_off = 8 + hlen + off0;
            if (tv.nbytes != expected_bytes) {
                throw std::runtime_error("Byte size mismatch in tensor " + kv.first +
                                         ": offsets=" + std::to_string(tv.nbytes) +
                                         " expected=" + std::to_string(expected_bytes));
            }
            auto [it, inserted] = tensors_.emplace(kv.first, std::move(tv));
            if (!inserted) {
                throw std::runtime_error("Duplicate tensor across shards: " + kv.first);
            }
        }
    }
}

const TensorView& SafetensorsStore::get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("Missing tensor in safetensors: " + name);
    return it->second;
}

} // namespace xe2
