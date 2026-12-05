#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe2 {

struct TensorView {
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    std::string dtype;
    std::vector<int64_t> shape;
};

class SafetensorsStore {
    struct MappedFile {
        int fd = -1;
        void* base = nullptr;
        size_t size = 0;
    };
    std::vector<MappedFile> files_;
    std::unordered_map<std::string, TensorView> tensors_;

public:
    SafetensorsStore() = default;
    ~SafetensorsStore();
    SafetensorsStore(const SafetensorsStore&) = delete;
    SafetensorsStore& operator=(const SafetensorsStore&) = delete;

    void open_dir(const std::string& model_dir);
    void open_file(const std::string& file_path);
    void close_all();
    void drop_pages() const;
    bool has(const std::string& name) const { return tensors_.count(name) > 0; }
    const TensorView& get(const std::string& name) const;
    const auto& tensors() const { return tensors_; }
    size_t num_tensors() const { return tensors_.size(); }
};

} // namespace xe2
