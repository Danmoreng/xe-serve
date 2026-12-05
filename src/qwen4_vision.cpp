#include "qwen4_vision.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace xe2 {
namespace {

constexpr size_t max_image_url = 12 * 1024 * 1024;
constexpr int max_image_rows = 1024;

struct Socket {
    int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    ~Socket() { if (fd >= 0) ::close(fd); }
    Socket() = default;
    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;
};

void transfer(int fd, void* buffer, size_t size, bool write) {
    auto* bytes = static_cast<char*>(buffer);
    while (size) {
        ssize_t count = write ? ::send(fd, bytes, size, MSG_NOSIGNAL) : ::recv(fd, bytes, size, 0);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) throw std::runtime_error("Vision encoder socket transfer failed");
        bytes += count;
        size -= (size_t)count;
    }
}

} // namespace

Qwen4Image encode_qwen4_image(const std::string& path, const std::string& data_url) {
    if (!data_url.starts_with("data:image/") || data_url.size() > max_image_url)
        throw std::runtime_error("Vision requires a base64 image data URL of at most 12 MiB");
    Socket socket;
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (socket.fd < 0 || path.empty() || path.size() >= sizeof(addr.sun_path))
        throw std::runtime_error("Invalid vision encoder socket");
    std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
    const timeval timeout{60, 0};
    setsockopt(socket.fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    setsockopt(socket.fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
    if (::connect(socket.fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0)
        throw std::runtime_error("Vision encoder is unavailable");
    auto length = static_cast<uint32_t>(data_url.size());
    transfer(socket.fd, &length, sizeof(length), true);
    transfer(socket.fd, const_cast<char*>(data_url.data()), data_url.size(), true);

    std::array<int32_t, 4> header{};
    transfer(socket.fd, header.data(), sizeof(header), false);
    if (header[0] != 0) {
        if (header[1] < 1 || header[1] > 256)
            throw std::runtime_error("Invalid vision encoder response");
        std::string message(header[1], '\0');
        transfer(socket.fd, message.data(), message.size(), false);
        throw std::runtime_error(message);
    }
    Qwen4Image image;
    image.rows = header[1];
    image.grid_h = header[2];
    image.grid_w = header[3];
    if (image.rows < 1 || image.rows > max_image_rows ||
        image.grid_h < 1 || image.grid_w < 1 || image.grid_h > max_image_rows ||
        image.grid_w > max_image_rows || image.grid_h * image.grid_w != image.rows)
        throw std::runtime_error("Invalid Qwen4 image grid from vision encoder");
    transfer(socket.fd, image.digest.data(), image.digest.size(), false);
    image.embeddings.resize((size_t)image.rows * Qwen4VisionPrompt::hidden_size);
    transfer(socket.fd, image.embeddings.data(), image.embeddings.size() * sizeof(uint16_t), false);
    return image;
}

Qwen4VisionPrompt expand_qwen4_images(std::vector<int32_t>& tokens,
                                     std::vector<Qwen4Image> images, int max_seq) {
    Qwen4VisionPrompt prompt;
    std::vector<int32_t> expanded;
    expanded.reserve(tokens.size());
    size_t image_index = 0;
    int64_t total = tokens.size();
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] != Qwen4VisionPrompt::image_token) {
            expanded.push_back(tokens[i]);
            continue;
        }
        if (image_index >= images.size() || i == 0 || i + 1 >= tokens.size() ||
            tokens[i - 1] != Qwen4VisionPrompt::vision_start ||
            tokens[i + 1] != Qwen4VisionPrompt::vision_end)
            throw std::runtime_error("Image marker does not match the chat's image data");
        auto& image = images[image_index++];
        total += image.rows - 1;
        if (total >= max_seq) throw std::runtime_error("Prompt with image tokens exceeds context");
        auto start = static_cast<int>(expanded.size());
        expanded.insert(expanded.end(), image.rows, Qwen4VisionPrompt::image_token);
        prompt.images.push_back({start, std::move(image)});
    }
    if (image_index != images.size()) throw std::runtime_error("Image marker missing from rendered chat");
    tokens.swap(expanded);
    return prompt;
}

std::vector<int> Qwen4VisionPrompt::rope_positions(int max_seq) const {
    std::vector<int> positions((size_t)max_seq * 3);
    int index = 0;
    int position = 0;
    auto append_text = [&](int end) {
        for (; index < end; ++index, ++position)
            std::fill_n(positions.data() + (size_t)index * 3, 3, position);
    };
    for (const auto& span : images) {
        append_text(span.start);
        const auto& image = span.image;
        for (int row = 0; row < image.rows; ++row, ++index) {
            auto* axes = positions.data() + (size_t)index * 3;
            axes[0] = position;
            axes[1] = position + row / image.grid_w;
            axes[2] = position + row % image.grid_w;
        }
        position += std::max(image.grid_h, image.grid_w);
    }
    append_text(max_seq);
    return positions;
}

const uint16_t* Qwen4VisionPrompt::embedding_at(int position) const {
    auto it = std::upper_bound(images.begin(), images.end(), position,
                               [](int index, const Qwen4ImageSpan& span) { return index < span.start; });
    if (it == images.begin()) return nullptr;
    const auto& span = *--it;
    int row = position - span.start;
    return row < span.image.rows ? span.image.embeddings.data() + (size_t)row * hidden_size : nullptr;
}

std::vector<Qwen4ImageKey> Qwen4VisionPrompt::image_keys() const {
    std::vector<Qwen4ImageKey> keys;
    keys.reserve(images.size());
    for (const auto& span : images)
        keys.push_back({span.start, span.image.grid_h, span.image.grid_w, span.image.digest});
    return keys;
}

} // namespace xe2
