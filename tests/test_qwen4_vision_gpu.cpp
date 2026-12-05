#include "l0_runtime.hpp"
#include "qwen4_vision.hpp"

#include <fstream>
#include <iostream>
#include <iterator>

int main(int argc, char** argv) {
    if (argc < 5 || argc % 2 == 0) {
        std::cerr << "usage: test_qwen4_vision_gpu KERNELS CHECKPOINT IMAGE.data-url EMBEDDINGS.bf16 "
                     "[IMAGE.data-url EMBEDDINGS.bf16 ...]\n";
        return 2;
    }
    try {
        xe2::L0Runtime runtime;
        xe2::Qwen4VisionEncoder encoder(runtime, argv[1], argv[2]);
        for (int i = 3; i < argc; i += 2) {
            std::ifstream input(argv[i]);
            if (!input) throw std::runtime_error(std::string("Cannot open ") + argv[i]);
            std::string url((std::istreambuf_iterator<char>(input)), {});
            auto result = encoder.encode(url);
            std::ofstream output(argv[i + 1], std::ios::binary);
            if (!output.write(reinterpret_cast<const char*>(result.embeddings.data()),
                              result.embeddings.size() * sizeof(uint16_t)))
                throw std::runtime_error(std::string("Cannot write ") + argv[i + 1]);
            std::cout << argv[i + 1] << " " << result.rows << " x 2048, grid " << result.grid_h << " x "
                      << result.grid_w << "\n";
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
