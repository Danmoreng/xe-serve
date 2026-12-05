cmake_minimum_required(VERSION 3.20)
project(xe_serve VERSION 0.4.2 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)

add_library(xe-serve-vision STATIC
    src/qwen4_vision.cpp
    src/qwen4_vision_encoder.cpp
    src/qwen4_vision_preprocess.cpp
    src/torchvision_resize.cpp
)
target_include_directories(xe-serve-vision PUBLIC src)
target_include_directories(xe-serve-vision SYSTEM PRIVATE third_party)
target_compile_options(xe-serve-vision PRIVATE -O3 -Wall -Wextra)
target_link_libraries(xe-serve-vision PUBLIC OpenSSL::Crypto)

add_executable(xe-serve
    src/l0_runtime.cpp
    src/safetensors.cpp
    src/tokenizer.cpp
    src/http_server.cpp
    src/gemma4_model.cpp
    src/llama_model.cpp
    src/qwen3_hybrid_model.cpp
    src/qwen3_dflash2.cpp
    src/qwen4_model.cpp
    src/qwen4_dflash2.cpp
    src/inkling2_model.cpp
    src/inkling2_dspark.cpp
    src/main.cpp
)
target_include_directories(xe-serve PRIVATE src)
target_compile_options(xe-serve PRIVATE -O3 -Wall -Wextra)
target_link_libraries(xe-serve PRIVATE xe-serve-vision ze_loader Threads::Threads)

option(XE_SERVE_VISION_TESTS "Build standalone Qwen4 vision validation tools" OFF)
if(XE_SERVE_VISION_TESTS)
    add_executable(test_qwen4_vision
        tests/test_qwen4_vision.cpp src/tokenizer.cpp src/safetensors.cpp)
    target_link_libraries(test_qwen4_vision PRIVATE xe-serve-vision)
    add_executable(test_qwen4_vision_gpu
        tests/test_qwen4_vision_gpu.cpp src/l0_runtime.cpp src/safetensors.cpp)
    target_link_libraries(test_qwen4_vision_gpu PRIVATE xe-serve-vision ze_loader)
endif()
