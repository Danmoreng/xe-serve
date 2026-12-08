cmake_minimum_required(VERSION 3.20)
project(xe_serve VERSION 0.10.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)

add_executable(xe-serve
    src/l0_runtime.cpp
    src/safetensors.cpp
    src/checkpoint_inspect.cpp
    src/tokenizer.cpp
    src/http_server.cpp
    src/structured_output.cpp
    src/gemma4_model.cpp
    src/gemma4_dflash.cpp
    src/gemma4_mtp.cpp
    src/llama_model.cpp
    src/qwen3_hybrid_model.cpp
    src/qwen3_dflash2.cpp
    src/qwen4_model.cpp
    src/qwen4_vision.cpp
    src/qwen4_dflash2.cpp
    src/inkling2_model.cpp
    src/inkling2_dspark.cpp
    src/main.cpp
)
target_include_directories(xe-serve PRIVATE src)
target_compile_options(xe-serve PRIVATE -O3 -Wall -Wextra)
target_link_libraries(xe-serve PRIVATE ze_loader Threads::Threads)
