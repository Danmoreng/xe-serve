cmake_minimum_required(VERSION 3.20)
project(xe_serve VERSION 0.12.0 LANGUAGES CXX)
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

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_qwen3_tp_gpu.cpp")
    add_executable(test_qwen3_tp_gpu EXCLUDE_FROM_ALL
        tests/test_qwen3_tp_gpu.cpp
        src/qwen3_hybrid_model.cpp
        src/qwen4_model.cpp
        src/safetensors.cpp
        src/l0_runtime.cpp
    )
    target_include_directories(test_qwen3_tp_gpu PRIVATE src)
    target_compile_options(test_qwen3_tp_gpu PRIVATE -O3 -Wall -Wextra)
    target_link_libraries(test_qwen3_tp_gpu PRIVATE ze_loader Threads::Threads)
endif()

# CPU-only unit test for runtime PEFT LoRA loading/validation/reference math (no GPU, no Level Zero).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_qwen4_lora_cpu.cpp")
    add_executable(test_qwen4_lora_cpu EXCLUDE_FROM_ALL
        tests/test_qwen4_lora_cpu.cpp
        src/safetensors.cpp
    )
    target_include_directories(test_qwen4_lora_cpu PRIVATE src)
    target_compile_options(test_qwen4_lora_cpu PRIVATE -O2 -Wall -Wextra)
    target_compile_definitions(test_qwen4_lora_cpu PRIVATE XE_SAFETENSORS_CPU_ONLY)
endif()

# CPU-only NemotronH stage-1 tests (config parser, reference math, tensor map). No GPU, no Level Zero.
foreach(nh_test test_nemotron_h_config_cpu test_nemotron_h_ref_cpu)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/${nh_test}.cpp")
        add_executable(${nh_test} EXCLUDE_FROM_ALL tests/${nh_test}.cpp)
        target_include_directories(${nh_test} PRIVATE src)
        target_compile_options(${nh_test} PRIVATE -O2 -Wall -Wextra)
    endif()
endforeach()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nemotron_h_layout_cpu.cpp")
    add_executable(test_nemotron_h_layout_cpu EXCLUDE_FROM_ALL tests/test_nemotron_h_layout_cpu.cpp src/safetensors.cpp)
    target_include_directories(test_nemotron_h_layout_cpu PRIVATE src)
    target_compile_options(test_nemotron_h_layout_cpu PRIVATE -O2 -Wall -Wextra)
    target_compile_definitions(test_nemotron_h_layout_cpu PRIVATE XE_SAFETENSORS_CPU_ONLY)
endif()

# NemotronH routed relu^2 expert kernels on one GPU (synthetic xebit4_mixed weights; needs Level Zero and a kernel dir).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nemotron_h_moe_gpu.cpp")
    add_executable(test_nemotron_h_moe_gpu EXCLUDE_FROM_ALL tests/test_nemotron_h_moe_gpu.cpp src/l0_runtime.cpp)
    target_include_directories(test_nemotron_h_moe_gpu PRIVATE src)
    target_compile_options(test_nemotron_h_moe_gpu PRIVATE -O2 -Wall -Wextra)
    target_link_libraries(test_nemotron_h_moe_gpu PRIVATE ze_loader Threads::Threads)
endif()
