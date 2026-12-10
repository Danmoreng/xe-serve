cmake_minimum_required(VERSION 3.20)
project(xe_serve VERSION 0.14.0 LANGUAGES CXX)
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

# Build commit for --version and /v1/capabilities. Resolved at configure time; outside a git
# checkout (Docker context, release tarball) src/version.hpp falls back to "unknown".
# Override with -DXE_SERVE_BUILD_COMMIT=<12 hex>.
if(NOT XE_SERVE_BUILD_COMMIT)
    find_package(Git QUIET)
    if(GIT_FOUND)
        execute_process(COMMAND ${GIT_EXECUTABLE} -C ${CMAKE_CURRENT_SOURCE_DIR} rev-parse --short=12 HEAD
                        OUTPUT_VARIABLE XE_SERVE_BUILD_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE
                        ERROR_QUIET RESULT_VARIABLE _xe_git_rc)
        if(NOT _xe_git_rc EQUAL 0)
            unset(XE_SERVE_BUILD_COMMIT)
        endif()
    endif()
endif()
if(XE_SERVE_BUILD_COMMIT MATCHES "^[0-9a-f]+$")
    target_compile_definitions(xe-serve PRIVATE XE_SERVE_BUILD_COMMIT="${XE_SERVE_BUILD_COMMIT}")
endif()

option(XE_SERVE_FAULT_INJECT "Test-only fault injection hooks (never for release builds)" OFF)
if(XE_SERVE_FAULT_INJECT)
    target_compile_definitions(xe-serve PRIVATE XE_SERVE_FAULT_INJECT)
endif()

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

# GPU A/B test for --vision-residency. Needs a 333-tensor BF16 vision file (real, or one from
# tests/make_synth_vision_weights.py); see the file header for the command line.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_qwen4_vision_residency_gpu.cpp")
    add_executable(test_qwen4_vision_residency_gpu EXCLUDE_FROM_ALL
        tests/test_qwen4_vision_residency_gpu.cpp
        src/qwen4_vision.cpp
        src/safetensors.cpp
        src/l0_runtime.cpp
        src/tokenizer.cpp
        src/structured_output.cpp
    )
    target_include_directories(test_qwen4_vision_residency_gpu PRIVATE src)
    target_compile_options(test_qwen4_vision_residency_gpu PRIVATE -O2 -Wall -Wextra)
    target_link_libraries(test_qwen4_vision_residency_gpu PRIVATE ze_loader Threads::Threads)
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

# CPU-only G1 grammar census and Agentic Turbo tests (no GPU, no Level Zero).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/g1_grammar_census.cpp")
    add_executable(g1_grammar_census EXCLUDE_FROM_ALL
        tools/g1_grammar_census.cpp
        src/structured_output.cpp
        src/tokenizer.cpp
    )
    target_include_directories(g1_grammar_census PRIVATE src tools)
    target_compile_options(g1_grammar_census PRIVATE -O2 -Wall -Wextra -Werror)
endif()
foreach(turbo_test test_agentic_turbo_cpu test_agentic_turbo_loop_cpu)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/${turbo_test}.cpp")
        add_executable(${turbo_test} EXCLUDE_FROM_ALL
            tests/${turbo_test}.cpp
            src/structured_output.cpp
            src/tokenizer.cpp
        )
        target_include_directories(${turbo_test} PRIVATE src tools)
        target_compile_options(${turbo_test} PRIVATE -O2 -Wall -Wextra -Werror)
    endif()
endforeach()
foreach(q4_cpu_test
    test_bandwidth_drafting_cpu
    test_dspine_b16_cpu
    test_q4_asymmetric_kv_cpu
    test_qwen4_swarm_scheduler_cpu
    test_gdn_bf16_sstate_cpu
    test_qwen4_layer_slice_cpu
    test_qwen4_pd_protocol_cpu
    test_qwen4_tp_int8_ratio_cpu
    test_xedraft_contract_cpu)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/${q4_cpu_test}.cpp")
        add_executable(${q4_cpu_test} EXCLUDE_FROM_ALL tests/${q4_cpu_test}.cpp)
        target_include_directories(${q4_cpu_test} PRIVATE src)
        target_compile_options(${q4_cpu_test} PRIVATE -O2 -Wall -Wextra -Werror)
    endif()
endforeach()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nvme_prefix_cache_cpu.cpp")
    add_executable(test_nvme_prefix_cache_cpu EXCLUDE_FROM_ALL tests/test_nvme_prefix_cache_cpu.cpp)
    target_include_directories(test_nvme_prefix_cache_cpu PRIVATE src)
    target_compile_options(test_nvme_prefix_cache_cpu PRIVATE -O2 -Wall -Wextra -Werror)
    target_link_libraries(test_nvme_prefix_cache_cpu PRIVATE Threads::Threads)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_moe_cpu_cold_cpu.cpp")
    add_executable(test_moe_cpu_cold_cpu EXCLUDE_FROM_ALL tests/test_moe_cpu_cold_cpu.cpp)
    target_include_directories(test_moe_cpu_cold_cpu PRIVATE src)
    target_compile_options(test_moe_cpu_cold_cpu PRIVATE -O2 -Wall -Wextra -Werror)
    target_link_libraries(test_moe_cpu_cold_cpu PRIVATE Threads::Threads)
endif()
