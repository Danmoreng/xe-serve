cmake_minimum_required(VERSION 3.20)
project(xe_serve VERSION 0.20.1 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(CheckCXXCompilerFlag)

option(XE_USE_PCH "Use precompiled headers to accelerate C++ builds" ON)
option(XE_SERVE_USE_PCH "Use precompiled headers to accelerate C++ builds" ON)
option(XE_SERVE_USE_CCACHE "Use ccache or sccache compiler launcher when available" ON)
option(XE_SERVE_USE_FAST_LINKER "Use mold or lld linker when available" ON)
option(XE_SERVE_LTO "Enable interprocedural optimization (LTO) for release builds" OFF)
option(XE_SERVE_REALTIME "Enable the MiniCPM-o WebSocket endpoint (Linux, header-only Boost.Beast)" OFF)

set(XE_SERVE_PCH_ENABLED OFF)
if(XE_USE_PCH AND XE_SERVE_USE_PCH)
    set(XE_SERVE_PCH_ENABLED ON)
endif()

if(XE_SERVE_USE_CCACHE AND NOT CMAKE_CXX_COMPILER_LAUNCHER)
    find_program(XE_CCACHE_PROGRAM ccache)
    if(XE_CCACHE_PROGRAM)
        set(XE_CCACHE_SLOPPINESS "$ENV{CCACHE_SLOPPINESS}" CACHE STRING "ccache sloppiness used for reproducible PCH cache hits")
        if(NOT XE_CCACHE_SLOPPINESS)
            set(XE_CCACHE_SLOPPINESS "pch_defines,time_macros,include_file_mtime,include_file_ctime")
        endif()
        set(CMAKE_CXX_COMPILER_LAUNCHER
            "${CMAKE_COMMAND}" "-E" "env" "CCACHE_SLOPPINESS=${XE_CCACHE_SLOPPINESS}" "${XE_CCACHE_PROGRAM}"
        )
        message(STATUS "xe-serve: using ccache (${XE_CCACHE_PROGRAM}, sloppiness=${XE_CCACHE_SLOPPINESS})")
    else()
        find_program(XE_SCCACHE_PROGRAM sccache)
        if(XE_SCCACHE_PROGRAM)
            set(CMAKE_CXX_COMPILER_LAUNCHER "${XE_SCCACHE_PROGRAM}")
            message(STATUS "xe-serve: using sccache (${XE_SCCACHE_PROGRAM})")
        endif()
    endif()
endif()

set(XE_LTO_FLAG "")
if(XE_SERVE_LTO)
    check_cxx_compiler_flag("-flto=auto" XE_HAS_FLTO_AUTO)
    if(XE_HAS_FLTO_AUTO)
        set(XE_LTO_FLAG "-flto=auto")
    else()
        check_cxx_compiler_flag("-flto" XE_HAS_FLTO)
        if(XE_HAS_FLTO)
            set(XE_LTO_FLAG "-flto")
        endif()
    endif()
    if(XE_LTO_FLAG)
        message(STATUS "xe-serve: using LTO (${XE_LTO_FLAG})")
    else()
        message(WARNING "xe-serve: XE_SERVE_LTO=ON requested, but compiler does not support -flto")
    endif()
endif()

set(XE_PIPE_FLAG "")
check_cxx_compiler_flag("-pipe" XE_HAS_PIPE)
if(XE_HAS_PIPE)
    set(XE_PIPE_FLAG "-pipe")
endif()

set(XE_FAST_LINKER_FLAG "")
if(XE_SERVE_USE_FAST_LINKER)
    find_program(XE_MOLD_PROGRAM mold)
    find_program(XE_LLD_PROGRAM NAMES ld.lld lld)
    if(XE_MOLD_PROGRAM)
        check_cxx_compiler_flag("-fuse-ld=mold" XE_HAS_FUSE_LD_MOLD)
        if(XE_HAS_FUSE_LD_MOLD)
            set(XE_FAST_LINKER_FLAG "-fuse-ld=mold")
        endif()
    endif()
    if(NOT XE_FAST_LINKER_FLAG AND XE_LLD_PROGRAM)
        check_cxx_compiler_flag("-fuse-ld=lld" XE_HAS_FUSE_LD_LLD)
        if(XE_HAS_FUSE_LD_LLD)
            set(XE_FAST_LINKER_FLAG "-fuse-ld=lld")
        endif()
    endif()
    if(XE_FAST_LINKER_FLAG)
        message(STATUS "xe-serve: using fast linker (${XE_FAST_LINKER_FLAG})")
    endif()
endif()

find_package(Threads REQUIRED)

set(XE_SERVE_PCH_HEADERS
    <algorithm>
    <array>
    <atomic>
    <chrono>
    <cmath>
    <cstdint>
    <cstdio>
    <cstdlib>
    <cstring>
    <filesystem>
    <fstream>
    <functional>
    <limits>
    <memory>
    <mutex>
    <numeric>
    <optional>
    <stdexcept>
    <string>
    <thread>
    <unordered_map>
    <unordered_set>
    <utility>
    <vector>
    <level_zero/ze_api.h>
    <json_mini.hpp>
)

if(WIN32)
    set(XE_LEVEL_ZERO_INCLUDE_DIR "" CACHE PATH "Directory containing level_zero/ze_api.h")
    set(XE_LEVEL_ZERO_LIB "" CACHE FILEPATH "Path to ze_loader.lib")
    if(NOT XE_LEVEL_ZERO_INCLUDE_DIR AND DEFINED ENV{ONEAPI_ROOT})
        if(EXISTS "$ENV{ONEAPI_ROOT}/compiler/latest/include/level_zero/ze_api.h")
            set(XE_LEVEL_ZERO_INCLUDE_DIR "$ENV{ONEAPI_ROOT}/compiler/latest/include")
        endif()
    endif()
    if(NOT XE_LEVEL_ZERO_LIB AND DEFINED ENV{ONEAPI_ROOT})
        if(EXISTS "$ENV{ONEAPI_ROOT}/compiler/latest/lib/ze_loader.lib")
            set(XE_LEVEL_ZERO_LIB "$ENV{ONEAPI_ROOT}/compiler/latest/lib/ze_loader.lib")
        endif()
    endif()
    if(NOT XE_LEVEL_ZERO_LIB)
        set(XE_LEVEL_ZERO_LIB "ze_loader")
    endif()
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
    set(XE_WIN32_INC "${CMAKE_CURRENT_SOURCE_DIR}/src/win32_compat")
    set(XE_WIN32_FI "/FI${CMAKE_CURRENT_SOURCE_DIR}/src/platform_compat.hpp")
    set(XE_CLI_FLAGS /O2 /EHsc /utf-8 /bigobj /arch:AVX2 /Zc:lambda /W2 /DNOMINMAX /DWIN32_LEAN_AND_MEAN /D_CRT_SECURE_NO_WARNINGS /D_CRT_RAND_S ${XE_WIN32_FI})
    set(XE_HTTP_FLAGS /O2 /EHsc /utf-8 /bigobj /arch:AVX2 /Zc:lambda /W2 /DNOMINMAX /DWIN32_LEAN_AND_MEAN /D_CRT_SECURE_NO_WARNINGS /D_CRT_RAND_S ${XE_WIN32_FI})
    set(XE_ENGINE_FLAGS /O2 /EHsc /utf-8 /bigobj /arch:AVX2 /Zc:lambda /W2 /DNOMINMAX /DWIN32_LEAN_AND_MEAN /D_CRT_SECURE_NO_WARNINGS /D_CRT_RAND_S ${XE_WIN32_FI})
    set(XE_LINK_LIBS ${XE_LEVEL_ZERO_LIB} ws2_32 delayimp.lib Threads::Threads)
else()
    set(XE_CLI_FLAGS -Os -Wall -Wextra ${XE_LTO_FLAG} ${XE_PIPE_FLAG})
    set(XE_HTTP_FLAGS -O2 -Wall -Wextra ${XE_LTO_FLAG} ${XE_PIPE_FLAG})
    set(XE_ENGINE_FLAGS -O3 -Wall -Wextra ${XE_LTO_FLAG} ${XE_PIPE_FLAG})
    set(XE_LINK_LIBS ze_loader Threads::Threads)
endif()

# Dedicated -O2 and -Os object libraries give large CLI/HTTP/launcher glue TUs their own
# matching precompiled headers (zero flag-mismatch overhead and no SKIP_PRECOMPILE_HEADERS).
add_library(xe_serve_cli_os OBJECT
    src/main.cpp
)
target_include_directories(xe_serve_cli_os PRIVATE src ${XE_WIN32_INC} ${XE_LEVEL_ZERO_INCLUDE_DIR})
target_compile_options(xe_serve_cli_os PRIVATE ${XE_CLI_FLAGS})

add_library(xe_serve_http_o2 OBJECT
    src/http_server.cpp
    src/launcher_server.cpp
    src/router_server.cpp
    src/checkpoint_inspect.cpp
    src/xecores_bench.cpp
)
target_include_directories(xe_serve_http_o2 PRIVATE src ${XE_WIN32_INC} ${XE_LEVEL_ZERO_INCLUDE_DIR})
target_compile_options(xe_serve_http_o2 PRIVATE ${XE_HTTP_FLAGS})

# Longest TUs are listed first so parallel builds schedule the critical path at t=0.
add_executable(xe-serve
    $<TARGET_OBJECTS:xe_serve_cli_os>
    $<TARGET_OBJECTS:xe_serve_http_o2>
    src/qwen4_model.cpp
    src/deepseek_v41_model.cpp
    src/glm5_next_engine.cpp
    src/glm5_next_model.cpp
    src/nemochonk_model.cpp
    src/muse_glimmer_model.cpp
    src/muse_glimmer_vision.cpp
    src/minicpmo55_model.cpp
    src/minicpmo55_vision.cpp
    src/minicpmo55_audio.cpp
    src/minicpmo55_talker.cpp
    src/minicpmo55_voice.cpp
    src/minicpmo55_session.cpp
    src/cohere_asr.cpp
    src/silero_vad.cpp
    src/nemochonk_vision.cpp
    src/vision_sidecar.cpp
    src/gemma4_model.cpp
    src/qwen3_hybrid_model.cpp
    src/nemotron_h_model.cpp
    src/inkling2_model.cpp
    src/llama_model.cpp
    src/lfm3_model.cpp
    src/lfm3_dflash2.cpp
    src/hy41_model.cpp
    src/hy41_engram.cpp
    src/hy41_dfly.cpp
    src/qwen4_vision.cpp
    src/qwen4_dflash2.cpp
    src/deepseek_v41_engram.cpp
    src/qwen3_dflash2.cpp
    src/gemma4_dflash.cpp
    src/gemma4_mtp.cpp
    src/nemotron_h_dflash.cpp
    src/nemotron_h_verify.cpp
    src/inkling2_dspark.cpp
    src/tokenizer.cpp
    src/structured_output.cpp
    src/safetensors.cpp
    src/xefitq_v4_runtime.cpp
    src/l0_runtime.cpp
)
target_include_directories(xe-serve PRIVATE src ${XE_WIN32_INC} ${XE_LEVEL_ZERO_INCLUDE_DIR})
target_compile_options(xe-serve PRIVATE ${XE_ENGINE_FLAGS})
target_link_libraries(xe-serve PRIVATE ${XE_LINK_LIBS})
if(XE_SERVE_REALTIME)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "XE_SERVE_REALTIME currently requires Linux socket descriptors")
    endif()
    find_package(Boost 1.81 CONFIG QUIET)
    if(NOT TARGET Boost::headers)
        find_package(Boost 1.81 REQUIRED)
    endif()
    target_compile_definitions(xe_serve_cli_os PRIVATE XE_SERVE_REALTIME=1)
    target_compile_definitions(xe_serve_http_o2 PRIVATE XE_SERVE_REALTIME=1)
    add_library(xe_serve_realtime OBJECT src/realtime_socket.cpp src/minicpmo55_realtime.cpp)
    target_include_directories(xe_serve_realtime PRIVATE src ${XE_LEVEL_ZERO_INCLUDE_DIR})
    target_compile_definitions(xe_serve_realtime PRIVATE XE_SERVE_REALTIME=1)
    target_compile_options(xe_serve_realtime PRIVATE ${XE_HTTP_FLAGS})
    target_link_libraries(xe_serve_realtime PRIVATE Boost::headers Threads::Threads)
    target_sources(xe-serve PRIVATE $<TARGET_OBJECTS:xe_serve_realtime>)
endif()
if(WIN32)
    target_link_options(xe-serve PRIVATE /DELAYLOAD:ze_loader.dll)
endif()
if(XE_FAST_LINKER_FLAG AND NOT WIN32)
    target_link_options(xe-serve PRIVATE ${XE_FAST_LINKER_FLAG})
endif()
if(XE_LTO_FLAG AND NOT WIN32)
    target_link_options(xe-serve PRIVATE ${XE_LTO_FLAG})
endif()

# Hot inference engine TUs share the -O3 PCH; CLI (-Os) and HTTP/launcher (-O2) glue TUs
# each get a matching PCH so incremental rebuilds of src/main.cpp and src/http_server.cpp
# skip reparsing STL and Level-Zero headers.
if(XE_SERVE_PCH_ENABLED AND NOT WIN32)
    target_precompile_headers(xe-serve PRIVATE ${XE_SERVE_PCH_HEADERS})
    target_precompile_headers(xe_serve_cli_os PRIVATE ${XE_SERVE_PCH_HEADERS})
    target_precompile_headers(xe_serve_http_o2 PRIVATE ${XE_SERVE_PCH_HEADERS})
endif()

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
set(_xe_build_commit_val "unknown")
if(XE_SERVE_BUILD_COMMIT MATCHES "^[0-9a-f]+$")
    set(_xe_build_commit_val "${XE_SERVE_BUILD_COMMIT}")
endif()
# Isolate the per-commit hash in a 1-function TU (no PCH) so every commit/rebase keeps all
# 3 PCHs and all 43 object files hot in incremental builds and ccache.
set(_xe_build_commit_cpp "${CMAKE_CURRENT_BINARY_DIR}/xe_build_commit.cpp")
file(CONFIGURE OUTPUT "${_xe_build_commit_cpp}" CONTENT
"// SPDX-License-Identifier: Apache-2.0
// Generated by CMake — do not edit.
const char* xe_serve_build_commit() noexcept {
    return \"${_xe_build_commit_val}\";
}
" @ONLY)
add_library(xe_serve_build_commit OBJECT "${_xe_build_commit_cpp}")
target_compile_definitions(xe_serve_cli_os PRIVATE XE_SERVE_BUILD_COMMIT_EXTERN)
target_compile_definitions(xe_serve_http_o2 PRIVATE XE_SERVE_BUILD_COMMIT_EXTERN)
target_sources(xe-serve PRIVATE $<TARGET_OBJECTS:xe_serve_build_commit>)

option(XE_SERVE_FAULT_INJECT "Test-only fault injection hooks (never for release builds)" OFF)
if(XE_SERVE_FAULT_INJECT)
    foreach(_xe_tgt xe-serve xe_serve_cli_os xe_serve_http_o2)
        target_compile_definitions(${_xe_tgt} PRIVATE XE_SERVE_FAULT_INJECT)
    endforeach()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_muse_prefix_gpu.cpp")
    add_executable(test_muse_prefix_gpu EXCLUDE_FROM_ALL
        tests/test_muse_prefix_gpu.cpp
        src/muse_glimmer_model.cpp
        src/l0_runtime.cpp
        src/safetensors.cpp
    )
    target_include_directories(test_muse_prefix_gpu PRIVATE src)
    target_compile_options(test_muse_prefix_gpu PRIVATE -O2 -Wall -Wextra -Werror)
    target_link_libraries(test_muse_prefix_gpu PRIVATE ze_loader Threads::Threads)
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

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_glm53_gpu.cpp")
    add_executable(test_glm53_gpu EXCLUDE_FROM_ALL
        tests/test_glm53_gpu.cpp
        src/glm5_next_model.cpp
        src/glm5_next_engine.cpp
        src/safetensors.cpp
        src/l0_runtime.cpp
    )
    target_include_directories(test_glm53_gpu PRIVATE src)
    target_compile_options(test_glm53_gpu PRIVATE -O2 -Wall -Wextra)
    target_link_libraries(test_glm53_gpu PRIVATE ze_loader Threads::Threads)
endif()

# GPU A/B test for --vision-residency. Needs a 333-tensor BF16 vision file (real, or one from
# tests/make_synth_vision_weights.py); see the file header for the command line.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_qwen4_vision_residency_gpu.cpp")
    add_executable(test_qwen4_vision_residency_gpu EXCLUDE_FROM_ALL
        tests/test_qwen4_vision_residency_gpu.cpp
        src/qwen4_vision.cpp
        src/vision_sidecar.cpp
        src/safetensors.cpp
        src/l0_runtime.cpp
        src/tokenizer.cpp
        src/structured_output.cpp
    )
    target_include_directories(test_qwen4_vision_residency_gpu PRIVATE src)
    target_compile_options(test_qwen4_vision_residency_gpu PRIVATE -O2 -Wall -Wextra)
    target_link_libraries(test_qwen4_vision_residency_gpu PRIVATE ze_loader Threads::Threads)
endif()

# Optional streaming integration check with the W4 checkpoint and a prepared voice.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_minicpmo55_session_gpu.cpp")
    add_executable(check_minicpmo55_session_gpu EXCLUDE_FROM_ALL
        tests/check_minicpmo55_session_gpu.cpp
        src/minicpmo55_model.cpp src/minicpmo55_audio.cpp src/minicpmo55_talker.cpp
        src/minicpmo55_vision.cpp src/minicpmo55_voice.cpp src/minicpmo55_session.cpp
        src/cohere_asr.cpp src/silero_vad.cpp
        src/qwen4_vision.cpp src/vision_sidecar.cpp src/tokenizer.cpp
        src/structured_output.cpp src/l0_runtime.cpp src/safetensors.cpp
    )
    target_include_directories(check_minicpmo55_session_gpu PRIVATE src ${XE_WIN32_INC} ${XE_LEVEL_ZERO_INCLUDE_DIR})
    target_compile_options(check_minicpmo55_session_gpu PRIVATE ${XE_ENGINE_FLAGS})
    target_link_libraries(check_minicpmo55_session_gpu PRIVATE ${XE_LINK_LIBS})
endif()

foreach(check check_cohere_asr_gpu check_microphone_captions_gpu)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/${check}.cpp")
        add_executable(${check} EXCLUDE_FROM_ALL
            tests/${check}.cpp src/cohere_asr.cpp src/silero_vad.cpp
            src/l0_runtime.cpp src/safetensors.cpp
        )
        target_include_directories(${check} PRIVATE src ${XE_WIN32_INC} ${XE_LEVEL_ZERO_INCLUDE_DIR})
        target_compile_options(${check} PRIVATE ${XE_ENGINE_FLAGS})
        target_link_libraries(${check} PRIVATE ${XE_LINK_LIBS})
    endif()
endforeach()

# Optional deterministic kernel and waveform checks with no LLM weights.
foreach(check check_minicpmo55_voice_gpu check_minicpmo55_token2wav_gpu)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/${check}.cpp")
        add_executable(${check} EXCLUDE_FROM_ALL
            tests/${check}.cpp
            src/minicpmo55_voice.cpp
            src/l0_runtime.cpp
            src/safetensors.cpp
        )
        target_include_directories(${check} PRIVATE src ${XE_WIN32_INC} ${XE_LEVEL_ZERO_INCLUDE_DIR})
        target_compile_options(${check} PRIVATE ${XE_ENGINE_FLAGS})
        target_link_libraries(${check} PRIVATE ${XE_LINK_LIBS})
    endif()
endforeach()

# Optional two-slot MTP and rejection check against serial, full-vocabulary logits.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_nemochonk_pair_gpu.cpp")
    add_executable(check_nemochonk_pair_gpu EXCLUDE_FROM_ALL
        tests/check_nemochonk_pair_gpu.cpp
        src/nemochonk_model.cpp
        src/qwen4_model.cpp
        src/l0_runtime.cpp
        src/safetensors.cpp
    )
    target_include_directories(check_nemochonk_pair_gpu PRIVATE src ${XE_WIN32_INC} ${XE_LEVEL_ZERO_INCLUDE_DIR})
    target_compile_options(check_nemochonk_pair_gpu PRIVATE ${XE_ENGINE_FLAGS})
    target_link_libraries(check_nemochonk_pair_gpu PRIVATE ${XE_LINK_LIBS})
endif()

# Optional single-GPU check of Nano DFlash2 prefix restoration after sliding KV wraparound.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_nemochonk_dflash_prefix_gpu.cpp")
    add_executable(check_nemochonk_dflash_prefix_gpu EXCLUDE_FROM_ALL
        tests/check_nemochonk_dflash_prefix_gpu.cpp
        src/nemochonk_model.cpp
        src/qwen4_model.cpp
        src/l0_runtime.cpp
        src/safetensors.cpp
        src/xefitq_v4_runtime.cpp
    )
    target_include_directories(check_nemochonk_dflash_prefix_gpu PRIVATE src ${XE_WIN32_INC} ${XE_LEVEL_ZERO_INCLUDE_DIR})
    target_compile_options(check_nemochonk_dflash_prefix_gpu PRIVATE ${XE_ENGINE_FLAGS})
    target_link_libraries(check_nemochonk_dflash_prefix_gpu PRIVATE ${XE_LINK_LIBS})
endif()

# GPU check of the NemoChonk Pixtral vision encoder against reference embeddings (no text model loaded).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nemochonk_vision_gpu.cpp")
    add_executable(test_nemochonk_vision_gpu EXCLUDE_FROM_ALL
        tests/test_nemochonk_vision_gpu.cpp
        src/nemochonk_vision.cpp
        src/qwen4_vision.cpp
        src/vision_sidecar.cpp
        src/safetensors.cpp
        src/l0_runtime.cpp
        src/tokenizer.cpp
        src/structured_output.cpp
    )
    target_include_directories(test_nemochonk_vision_gpu PRIVATE src)
    target_compile_options(test_nemochonk_vision_gpu PRIVATE -O2 -Wall -Wextra)
    target_link_libraries(test_nemochonk_vision_gpu PRIVATE ze_loader Threads::Threads)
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
foreach(nh_test test_nemotron_h_config_cpu test_nemotron_h_ref_cpu test_nemotron_h_dflash_cpu test_nemotron_h_cli_cpu)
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
    test_3plane_int8_attn_cpu
    test_bandwidth_drafting_cpu
    test_dspine_b16_cpu
    test_certified_lm_head_cpu
    test_q4_asymmetric_kv_cpu
    test_qwen4_swarm_scheduler_cpu
    test_gdn_bf16_sstate_cpu
    test_qwen4_layer_slice_cpu
    test_qwen4_spec_commit_cpu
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
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nvme_idle_persist_cpu.cpp")
    add_executable(test_nvme_idle_persist_cpu EXCLUDE_FROM_ALL tests/test_nvme_idle_persist_cpu.cpp)
    target_include_directories(test_nvme_idle_persist_cpu PRIVATE src)
    target_compile_options(test_nvme_idle_persist_cpu PRIVATE -O2 -Wall -Wextra -Werror)
    target_link_libraries(test_nvme_idle_persist_cpu PRIVATE Threads::Threads)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nvme_host_blob_cpu.cpp")
    add_executable(test_nvme_host_blob_cpu EXCLUDE_FROM_ALL tests/test_nvme_host_blob_cpu.cpp)
    target_include_directories(test_nvme_host_blob_cpu PRIVATE src)
    target_compile_options(test_nvme_host_blob_cpu PRIVATE -O2 -Wall -Wextra -Werror)
    target_link_libraries(test_nvme_host_blob_cpu PRIVATE Threads::Threads)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_moe_cpu_cold_cpu.cpp")
    add_executable(test_moe_cpu_cold_cpu EXCLUDE_FROM_ALL tests/test_moe_cpu_cold_cpu.cpp)
    target_include_directories(test_moe_cpu_cold_cpu PRIVATE src)
    target_compile_options(test_moe_cpu_cold_cpu PRIVATE -O2 -Wall -Wextra -Werror)
    target_link_libraries(test_moe_cpu_cold_cpu PRIVATE Threads::Threads)
endif()

# NemotronH chat template vs the checkpoint's own template (argv: model dir, tests/fixtures/nemotron_h_chat/oracle.json).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nemotron_h_chat_cpu.cpp")
    add_executable(test_nemotron_h_chat_cpu EXCLUDE_FROM_ALL tests/test_nemotron_h_chat_cpu.cpp src/tokenizer.cpp)
    target_include_directories(test_nemotron_h_chat_cpu PRIVATE src)
    target_compile_options(test_nemotron_h_chat_cpu PRIVATE -O2 -Wall -Wextra)
endif()
# CPU reference greedy generation on a real xebit4_mixed checkpoint (the oracle for the GPU engine's token ids).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/nemotron_h_ref_generate.cpp")
    add_executable(nemotron_h_ref_generate EXCLUDE_FROM_ALL tests/nemotron_h_ref_generate.cpp src/safetensors.cpp)
    target_include_directories(nemotron_h_ref_generate PRIVATE src)
    target_compile_options(nemotron_h_ref_generate PRIVATE -O2 -Wall -Wextra)
    target_compile_definitions(nemotron_h_ref_generate PRIVATE XE_SAFETENSORS_CPU_ONLY)
    target_link_libraries(nemotron_h_ref_generate PRIVATE Threads::Threads)
endif()

# NemotronH kernels on one GPU (synthetic weights; need Level Zero and a kernel dir): routed relu^2 expert chain
# (qwen4_moe_kernels) and the Mamba-2 / gated-norm / relu^2 / router decode kernels (xe2_ops).
# NemotronH speculative verify + Mamba state commit vs serial decode on the real checkpoint (GPU, model dir).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nemotron_h_verify_gpu.cpp")
    add_executable(test_nemotron_h_verify_gpu EXCLUDE_FROM_ALL tests/test_nemotron_h_verify_gpu.cpp src/l0_runtime.cpp
                   src/nemotron_h_model.cpp src/nemotron_h_verify.cpp src/safetensors.cpp)
    target_include_directories(test_nemotron_h_verify_gpu PRIVATE src)
    target_compile_options(test_nemotron_h_verify_gpu PRIVATE -O2 -Wall -Wextra)
    target_link_libraries(test_nemotron_h_verify_gpu PRIVATE ze_loader Threads::Threads)
endif()
# NemotronH multi-slot kernels against their single-sequence kernels, bit for bit (GPU, kernel dir, random inputs).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nemotron_h_slots_ops_gpu.cpp")
    add_executable(test_nemotron_h_slots_ops_gpu EXCLUDE_FROM_ALL tests/test_nemotron_h_slots_ops_gpu.cpp src/l0_runtime.cpp)
    target_include_directories(test_nemotron_h_slots_ops_gpu PRIVATE src)
    target_compile_options(test_nemotron_h_slots_ops_gpu PRIVATE -O2 -Wall -Wextra)
    target_link_libraries(test_nemotron_h_slots_ops_gpu PRIVATE ze_loader Threads::Threads)
endif()
# NemotronH XMX attention: a row gives the same bytes alone, in a block and beside other slots (GPU, kernel dir, random inputs).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nemotron_h_xmx_attn_gpu.cpp")
    add_executable(test_nemotron_h_xmx_attn_gpu EXCLUDE_FROM_ALL tests/test_nemotron_h_xmx_attn_gpu.cpp src/l0_runtime.cpp)
    target_include_directories(test_nemotron_h_xmx_attn_gpu PRIVATE src)
    target_compile_options(test_nemotron_h_xmx_attn_gpu PRIVATE -O2 -Wall -Wextra)
    target_link_libraries(test_nemotron_h_xmx_attn_gpu PRIVATE ze_loader Threads::Threads)
endif()
# NemotronH multi-slot decode (prefill_slot / decode_slots) vs serial decode on the real checkpoint (GPU, model dir).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nemotron_h_slots_gpu.cpp")
    add_executable(test_nemotron_h_slots_gpu EXCLUDE_FROM_ALL tests/test_nemotron_h_slots_gpu.cpp src/l0_runtime.cpp
                   src/nemotron_h_model.cpp src/nemotron_h_verify.cpp src/safetensors.cpp)
    target_include_directories(test_nemotron_h_slots_gpu PRIVATE src)
    target_compile_options(test_nemotron_h_slots_gpu PRIVATE -O2 -Wall -Wextra)
    target_link_libraries(test_nemotron_h_slots_gpu PRIVATE ze_loader Threads::Threads)
endif()
foreach(nh_gpu test_nemotron_h_moe_gpu test_nemotron_h_ops_gpu)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/${nh_gpu}.cpp")
        add_executable(${nh_gpu} EXCLUDE_FROM_ALL tests/${nh_gpu}.cpp src/l0_runtime.cpp)
        target_include_directories(${nh_gpu} PRIVATE src)
        target_compile_options(${nh_gpu} PRIVATE -O2 -Wall -Wextra)
        target_link_libraries(${nh_gpu} PRIVATE ze_loader Threads::Threads)
    endif()
endforeach()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_certified_lm_head_gpu.cpp")
    add_executable(bench_certified_lm_head_gpu EXCLUDE_FROM_ALL
        tests/bench_certified_lm_head_gpu.cpp
        src/l0_runtime.cpp
    )
    target_include_directories(bench_certified_lm_head_gpu PRIVATE src ${XE_WIN32_INC} ${XE_LEVEL_ZERO_INCLUDE_DIR})
    target_compile_options(bench_certified_lm_head_gpu PRIVATE -O2 -Wall -Wextra -Werror)
    target_link_libraries(bench_certified_lm_head_gpu PRIVATE ${XE_LINK_LIBS})
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_xefitq_v4_cpu.cpp")
    add_executable(test_xefitq_v4_cpu EXCLUDE_FROM_ALL tests/test_xefitq_v4_cpu.cpp src/safetensors.cpp)
    target_include_directories(test_xefitq_v4_cpu PRIVATE src)
    target_compile_options(test_xefitq_v4_cpu PRIVATE -O2 -Wall -Wextra -Wuninitialized -Werror)
    target_compile_definitions(test_xefitq_v4_cpu PRIVATE XE_SAFETENSORS_CPU_ONLY)
    target_link_libraries(test_xefitq_v4_cpu PRIVATE Threads::Threads)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_zero_wait_sampler_cpu.cpp")
    add_executable(test_zero_wait_sampler_cpu EXCLUDE_FROM_ALL tests/test_zero_wait_sampler_cpu.cpp)
    target_include_directories(test_zero_wait_sampler_cpu PRIVATE src)
    target_compile_options(test_zero_wait_sampler_cpu PRIVATE -O2 -Wall -Wextra -Wuninitialized -Werror)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_zero_wait_l0_gpu.cpp")
    add_executable(bench_zero_wait_l0_gpu EXCLUDE_FROM_ALL tests/bench_zero_wait_l0_gpu.cpp src/l0_runtime.cpp)
    target_include_directories(bench_zero_wait_l0_gpu PRIVATE src ${XE_WIN32_INC} ${XE_LEVEL_ZERO_INCLUDE_DIR})
    target_compile_options(bench_zero_wait_l0_gpu PRIVATE -O2 -Wall -Wextra -Werror)
    target_link_libraries(bench_zero_wait_l0_gpu PRIVATE ${XE_LINK_LIBS})
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_qsa_3plane_verify_gpu.cpp")
    add_executable(bench_qsa_3plane_verify_gpu EXCLUDE_FROM_ALL
        tests/bench_qsa_3plane_verify_gpu.cpp
        src/l0_runtime.cpp
    )
    target_include_directories(bench_qsa_3plane_verify_gpu PRIVATE src)
    target_compile_options(bench_qsa_3plane_verify_gpu PRIVATE -O2 -Wall -Wextra -Werror)
    target_link_libraries(bench_qsa_3plane_verify_gpu PRIVATE ze_loader Threads::Threads)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_p2p_mailbox_vs_bcs_gpu.cpp")
    add_executable(bench_p2p_mailbox_vs_bcs_gpu EXCLUDE_FROM_ALL tests/bench_p2p_mailbox_vs_bcs_gpu.cpp src/l0_runtime.cpp)
    target_include_directories(bench_p2p_mailbox_vs_bcs_gpu PRIVATE src ${XE_LEVEL_ZERO_INCLUDE_DIR})
    target_compile_options(bench_p2p_mailbox_vs_bcs_gpu PRIVATE -O2 -Wall -Wextra -Werror)
    target_link_libraries(bench_p2p_mailbox_vs_bcs_gpu PRIVATE ${XE_LINK_LIBS})
endif()
