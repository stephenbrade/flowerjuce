cmake_minimum_required(VERSION 3.25)
project(sao_inference LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)

option(SAO_ENABLE_MLX "Link Apple MLX for Metal Zenon VAE (Apple Silicon macOS only)" OFF)
if(UNIX AND NOT APPLE)
    option(SAO_FETCH_ONNXRUNTIME_GPU
        "On Linux, FetchContent downloads onnxruntime-linux-x64-gpu (CUDA) instead of CPU-only. Required for whale_cli/zenon_cli --cuda."
        ON)
else()
    option(SAO_FETCH_ONNXRUNTIME_GPU
        "On Linux, FetchContent downloads onnxruntime-linux-x64-gpu (CUDA) instead of CPU-only. Ignored on other platforms."
        OFF)
endif()

# --- Dependencies ---

# ONNX Runtime
find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    PATHS
        ${ONNXRUNTIME_ROOT}/include
        /usr/local/include/onnxruntime
        /opt/homebrew/include/onnxruntime
    PATH_SUFFIXES onnxruntime
)

find_library(ONNXRUNTIME_LIBRARY
    NAMES onnxruntime
    PATHS
        ${ONNXRUNTIME_ROOT}/lib
        /usr/local/lib
        /opt/homebrew/lib
)

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
    message(STATUS "ONNX Runtime not found locally, attempting FetchContent...")

    set(ONNXRUNTIME_VERSION "1.23.2")
    if(APPLE)
        if(CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
            set(ONNXRUNTIME_PLATFORM "osx-arm64")
        else()
            set(ONNXRUNTIME_PLATFORM "osx-x86_64")
        endif()
    elseif(UNIX)
        if(SAO_FETCH_ONNXRUNTIME_GPU)
            set(ONNXRUNTIME_PLATFORM "linux-x64-gpu")
            message(STATUS "ONNX Runtime FetchContent: linux-x64-gpu (CUDA execution provider)")
        else()
            set(ONNXRUNTIME_PLATFORM "linux-x64")
        endif()
    else()
        message(FATAL_ERROR "Unsupported platform for ONNX Runtime auto-download")
    endif()

    FetchContent_Declare(
        onnxruntime_prebuilt
        URL "https://github.com/microsoft/onnxruntime/releases/download/v${ONNXRUNTIME_VERSION}/onnxruntime-${ONNXRUNTIME_PLATFORM}-${ONNXRUNTIME_VERSION}.tgz"
    )
    FetchContent_MakeAvailable(onnxruntime_prebuilt)

    set(ONNXRUNTIME_INCLUDE_DIR "${onnxruntime_prebuilt_SOURCE_DIR}/include")
    find_library(ONNXRUNTIME_LIBRARY
        NAMES onnxruntime
        PATHS "${onnxruntime_prebuilt_SOURCE_DIR}/lib"
        NO_DEFAULT_PATH
    )
endif()

message(STATUS "ONNX Runtime include: ${ONNXRUNTIME_INCLUDE_DIR}")
message(STATUS "ONNX Runtime library: ${ONNXRUNTIME_LIBRARY}")

if(UNIX AND NOT APPLE)
    get_filename_component(SAO_ONNXRUNTIME_LIB_DIR "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
    set(SAO_ONNXRUNTIME_LIB_DIR "${SAO_ONNXRUNTIME_LIB_DIR}" CACHE INTERNAL
        "Directory containing libonnxruntime.so (prepend to RUNPATH so bundled libcudnn* load)")
endif()

# cnpy for loading .npy files
FetchContent_Declare(
    cnpy
    GIT_REPOSITORY https://github.com/rogersce/cnpy.git
    GIT_TAG master
)
FetchContent_MakeAvailable(cnpy)
set(SAO_CNPY_SOURCE_DIR "${cnpy_SOURCE_DIR}" CACHE INTERNAL "cnpy path for sibling apps linking sao_inference")

# Kiss FFT (real forward FFT for Whale live RMS / CQT STFT)
FetchContent_Declare(
    kissfft
    URL https://github.com/mborgerding/kissfft/archive/refs/tags/v131.tar.gz
    URL_HASH SHA256=a4f28cac6da18a5af7726a442416de87a6a3108fa12a59e101fa2f23defe4cf7
)
FetchContent_MakeAvailable(kissfft)
set(SAO_KISSFFT_SOURCE_DIR "${kissfft_SOURCE_DIR}" CACHE INTERNAL "kissfft path")
add_library(sao_kissfft STATIC
    "${kissfft_SOURCE_DIR}/kiss_fft.c"
    "${kissfft_SOURCE_DIR}/tools/kiss_fftr.c"
)
set_source_files_properties(
    "${kissfft_SOURCE_DIR}/kiss_fft.c"
    "${kissfft_SOURCE_DIR}/tools/kiss_fftr.c"
    PROPERTIES LANGUAGE C
)
target_include_directories(sao_kissfft PUBLIC
    "${kissfft_SOURCE_DIR}"
    "${kissfft_SOURCE_DIR}/tools"
)

# SentencePiece for T5 tokenization
set(SPM_ENABLE_SHARED OFF CACHE BOOL "" FORCE)
set(SPM_ENABLE_TCMALLOC OFF CACHE BOOL "" FORCE)
set(SPM_PROTOBUF_PROVIDER "internal" CACHE STRING "" FORCE)
set(CMAKE_INSTALL_INCDIR "${CMAKE_BINARY_DIR}/_spm_inc" CACHE STRING "" FORCE)
FetchContent_Declare(
    sentencepiece
    GIT_REPOSITORY https://github.com/google/sentencepiece.git
    GIT_TAG v0.2.0
)
FetchContent_MakeAvailable(sentencepiece)

find_package(ZLIB REQUIRED)

# nlohmann/json — same FetchContent definition as Apple MLX (v0.31.x) to avoid duplicate CMake targets.
FetchContent_Declare(
    json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
)
FetchContent_MakeAvailable(json)

# libsoxr (same family as Python ``soxr`` / librosa ``soxr_hq`` downsampling in VQT)
set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(WITH_OPENMP OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    soxr
    URL https://downloads.sourceforge.net/project/soxr/soxr-0.1.3-Source.tar.xz
    URL_HASH SHA256=b111c15fdc8c029989330ff559184198c161100a59312f5dc19ddeb9b5a15889
)
FetchContent_GetProperties(soxr)
if(NOT soxr_POPULATED)
    FetchContent_Populate(soxr)
    file(READ "${soxr_SOURCE_DIR}/CMakeLists.txt" _soxr_cm)
    string(REPLACE "\${CMAKE_SOURCE_DIR}/cmake/Modules" "\${CMAKE_CURRENT_SOURCE_DIR}/cmake/Modules" _soxr_cm "${_soxr_cm}")
    file(WRITE "${soxr_SOURCE_DIR}/CMakeLists.txt" "${_soxr_cm}")
    add_subdirectory("${soxr_SOURCE_DIR}" "${soxr_BINARY_DIR}" EXCLUDE_FROM_ALL)
endif()

if(SAO_ENABLE_MLX)
    if(NOT APPLE OR NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
        message(FATAL_ERROR "SAO_ENABLE_MLX requires Apple Silicon macOS (CMAKE_SYSTEM_PROCESSOR=arm64).")
    endif()
    set(MLX_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(MLX_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(MLX_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    set(MLX_BUILD_PYTHON_BINDINGS OFF CACHE BOOL "" FORCE)
    set(MLX_BUILD_PYTHON_STUBS OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        mlx
        GIT_REPOSITORY https://github.com/ml-explore/mlx.git
        GIT_TAG v0.31.1
    )
    FetchContent_MakeAvailable(mlx)
endif()

# --- Library target ---

set(SAO_INFERENCE_SOURCES
    src/OnnxModel.cpp
    src/T5Encoder.cpp
    src/DiTModel.cpp
    src/DiTInpaintModel.cpp
    src/VAEDecoder.cpp
    src/VAEEncoder.cpp
    src/OnnxVaeEncoder.cpp
    src/OnnxVaeDecoder.cpp
    src/NumberEmbedder.cpp
    src/ConditioningAssembler.cpp
    src/InpaintConditioningAssembler.cpp
    src/RectifiedFlowSampler.cpp
    src/InpaintSampler.cpp
    src/Pipeline.cpp
    src/ZenonPipeline.cpp
    src/WhalePipeline.cpp
    src/EncDecPipeline.cpp
    src/WhaleLiveControls.cpp
    src/internal/WhaleStftKiss.cpp
    src/WhaleRmsCqt.cpp
    src/WhaleLibrosaCqtNative.cpp
    src/ZenonPipelineConfig.cpp
    src/Tokenizer.cpp
    src/DitSelfForcingModel.cpp
    src/SaosCfgBatch.cpp
    src/PingpongSampler.cpp
    src/SaosSelfForcingPipeline.cpp
    src/MedianFilter.cpp
    src/MidiCqtAugment.cpp
    src/SoxrResample.cpp
)

if(SAO_ENABLE_MLX)
    list(APPEND SAO_INFERENCE_SOURCES src/MlxZenonVae.cpp)
endif()

add_library(sao_inference STATIC ${SAO_INFERENCE_SOURCES})

target_include_directories(sao_inference
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${ONNXRUNTIME_INCLUDE_DIR}
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${cnpy_SOURCE_DIR}
        ${sentencepiece_SOURCE_DIR}/src
        ${soxr_SOURCE_DIR}/src
)

target_link_libraries(sao_inference
    PUBLIC
        ${ONNXRUNTIME_LIBRARY}
        cnpy-static
        sentencepiece-static
        nlohmann_json
        ZLIB::ZLIB
        soxr
        sao_kissfft
)
if(UNIX AND NOT APPLE)
    target_link_libraries(sao_inference PRIVATE m)
endif()

if(SAO_ENABLE_MLX)
    target_compile_definitions(sao_inference PUBLIC SAO_ENABLE_MLX=1)
    target_link_libraries(sao_inference PUBLIC mlx)
    target_compile_features(sao_inference PUBLIC cxx_std_20)
endif()

if(APPLE)
    target_link_libraries(sao_inference PUBLIC "-framework CoreML" "-framework Foundation")
endif()

# --- CLI app (when built standalone) ---

# Standalone-only: FlowerJuce `apps/CMakeLists.txt` already registers these targets.
option(SAO_BUILD_CLI "Build the sao_cli app (standalone sao_inference project only)" ON)
if(PROJECT_IS_TOP_LEVEL AND SAO_BUILD_CLI
    AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../apps/sao_cli/CMakeLists.txt")
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../apps/sao_cli ${CMAKE_BINARY_DIR}/sao_cli)
endif()

option(ZENON_BUILD_CLI "Build the zenon_cli app (standalone sao_inference project only)" ON)
if(PROJECT_IS_TOP_LEVEL AND ZENON_BUILD_CLI
    AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../apps/zenon_cli/CMakeLists.txt")
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../apps/zenon_cli ${CMAKE_BINARY_DIR}/zenon_cli)
endif()

# --- Parity tests ---

option(SAO_BUILD_TESTS "Build parity tests" OFF)

if(SAO_BUILD_TESTS)
    enable_testing()

    set(SAO_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")

    function(add_parity_test TEST_NAME TEST_SOURCE)
        add_executable(${TEST_NAME} ${TEST_SOURCE})
        target_link_libraries(${TEST_NAME} PRIVATE sao_inference cnpy-static)
        target_include_directories(${TEST_NAME} PRIVATE ${cnpy_SOURCE_DIR})
        target_compile_definitions(${TEST_NAME} PRIVATE
            PARITY_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/parity"
            ONNX_MODEL_DIR="${SAO_REPO_ROOT}/models/onnx"
            WEIGHTS_DIR="${SAO_REPO_ROOT}/models/weights"
        )
        add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME})
    endfunction()

    add_parity_test(test_number_embedder_parity tests/test_number_embedder_parity.cpp)
    add_parity_test(test_t5_parity tests/test_t5_parity.cpp)
    add_parity_test(test_conditioning_parity tests/test_conditioning_parity.cpp)
    add_parity_test(test_vae_parity tests/test_vae_parity.cpp)
    add_parity_test(test_dit_parity tests/test_dit_parity.cpp)
    add_parity_test(test_sampler_parity tests/test_sampler_parity.cpp)
    add_parity_test(test_full_pipeline_parity tests/test_full_pipeline_parity.cpp)

    # --- Zenon parity tests ---
    function(add_zenon_parity_test TEST_NAME TEST_SOURCE)
        add_executable(${TEST_NAME} ${TEST_SOURCE})
        target_link_libraries(${TEST_NAME} PRIVATE sao_inference cnpy-static)
        target_include_directories(${TEST_NAME} PRIVATE ${cnpy_SOURCE_DIR})
        target_compile_definitions(${TEST_NAME} PRIVATE
            ZENON_PARITY_DATA_DIR="${SAO_REPO_ROOT}/tests/parity_data_zenon"
            ZENON_ONNX_DIR="${SAO_REPO_ROOT}/models/zenon/onnx"
            ZENON_WEIGHTS_DIR="${SAO_REPO_ROOT}/models/zenon/weights"
            ZENON_MANIFEST_PATH="${SAO_REPO_ROOT}/models/zenon/zenon_pipeline_manifest.json"
        )
        add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME})
    endfunction()

    add_zenon_parity_test(test_zenon_vae_encoder_parity tests/test_zenon_vae_encoder_parity.cpp)
    if(SAO_ENABLE_MLX)
        function(add_zenon_mlx_vae_parity_test TEST_NAME TEST_SOURCE)
            add_executable(${TEST_NAME} ${TEST_SOURCE})
            target_link_libraries(${TEST_NAME} PRIVATE sao_inference cnpy-static)
            target_include_directories(${TEST_NAME} PRIVATE ${cnpy_SOURCE_DIR})
            target_compile_definitions(${TEST_NAME} PRIVATE
                ZENON_PARITY_DATA_DIR="${SAO_REPO_ROOT}/tests/parity_data_zenon"
                ZENON_MLX_VAE_WEIGHTS="${SAO_REPO_ROOT}/models/zenon/mlx/oobleck_vae.safetensors"
                ZENON_MLX_VAE_CONFIG="${SAO_REPO_ROOT}/models/zenon/mlx/vae_config.json"
            )
            add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME})
        endfunction()
        add_zenon_mlx_vae_parity_test(
            test_zenon_vae_encoder_mlx_parity tests/test_zenon_vae_encoder_mlx_parity.cpp)
    endif()
    add_zenon_parity_test(test_zenon_dit_parity tests/test_zenon_dit_parity.cpp)
    add_zenon_parity_test(test_zenon_conditioning_parity tests/test_zenon_conditioning_parity.cpp)
    add_zenon_parity_test(test_zenon_sampler_parity tests/test_zenon_sampler_parity.cpp)
    add_zenon_parity_test(test_zenon_full_pipeline_parity tests/test_zenon_full_pipeline_parity.cpp)

    function(add_whale_parity_test TEST_NAME TEST_SOURCE)
        add_executable(${TEST_NAME} ${TEST_SOURCE})
        target_link_libraries(${TEST_NAME} PRIVATE sao_inference cnpy-static)
        target_include_directories(${TEST_NAME} PRIVATE ${cnpy_SOURCE_DIR})
        target_compile_definitions(${TEST_NAME} PRIVATE
            WHALE_PARITY_DATA_DIR="${SAO_REPO_ROOT}/tests/parity_data_whale"
            WHALE_ONNX_DIR="${SAO_REPO_ROOT}/models/whale/onnx"
            WHALE_MANIFEST_PATH="${SAO_REPO_ROOT}/models/whale/whale_pipeline_manifest.json"
        )
        add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME})
    endfunction()

    add_whale_parity_test(test_whale_dit_parity tests/test_whale_dit_parity.cpp)
    add_whale_parity_test(test_whale_dsp_parity tests/test_whale_dsp_parity.cpp)

    add_executable(test_whale_live_controls_parity
        tests/test_whale_live_controls_parity.cpp
        tests/whale_live_controls_radix_reference.cpp)
    target_link_libraries(test_whale_live_controls_parity PRIVATE sao_inference cnpy-static)
    target_include_directories(test_whale_live_controls_parity PRIVATE ${cnpy_SOURCE_DIR})
    target_compile_definitions(test_whale_live_controls_parity PRIVATE
        WHALE_PARITY_DATA_DIR="${SAO_REPO_ROOT}/tests/parity_data_whale"
        WHALE_ONNX_DIR="${SAO_REPO_ROOT}/models/whale/onnx"
        WHALE_MANIFEST_PATH="${SAO_REPO_ROOT}/models/whale/whale_pipeline_manifest.json"
    )
    add_test(NAME test_whale_live_controls_parity COMMAND test_whale_live_controls_parity)

    add_executable(test_float16_onnx_helpers tests/test_float16_onnx_helpers.cpp)
    target_link_libraries(test_float16_onnx_helpers PRIVATE sao_inference)
    add_test(NAME test_float16_onnx_helpers COMMAND test_float16_onnx_helpers)
endif()
