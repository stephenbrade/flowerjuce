# Apps directory - includes all app subdirectories

# Linux: ORT GPU zip ships libcudnn* next to libonnxruntime.so; ensure dlopen finds them at runtime.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND SAO_ONNXRUNTIME_LIB_DIR)
    list(APPEND CMAKE_BUILD_RPATH "${SAO_ONNXRUNTIME_LIB_DIR}")
endif()

# For iOS builds, only build LayerCake (iPad-only app)
if(IOS)
    add_subdirectory(layercake)
else()
    add_subdirectory(basic)
    # add_subdirectory(text2sound)  # Directory does not exist
    add_subdirectory(text2sound4all)
    add_subdirectory(embeddingsampler)
    add_subdirectory(layercake)
    add_subdirectory(test_audio_io_delay)
    add_subdirectory(sao_cli)
    add_subdirectory(zenon_cli)
    add_subdirectory(whale_cli)
    add_subdirectory(saos_self_forcing_cli)
    add_subdirectory(streamgen)
    add_subdirectory(streamgen_cli)
endif()

