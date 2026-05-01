add_executable(whale_cli Main.cpp)
target_link_libraries(whale_cli PRIVATE sao_inference cnpy-static)
target_include_directories(whale_cli PRIVATE "${SAO_CNPY_SOURCE_DIR}")
target_compile_features(whale_cli PRIVATE cxx_std_17)
