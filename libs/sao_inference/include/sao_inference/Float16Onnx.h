#pragma once

#include <cstddef>
#include <onnxruntime_cxx_api.h>

namespace sao {

/// Host float32 ↔ ORT float16 helpers (Ort::Float16_t from onnxruntime_cxx_api.h).
inline void float_buffer_to_float16(const float* src, Ort::Float16_t* dst, size_t n)
{
    for (size_t i = 0; i < n; ++i)
        dst[i] = Ort::Float16_t(src[i]);
}

inline void float16_buffer_to_float(const Ort::Float16_t* src, float* dst, size_t n)
{
    for (size_t i = 0; i < n; ++i)
        dst[i] = static_cast<float>(src[i]);
}

} // namespace sao
