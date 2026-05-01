#pragma once

#include <cstdlib>

namespace sao {

/// When `STREAMGEN_DEBUG_WHALE=1`, Whale/DiT diagnostics print to stderr (shapes, stages).
inline bool debug_whale_env_enabled()
{
    const char* v = std::getenv("STREAMGEN_DEBUG_WHALE");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

/// When `STREAMGEN_DEBUG_WHALE_VERBOSE=1` and debug whale is on, log full ORT input tensor tables (noisy).
inline bool debug_whale_verbose_tensor_dump()
{
    const char* v = std::getenv("STREAMGEN_DEBUG_WHALE_VERBOSE");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

} // namespace sao
