#pragma once

#include <atomic>
#include <cstddef>
#include <iostream>
#include <string>
#include <string_view>

#include <juce_core/juce_core.h>

namespace streamgen {

/// ``const char*`` / narrow literals for ``juce::String(const char*)`` use ASCII-only construction and
/// assert on UTF-8 bytes >127 (e.g. ORT ``e.what()`` paths). Prefer this for exception text and unknown C strings.
inline juce::String juceStringFromUtf8CharPtr(const char* utf8)
{
    if (utf8 == nullptr)
        return {};
    return juce::String::fromUTF8(utf8);
}

inline juce::String juceStringFromUtf8View(std::string_view sv)
{
    if (sv.empty())
        return {};
    return juce::String::fromUTF8(sv.data(), static_cast<int>(sv.size()));
}

inline juce::String juceStringFromUtf8View(const std::string& s)
{
    return juceStringFromUtf8View(std::string_view(s));
}

/// Writes to stderr so logs appear in Terminal and Release builds (unlike DBG()).
inline std::atomic<bool> g_streamgen_stderr_trace{true};

/// Every audio callback emits one line (can be ~50–200/s). Default false: first 4 lines then every 256th block (~few/sec at 512-sample buffers).
inline std::atomic<bool> g_streamgen_log_every_audio_block{false};

inline void streamgen_log(const juce::String& line)
{
    if (!g_streamgen_stderr_trace.load(std::memory_order_relaxed))
        return;
    const juce::String prefixed = "[StreamGen] " + line;
    // Single sink: FileLogger::writeToLog also ends up on stderr in common JUCE setups; do not duplicate with std::cerr.
    juce::Logger::writeToLog(prefixed);
}

/// For very hot paths (e.g. audio); returns whether this invocation should print.
inline bool streamgen_log_audio_throttle(int& call_counter)
{
    if (g_streamgen_log_every_audio_block.load(std::memory_order_relaxed))
        return g_streamgen_stderr_trace.load(std::memory_order_relaxed);
    if (!g_streamgen_stderr_trace.load(std::memory_order_relaxed))
        return false;
    ++call_counter;
    return call_counter <= 4 || (call_counter % 256 == 0);
}

} // namespace streamgen
