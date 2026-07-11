#pragma once

#include <array>
#include <atomic>

namespace streamgen {

/// Thread-safe tracker of currently held MIDI notes.
///
/// note_on / note_off are called from the MIDI callback thread.
/// snapshot is called from the inference worker thread.
/// Lock-free: each note is an independent atomic bool.
class MidiNoteState {
public:
    void note_on(int note)
    {
        if (note >= 0 && note < 128)
            m_held[static_cast<size_t>(note)].store(true, std::memory_order_relaxed);
    }

    void note_off(int note)
    {
        if (note >= 0 && note < 128)
            m_held[static_cast<size_t>(note)].store(false, std::memory_order_relaxed);
    }

    void all_notes_off()
    {
        for (auto& h : m_held)
            h.store(false, std::memory_order_relaxed);
    }

    void snapshot(std::array<bool, 128>& out) const
    {
        for (int i = 0; i < 128; ++i)
            out[static_cast<size_t>(i)] = m_held[static_cast<size_t>(i)].load(std::memory_order_relaxed);
    }

    bool any_held() const
    {
        for (const auto& h : m_held)
            if (h.load(std::memory_order_relaxed))
                return true;
        return false;
    }

private:
    std::array<std::atomic<bool>, 128> m_held{};
};

} // namespace streamgen
