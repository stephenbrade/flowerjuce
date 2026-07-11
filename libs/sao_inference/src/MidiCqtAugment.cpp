#include "sao_inference/MidiCqtAugment.h"

#include <algorithm>
#include <iostream>
#include <numeric>
#include <sstream>
#include <vector>

namespace sao {

void augment_cqt_with_midi(
    std::vector<float>& cqt,
    const std::array<bool, 128>& held_notes,
    int latent_frames,
    int final_top_k)
{
    constexpr int kBins = 128;
    if (static_cast<int>(cqt.size()) != kBins * latent_frames)
        return;

    const int kk = std::max(1, std::min(final_top_k, kBins));
    constexpr int k_mic_gate_exclusive_min_note = 20;

    // --- Debug: log held MIDI notes ---
    {
        std::ostringstream oss;
        oss << "[MidiCqtAugment] held_notes:";
        int count = 0;
        for (int n = 0; n < kBins; ++n)
            if (held_notes[static_cast<size_t>(n)]) { oss << " " << n; ++count; }
        oss << " (count=" << count << ")";
        std::cerr << oss.str() << std::endl;
    }

    // --- Debug: log top-2 CQT bins at frame 0 before augmentation ---
    {
        std::ostringstream oss;
        oss << "[MidiCqtAugment] pre-augment CQT at t=0:";
        for (int n = 0; n < kBins; ++n)
        {
            float v = cqt[static_cast<size_t>(n * latent_frames)];
            if (v > 0.0f) oss << " bin" << n << "=" << v;
        }
        bool mic_gate_0 = false;
        for (int n = k_mic_gate_exclusive_min_note + 1; n < kBins; ++n)
            if (cqt[static_cast<size_t>(n * latent_frames)] > 0.0f) { mic_gate_0 = true; break; }
        oss << "  mic_gate(note>20)_t0=" << (mic_gate_0 ? "on" : "off");
        std::cerr << oss.str() << std::endl;
    }

    for (int t = 0; t < latent_frames; ++t)
    {
        // Copy existing mic CQT scores for this frame (binary top-k from mic).
        std::array<float, 128> scores{};
        for (int n = 0; n < kBins; ++n)
            scores[static_cast<size_t>(n)] = cqt[static_cast<size_t>(n * latent_frames + t)];

        // Mic gate: only augment with MIDI when at least one active mic bin is
        // above MIDI note 20 (bin index > k_mic_gate_exclusive_min_note).
        bool mic_high_band = false;
        for (int n = k_mic_gate_exclusive_min_note + 1; n < kBins; ++n)
        {
            if (scores[static_cast<size_t>(n)] > 0.0f)
            {
                mic_high_band = true;
                break;
            }
        }

        // Add held MIDI bins only when mic gate passes (pitched content above note 20).
        if (mic_high_band)
        {
            for (int n = 0; n < kBins; ++n)
            {
                if (held_notes[static_cast<size_t>(n)])
                    scores[static_cast<size_t>(n)] += 0.5f;
            }
        }

        // Count bins with positive scores (real candidates only).
        int n_positive = 0;
        for (int n = 0; n < kBins; ++n)
            if (scores[static_cast<size_t>(n)] > 0.0f) ++n_positive;

        // Snap to valid top-k tiers: 8 if enough, else 4, else keep mic top-2.
        int n_select;
        if (n_positive >= kk)
            n_select = kk;
        else if (n_positive >= 4)
            n_select = 4;
        else
            n_select = 2;

        std::array<int, 128> idx;
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(
            idx.begin(),
            idx.begin() + n_select,
            idx.end(),
            [&](int a, int b) {
                const float va = scores[static_cast<size_t>(a)];
                const float vb = scores[static_cast<size_t>(b)];
                if (va != vb)
                    return va > vb;
                return a < b;
            });

        for (int n = 0; n < kBins; ++n)
            cqt[static_cast<size_t>(n * latent_frames + t)] = 0.0f;
        for (int k = 0; k < n_select; ++k)
            cqt[static_cast<size_t>(idx[static_cast<size_t>(k)] * latent_frames + t)] = 1.0f;
    }

    // --- Debug: log final CQT bins at frame 0 after augmentation ---
    {
        std::ostringstream oss;
        oss << "[MidiCqtAugment] post-augment CQT at t=0:";
        for (int n = 0; n < kBins; ++n)
        {
            float v = cqt[static_cast<size_t>(n * latent_frames)];
            if (v > 0.0f) oss << " bin" << n;
        }
        std::cerr << oss.str() << std::endl;
    }
}

} // namespace sao
