#pragma once

#include <array>
#include <vector>

namespace sao {

/// Augment a binary top-k CQT with held MIDI notes gated by mic CQT pitch height
/// and the RMS envelope.
///
/// CQT bins 0-127 map 1:1 to MIDI notes 0-127 (fmin = midi_to_hz(0), 128 bins,
/// 12 bins/octave). The input CQT should already have mic top-k applied (binary 1.0).
///
/// For each latent frame t:
///   1. Mic gate: at least one of the mic's active top-k bins must have index > 20
///      (MIDI note > 20). Otherwise MIDI augmentation is skipped for this frame.
///   2. Normalize rms_dbfs[t] to [0,1]: r = clamp(v, -80, -10) mapped to [0,1].
///   3. If mic gate passes and r >= rms_threshold, add r to each held MIDI bin's score.
///   4. Apply top-k (final_top_k) over bins with positive scores -> binary.
///      If fewer than final_top_k bins are positive, snap down to 4 or 2.
///
/// @param cqt            Row-major [128][T] buffer, modified in-place.
/// @param held_notes     Snapshot of currently held MIDI notes.
/// @param latent_frames  Number of latent time frames (T).
/// @param final_top_k    Final top-k selection (typically 8).
void augment_cqt_with_midi(
    std::vector<float>& cqt,
    const std::array<bool, 128>& held_notes,
    int latent_frames,
    int final_top_k);

} // namespace sao
