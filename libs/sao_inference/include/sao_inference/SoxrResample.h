#pragma once

#include <vector>

namespace sao {

/// High-quality resampling using libsoxr (SOXR_HQ).
///
/// @param in         Input audio, planar layout: [ch0_sample0..ch0_sampleN, ch1_sample0..ch1_sampleN, ...]
/// @param n_in       Number of samples per channel in the input.
/// @param sr_in      Input sample rate.
/// @param sr_out     Target sample rate.
/// @param channels   Number of channels (each resampled independently).
/// @return           Resampled planar audio. Empty on failure.
std::vector<float> soxr_resample_planar(
    const std::vector<float>& in,
    int n_in,
    int sr_in,
    int sr_out,
    int channels);

} // namespace sao
