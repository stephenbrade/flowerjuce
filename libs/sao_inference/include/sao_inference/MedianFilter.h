#pragma once

#include <vector>

namespace sao {

/// Apply a 1-D median filter along the time axis for each channel independently.
///
/// @param data       Row-major buffer of shape (channels, T). Modified in-place.
/// @param T          Number of time frames.
/// @param channels   Number of channels (rows).
/// @param kernel_size  Odd window size (1 = no-op, 3, 5, 7, ...).
///                     Even values are rounded up to the next odd.
///
/// Boundary handling: reflect-pad (mirrors indices at edges), matching
/// PyTorch F.pad(..., mode="reflect").
void median_filter_1d(std::vector<float>& data, int T, int channels, int kernel_size);

} // namespace sao
