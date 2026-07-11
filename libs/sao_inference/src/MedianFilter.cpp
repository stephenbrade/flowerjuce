#include "sao_inference/MedianFilter.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace sao {

void median_filter_1d(std::vector<float>& data, int T, int channels, int kernel_size)
{
    if (kernel_size <= 1 || T <= 1 || channels <= 0)
        return;
    if ((kernel_size & 1) == 0)
        ++kernel_size;

    const int half = kernel_size / 2;

    std::vector<float> row_out(static_cast<size_t>(T));
    std::vector<float> window(static_cast<size_t>(kernel_size));

    for (int ch = 0; ch < channels; ++ch)
    {
        float* row = data.data() + static_cast<size_t>(ch) * T;

        for (int t = 0; t < T; ++t)
        {
            for (int k = 0; k < kernel_size; ++k)
            {
                int idx = t + k - half;
                // Reflect-pad at boundaries (PyTorch reflect mode)
                if (idx < 0)
                    idx = -idx;
                if (idx >= T)
                    idx = 2 * (T - 1) - idx;
                idx = std::max(0, std::min(T - 1, idx));
                window[static_cast<size_t>(k)] = row[idx];
            }
            std::nth_element(window.begin(), window.begin() + half, window.end());
            row_out[static_cast<size_t>(t)] = window[static_cast<size_t>(half)];
        }

        std::memcpy(row, row_out.data(), static_cast<size_t>(T) * sizeof(float));
    }
}

} // namespace sao
