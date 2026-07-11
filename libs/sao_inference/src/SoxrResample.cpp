#include "sao_inference/SoxrResample.h"

#include <cmath>
#include <cstring>
#include <iostream>

extern "C" {
#include <soxr.h>
}

namespace sao {

std::vector<float> soxr_resample_planar(
    const std::vector<float>& in,
    int n_in,
    int sr_in,
    int sr_out,
    int channels)
{
    if (n_in <= 0 || sr_in <= 0 || sr_out <= 0 || channels <= 0)
        return {};
    if (sr_in == sr_out)
        return in;

    const double ratio = static_cast<double>(sr_out) / static_cast<double>(sr_in);
    const int n_out = static_cast<int>(std::ceil(static_cast<double>(n_in) * ratio));

    std::vector<float> out(static_cast<size_t>(channels) * n_out);

    soxr_io_spec_t io_spec;
    io_spec.itype = SOXR_FLOAT32_I;
    io_spec.otype = SOXR_FLOAT32_I;
    io_spec.scale = 1.0;
    io_spec.e = nullptr;
    io_spec.flags = 0;
    soxr_quality_spec_t q_spec = soxr_quality_spec(SOXR_HQ, 0);

    for (int ch = 0; ch < channels; ++ch)
    {
        const float* src = in.data() + static_cast<size_t>(ch) * n_in;
        float* dst = out.data() + static_cast<size_t>(ch) * n_out;
        size_t odone = 0;

        soxr_error_t err = soxr_oneshot(
            static_cast<double>(sr_in),
            static_cast<double>(sr_out),
            1u,
            src,
            static_cast<size_t>(n_in),
            nullptr,
            dst,
            static_cast<size_t>(n_out),
            &odone,
            &io_spec,
            &q_spec,
            nullptr);

        if (err != nullptr)
        {
            std::cerr << "[soxr_resample_planar] soxr failed ch=" << ch
                      << ": " << soxr_strerror(err) << std::endl;
            return {};
        }
        if (static_cast<int>(odone) < n_out)
        {
            std::memset(dst + odone, 0,
                        (static_cast<size_t>(n_out) - odone) * sizeof(float));
        }
    }

    return out;
}

} // namespace sao
