#include "internal/WhaleStftKiss.h"

#include <cmath>
#include <cstring>
#include <iostream>

extern "C" {
#include "kiss_fftr.h"
}

namespace sao::internal {

namespace {

constexpr float kPi = 3.14159265358979323846f;

float a_weight_linear(float hz)
{
    float f2 = hz * hz;
    if (f2 < 1e-8f)
        f2 = 1e-8f;
    float f4 = f2 * f2;
    float num = 12194.0f * 12194.0f * f4;
    float den = (f2 + 20.6f * 20.6f) * std::sqrt((f2 + 107.7f * 107.7f) * (f2 + 737.9f * 737.9f))
        * (f2 + 12194.0f * 12194.0f);
    float ra = num / den;
    const float f_1k = 1000.0f;
    float f2k = f_1k * f_1k;
    float ra_1k = (12194.0f * 12194.0f * (f2k * f2k))
        / ((f2k + 20.6f * 20.6f) * std::sqrt((f2k + 107.7f * 107.7f) * (f2k + 737.9f * 737.9f))
            * (f2k + 12194.0f * 12194.0f));
    return ra / ra_1k;
}

} // namespace

WhaleStftKissRfft::WhaleStftKissRfft() = default;

WhaleStftKissRfft::~WhaleStftKissRfft()
{
    if (m_fftr != nullptr)
    {
        kiss_fftr_free(static_cast<kiss_fftr_cfg>(m_fftr));
        m_fftr = nullptr;
    }
}

bool WhaleStftKissRfft::prepare(int n_fft, int sample_rate)
{
    if (n_fft < 2 || (n_fft & (n_fft - 1)) != 0)
    {
        std::cerr << "[WhaleStftKissRfft] n_fft must be a power of 2 >= 2\n";
        return false;
    }
    if (m_fftr != nullptr && m_n_fft == n_fft && m_sample_rate == sample_rate)
        return true;

    if (m_fftr != nullptr)
    {
        kiss_fftr_free(static_cast<kiss_fftr_cfg>(m_fftr));
        m_fftr = nullptr;
    }

    kiss_fftr_cfg cfg = kiss_fftr_alloc(n_fft, 0, nullptr, nullptr);
    if (cfg == nullptr)
    {
        std::cerr << "[WhaleStftKissRfft] kiss_fftr_alloc failed\n";
        return false;
    }

    m_fftr = cfg;
    m_n_fft = n_fft;
    m_sample_rate = sample_rate;

    const int n_bins = n_fft / 2 + 1;
    m_hann.resize(static_cast<size_t>(n_fft));
    for (int i = 0; i < n_fft; ++i)
        m_hann[static_cast<size_t>(i)] =
            0.5f * (1.0f - std::cos(2.0f * kPi * static_cast<float>(i) / static_cast<float>(n_fft)));

    m_a_weight.resize(static_cast<size_t>(n_bins));
    for (int k = 0; k < n_bins; ++k)
    {
        const float fk = static_cast<float>(k) * static_cast<float>(sample_rate) / static_cast<float>(n_fft);
        m_a_weight[static_cast<size_t>(k)] = a_weight_linear(fk);
    }

    return true;
}

int WhaleStftKissRfft::spec_bins() const
{
    return (m_n_fft >= 2) ? (m_n_fft / 2 + 1) : 0;
}

void WhaleStftKissRfft::frame_magnitudes(
    const float* mono,
    int mono_len,
    int base,
    float* mag,
    float* td_scratch,
    float* fcpx_storage) const
{
    const int n = m_n_fft;
    const int nb = spec_bins();
    if (m_fftr == nullptr || mono == nullptr || mag == nullptr || td_scratch == nullptr || fcpx_storage == nullptr
        || n <= 0)
        return;
    if (base + n > mono_len)
    {
        for (int k = 0; k < nb; ++k)
            mag[k] = 0.0f;
        return;
    }

    for (int i = 0; i < n; ++i)
        td_scratch[i] = mono[static_cast<size_t>(base + i)] * m_hann[static_cast<size_t>(i)];

    auto* cfg = static_cast<kiss_fftr_cfg>(m_fftr);
    auto* fcpx = reinterpret_cast<kiss_fft_cpx*>(fcpx_storage);
    kiss_fftr(cfg, td_scratch, fcpx);

    for (int k = 0; k < nb; ++k)
    {
        const float re = fcpx[k].r;
        const float im = fcpx[k].i;
        mag[k] = std::sqrt(re * re + im * im);
    }
}

} // namespace sao::internal
