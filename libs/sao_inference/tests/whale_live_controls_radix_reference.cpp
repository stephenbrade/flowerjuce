#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numeric>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace whale_radix_reference {

namespace {

void fft_inplace_radix2(std::vector<std::complex<float>>& a)
{
    const size_t n = a.size();
    if (n < 2)
        return;
    size_t j = 0;
    for (size_t i = 1; i < n; ++i)
    {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j)
            std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1)
    {
        const float ang = -2.0f * static_cast<float>(M_PI) / static_cast<float>(len);
        const std::complex<float> wlen(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len)
        {
            std::complex<float> w(1.0f, 0.0f);
            for (size_t k = 0; k < len / 2; ++k)
            {
                std::complex<float> u = a[i + k];
                std::complex<float> v = a[i + k + len / 2] * w;
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

float a_weight_linear(float hz)
{
    const float f2 = hz * hz + 1e-8f;
    const float num = 12194.0f * 12194.0f * (hz * hz) * (hz * hz);
    const float den = (f2 + 20.6f * 20.6f) * std::sqrt((f2 + 107.7f * 107.7f) * (f2 + 737.9f * 737.9f))
        * (f2 + 12194.0f * 12194.0f);
    float ra = num / den;
    const float f1k = 1000.0f;
    const float f1k2 = f1k * f1k;
    const float ra_1k_num = 12194.0f * 12194.0f * f1k2 * f1k2;
    const float ra_1k_den = (f1k2 + 20.6f * 20.6f)
        * std::sqrt((f1k2 + 107.7f * 107.7f) * (f1k2 + 737.9f * 737.9f)) * (f1k2 + 12194.0f * 12194.0f);
    const float ra_1k = ra_1k_num / ra_1k_den;
    return ra / ra_1k;
}

} // namespace

/// Legacy fused path: one complex FFT per frame (same as pre-fusion ``WhaleLiveControls`` CPU), deterministic top-k.
void compute_fused_radix(
    const std::vector<float>& mono,
    int sample_rate,
    int hop_length,
    int latent_frames,
    int n_cqt_bins,
    int top_k,
    std::vector<float>& rms_dbfs_out,
    std::vector<float>& cqt_row_major_out)
{
    rms_dbfs_out.assign(static_cast<size_t>(latent_frames), -40.0f);
    cqt_row_major_out.assign(static_cast<size_t>(n_cqt_bins * latent_frames), 0.0f);
    const int n_fft = hop_length;
    if (n_fft < 2 || (n_fft & (n_fft - 1)) != 0)
        return;
    const int spec_bins = n_fft / 2 + 1;
    std::vector<float> freqs(static_cast<size_t>(spec_bins));
    for (int k = 0; k < spec_bins; ++k)
        freqs[static_cast<size_t>(k)] = static_cast<float>(k) * static_cast<float>(sample_rate) / static_cast<float>(n_fft);
    std::vector<float> a_w(static_cast<size_t>(spec_bins));
    for (int k = 0; k < spec_bins; ++k)
        a_w[static_cast<size_t>(k)] = a_weight_linear(freqs[static_cast<size_t>(k)]);

    std::vector<float> hann(static_cast<size_t>(n_fft));
    for (int i = 0; i < n_fft; ++i)
        hann[static_cast<size_t>(i)] =
            0.5f * (1.0f - std::cos(2.0f * static_cast<float>(M_PI) * static_cast<float>(i) / static_cast<float>(n_fft)));

    std::vector<std::complex<float>> buf(static_cast<size_t>(n_fft));
    std::vector<float> pooled(static_cast<size_t>(n_cqt_bins));
    for (int fi = 0; fi < latent_frames; ++fi)
    {
        const int base = fi * hop_length;
        if (base + n_fft > static_cast<int>(mono.size()))
            break;
        for (int i = 0; i < n_fft; ++i)
            buf[static_cast<size_t>(i)] = std::complex<float>(
                mono[static_cast<size_t>(base + i)] * hann[static_cast<size_t>(i)], 0.0f);
        fft_inplace_radix2(buf);
        float sum_sq = 0.0f;
        for (int k = 0; k < spec_bins; ++k)
        {
            const float mag = std::abs(buf[static_cast<size_t>(k)]);
            const float w = a_w[static_cast<size_t>(k)];
            sum_sq += (mag * w) * (mag * w);
        }
        const float rms = std::sqrt(sum_sq / static_cast<float>(spec_bins > 0 ? spec_bins : 1));
        rms_dbfs_out[static_cast<size_t>(fi)] = 20.0f * std::log10(rms + 1e-8f);

        for (int b = 0; b < n_cqt_bins; ++b)
        {
            const int s0 = (b * spec_bins) / n_cqt_bins;
            const int s1 = ((b + 1) * spec_bins) / n_cqt_bins;
            float acc = 0.0f;
            for (int s = s0; s < s1 && s < spec_bins; ++s)
                acc += std::abs(buf[static_cast<size_t>(s)]);
            pooled[static_cast<size_t>(b)] = acc;
        }
        const int k_use = std::min(top_k, n_cqt_bins);
        std::vector<int> idx(static_cast<size_t>(n_cqt_bins));
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(
            idx.begin(),
            idx.begin() + k_use,
            idx.end(),
            [&](int ia, int ib) {
                const float pa = pooled[static_cast<size_t>(ia)];
                const float pb = pooled[static_cast<size_t>(ib)];
                if (pa != pb)
                    return pa > pb;
                return ia < ib;
            });
        for (int t = 0; t < k_use; ++t)
        {
            const int bin = idx[static_cast<size_t>(t)];
            cqt_row_major_out[static_cast<size_t>(bin * latent_frames + fi)] = 1.0f;
        }
    }
}

} // namespace whale_radix_reference
