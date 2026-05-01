#pragma once

#include <cstddef>
#include <vector>

namespace sao::internal {

/// Hann window, A-weight table, and Kiss real forward FFT (``kiss_fftr``).
/// Magnitudes per frame match the legacy complex radix-2 FFT of a real Hann-windowed slice.
class WhaleStftKissRfft {
public:
    WhaleStftKissRfft();
    ~WhaleStftKissRfft();
    WhaleStftKissRfft(const WhaleStftKissRfft&) = delete;
    WhaleStftKissRfft& operator=(const WhaleStftKissRfft&) = delete;

    /// ``n_fft`` must be a power of 2 (Whale hop / downsampling ratio).
    bool prepare(int n_fft, int sample_rate);
    int n_fft() const { return m_n_fft; }
    int spec_bins() const;
    const float* a_weights() const { return m_a_weight.data(); }

    /// Hann-windowed forward rFFT magnitudes (length ``spec_bins()``).
    /// ``td_scratch`` length ``n_fft()``; ``fcpx_storage`` length ``2 * spec_bins()`` (``kiss_fft_cpx`` layout).
    void frame_magnitudes(
        const float* mono,
        int mono_len,
        int base,
        float* mag,
        float* td_scratch,
        float* fcpx_storage) const;

private:
    int m_n_fft = 0;
    int m_sample_rate = 0;
    std::vector<float> m_hann;
    std::vector<float> m_a_weight;
    void* m_fftr = nullptr;
};

} // namespace sao::internal
