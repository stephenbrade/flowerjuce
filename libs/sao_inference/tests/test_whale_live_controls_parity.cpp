#include "sao_inference/WhaleLiveControls.h"
#include "sao_inference/ZenonPipelineConfig.h"

#include <cmath>
#include <iostream>
#include <vector>

namespace whale_radix_reference {
void compute_fused_radix(
    const std::vector<float>& mono,
    int sample_rate,
    int hop_length,
    int latent_frames,
    int n_cqt_bins,
    int top_k,
    std::vector<float>& rms_dbfs_out,
    std::vector<float>& cqt_row_major_out);
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b)
{
    const size_t n = std::min(a.size(), b.size());
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i)
        m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

static void fill_sine(std::vector<float>& mono, int n, float sr, float hz, float amp)
{
    mono.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
    {
        const float t = static_cast<float>(i) / sr;
        mono[static_cast<size_t>(i)] = amp * std::sin(2.0f * 3.14159265f * hz * t);
    }
}

static void fill_chirp(std::vector<float>& mono, int n, float sr, float f0, float f1, float amp)
{
    mono.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
    {
        const float t = static_cast<float>(i) / sr;
        const float p = t / std::max(static_cast<float>(n) / sr, 1e-6f);
        const float hz = f0 + (f1 - f0) * p;
        mono[static_cast<size_t>(i)] = amp * std::sin(2.0f * 3.14159265f * hz * t);
    }
}

int main()
{
    sao::ZenonPipelineConfig cfg;
    cfg.sample_rate = 44100;
    cfg.latent_length = 255;
    cfg.downsampling_ratio = 2048;
    const int need = cfg.latent_length * cfg.downsampling_ratio;

    std::vector<float> mono;
    fill_sine(mono, need, static_cast<float>(cfg.sample_rate), 440.0f, 0.08f);

    sao::WhaleLiveControls live({});
    std::vector<float> rms_k, cqt_k;
    live.compute(mono, cfg, rms_k, cqt_k, nullptr);
    if (static_cast<int>(rms_k.size()) != cfg.latent_length
        || static_cast<int>(cqt_k.size()) != 128 * cfg.latent_length)
    {
        std::cerr << "bad output sizes\n";
        return 1;
    }

    std::vector<float> rms_r, cqt_r;
    whale_radix_reference::compute_fused_radix(
        mono, cfg.sample_rate, cfg.downsampling_ratio, cfg.latent_length, 128, 4, rms_r, cqt_r);

    const float rms_d = max_abs_diff(rms_k, rms_r);
    const float cqt_d = max_abs_diff(cqt_k, cqt_r);
    std::cout << "sine440: max_abs_diff rms=" << rms_d << " cqt=" << cqt_d << "\n";
    constexpr float kRmsTol = 2e-3f;
    constexpr float kCqtTol = 1e-5f;
    if (rms_d > kRmsTol || cqt_d > kCqtTol)
    {
        std::cerr << "FAIL fused kiss vs radix reference\n";
        return 2;
    }

    std::vector<float> chirp;
    fill_chirp(chirp, need, static_cast<float>(cfg.sample_rate), 80.0f, 4000.0f, 0.05f);
    live.compute(chirp, cfg, rms_k, cqt_k, nullptr);
    whale_radix_reference::compute_fused_radix(
        chirp, cfg.sample_rate, cfg.downsampling_ratio, cfg.latent_length, 128, 4, rms_r, cqt_r);
    const float rms_d2 = max_abs_diff(rms_k, rms_r);
    const float cqt_d2 = max_abs_diff(cqt_k, cqt_r);
    std::cout << "chirp: max_abs_diff rms=" << rms_d2 << " cqt=" << cqt_d2 << "\n";
    if (rms_d2 > kRmsTol || cqt_d2 > kCqtTol)
    {
        std::cerr << "FAIL chirp fused kiss vs radix reference\n";
        return 3;
    }

    std::cout << "PASS test_whale_live_controls_parity\n";
    return 0;
}
