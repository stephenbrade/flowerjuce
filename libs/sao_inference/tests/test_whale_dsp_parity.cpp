#include "sao_inference/WhaleLiveControls.h"
#include "sao_inference/WhaleRmsCqt.h"
#include "sao_inference/ZenonPipelineConfig.h"

#include <cmath>
#include <iostream>
#include <vector>

int main()
{
    std::cout << "=== Whale RMS extract sanity ===\n";
    const int sr = 44100;
    const int n = 522240;
    const int hop = 2048;
    const int T = 255;
    std::vector<float> planar(static_cast<size_t>(2 * n));
    for (int i = 0; i < n; ++i) {
        float t = static_cast<float>(i) / static_cast<float>(sr);
        float s = 0.08f * std::sin(2.0f * 3.14159265f * 440.0f * t);
        planar[static_cast<size_t>(i)] = s;
        planar[static_cast<size_t>(n + i)] = s;
    }
    auto rms = sao::whale_extract_rms_controls(planar, sr, n, T, hop);
    if (static_cast<int>(rms.size()) != T) {
        std::cerr << "bad size " << rms.size() << std::endl;
        return 1;
    }
    bool finite = true;
    for (float v : rms) {
        if (!std::isfinite(v))
            finite = false;
    }
    if (!finite) {
        std::cerr << "non-finite RMS\n";
        return 1;
    }
    std::cout << "rms[0]=" << rms[0] << " rms[mid]=" << rms[static_cast<size_t>(T / 2)] << std::endl;

    std::vector<float> mono(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
        mono[static_cast<size_t>(i)] = planar[static_cast<size_t>(i)];

    sao::ZenonPipelineConfig cfg;
    cfg.sample_rate = sr;
    cfg.latent_length = T;
    cfg.downsampling_ratio = hop;
    sao::WhaleLiveControls live({});
    std::vector<float> r_live, c_live;
    live.compute(mono, cfg, r_live, c_live, nullptr);
    if (static_cast<int>(r_live.size()) != T) {
        std::cerr << "live rms bad size " << r_live.size() << std::endl;
        return 2;
    }
    float md = 0.0f;
    for (int t = 0; t < T; ++t)
        md = std::max(md, std::abs(rms[static_cast<size_t>(t)] - r_live[static_cast<size_t>(t)]));
    std::cout << "whale_extract vs WhaleLiveControls RMS max_abs_diff=" << md << std::endl;
    if (md > 1e-3f) {
        std::cerr << "FAIL whale_extract vs live RMS\n";
        return 3;
    }

    std::cout << "PASS (sanity)\n";
    return 0;
}
