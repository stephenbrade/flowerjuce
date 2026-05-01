/// Parity: cacheless vs use_kv_cache flag — identical outputs (ORT DiT has no KV state in ONNX).
#include "sao_inference/WhalePipeline.h"
#include "sao_inference/ZenonPipelineConfig.h"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifndef WHALE_ONNX_DIR
#define WHALE_ONNX_DIR ""
#endif

static bool file_exists(const std::string& p)
{
    std::ifstream f(p.c_str());
    return f.good();
}

int main()
{
    const std::string dit = std::string(WHALE_ONNX_DIR) + "/whale_dit.onnx";
    if (!file_exists(dit)) {
        std::cout << "SKIP test_whale_sampler_kv_parity (missing " << dit << ")\n";
        return 0;
    }

    const std::string manifest_path = WHALE_MANIFEST_PATH;
    if (!file_exists(manifest_path)) {
        std::cout << "SKIP test_whale_sampler_kv_parity (missing manifest)\n";
        return 0;
    }

    sao::ZenonPipelineConfig cfg = sao::ZenonPipelineConfig::load(manifest_path);
    cfg.use_cuda = false;
    cfg.use_coreml = false;

    if (cfg.silence_mean_bin_path.empty() || !file_exists(cfg.silence_mean_bin_path)) {
        std::cout << "SKIP test_whale_sampler_kv_parity (silence stats not on disk)\n";
        return 0;
    }

    const int T = cfg.latent_length;
    const int ds = cfg.downsampling_ratio;
    std::vector<float> rms(static_cast<size_t>(T));
    std::vector<float> cqt(static_cast<size_t>(128 * T));
    for (int i = 0; i < T; ++i) {
        rms[static_cast<size_t>(i)] = 0.3f + 0.001f * static_cast<float>(i);
    }
    for (size_t i = 0; i < cqt.size(); ++i) {
        cqt[i] = 0.01f * static_cast<float>(i % 17);
    }

    std::vector<float> mean = sao::WhalePipeline::load_silence_bin(
        cfg.silence_mean_bin_path, cfg.silence_stats_json_path);
    std::vector<float> scale = sao::WhalePipeline::load_silence_bin(
        cfg.silence_scale_bin_path, cfg.silence_stats_json_path);

    std::vector<int64_t> ids(64, 0);
    std::vector<int64_t> mask(64, 0);
    mask[0] = 1;
    ids[0] = 1;

    float seconds_total = static_cast<float>(T * ds) / static_cast<float>(cfg.sample_rate);
    std::vector<float> empty_ref;

    sao::WhalePipeline p(cfg);
    p.set_verbose(false);

    auto a = p.generate(
        ids, mask, seconds_total, empty_ref, 0, rms, cqt, 42, 2, 1.0f, mean, scale, false);
    auto b = p.generate(
        ids, mask, seconds_total, empty_ref, 0, rms, cqt, 42, 2, 1.0f, mean, scale, true);

    if (a.size() != b.size()) {
        std::cerr << "size mismatch\n";
        return 1;
    }
    float max_abs = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > max_abs) max_abs = d;
    }
    if (max_abs > 1e-4f) {
        std::cerr << "cacheless vs kv_cache max_abs " << max_abs << " (expected <= 1e-4)\n";
        return 1;
    }

    std::cout << "test_whale_sampler_kv_parity OK (max_abs=" << max_abs << ")\n";
    return 0;
}
