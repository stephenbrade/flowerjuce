#include "sao_inference/WhaleLiveControls.h"
#include "internal/WhaleStftKiss.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <numeric>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace sao {

namespace {

inline double elapsed_ms(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

WhaleControlsOnnxModels::WhaleControlsOnnxModels(
    const std::string& rms_onnx,
    const std::string& cqt_onnx,
    bool use_cuda)
{
    if (!rms_onnx.empty() && std::filesystem::exists(rms_onnx))
    {
        m_rms = std::make_unique<OnnxModel>(rms_onnx, use_cuda, false);
        std::cout << "[WhaleControlsOnnxModels] RMS control ONNX: " << rms_onnx << std::endl;
    }
    if (!cqt_onnx.empty() && std::filesystem::exists(cqt_onnx))
    {
        m_cqt = std::make_unique<OnnxModel>(cqt_onnx, use_cuda, false);
        std::cout << "[WhaleControlsOnnxModels] CQT control ONNX: " << cqt_onnx << std::endl;
    }
}

bool WhaleControlsOnnxModels::run_rms(
    const std::vector<float>& mono,
    int latent_frames,
    std::vector<float>& rms_out)
{
    if (!has_rms() || static_cast<int>(mono.size()) < 1)
        return false;
    const Ort::MemoryInfo& mem = m_rms->memory_info();
    std::array<int64_t, 2> shape = {1, static_cast<int64_t>(mono.size())};
    auto in_tensor = Ort::Value::CreateTensor<float>(
        mem,
        const_cast<float*>(mono.data()),
        mono.size(),
        shape.data(),
        shape.size());
    std::vector<const char*> in_names = {"waveform"};
    std::vector<Ort::Value> ins;
    ins.push_back(std::move(in_tensor));
    auto outs = m_rms->run(in_names, ins);
    if (outs.empty())
        return false;
    const Ort::Value& out_tensor = outs[0];
    const float* p = out_tensor.GetTensorData<float>();
    auto info = out_tensor.GetTensorTypeAndShapeInfo();
    auto sh = info.GetShape();
    size_t total = 1;
    for (int64_t d : sh)
        total *= static_cast<size_t>(d);
    rms_out.assign(p, p + total);
    if (static_cast<int>(rms_out.size()) != latent_frames)
    {
        std::cerr << "[WhaleControlsOnnxModels] RMS ONNX output length " << rms_out.size()
                  << " expected " << latent_frames << std::endl;
        return false;
    }
    return true;
}

bool WhaleControlsOnnxModels::run_cqt(
    const std::vector<float>& mono,
    int latent_frames,
    std::vector<float>& cqt_out)
{
    if (!has_cqt() || static_cast<int>(mono.size()) < 1)
        return false;
    const Ort::MemoryInfo& mem = m_cqt->memory_info();
    std::array<int64_t, 2> shape = {1, static_cast<int64_t>(mono.size())};
    auto in_tensor = Ort::Value::CreateTensor<float>(
        mem,
        const_cast<float*>(mono.data()),
        mono.size(),
        shape.data(),
        shape.size());
    std::vector<const char*> in_names = {"waveform"};
    std::vector<Ort::Value> ins;
    ins.push_back(std::move(in_tensor));
    auto outs = m_cqt->run(in_names, ins);
    if (outs.empty())
        return false;
    const float* p = outs[0].GetTensorData<float>();
    auto info = outs[0].GetTensorTypeAndShapeInfo();
    auto sh = info.GetShape();
    size_t total = 1;
    for (int64_t d : sh)
        total *= static_cast<size_t>(d);
    cqt_out.assign(p, p + total);
    if (static_cast<int>(cqt_out.size()) != 128 * latent_frames)
    {
        std::cerr << "[WhaleControlsOnnxModels] CQT ONNX output size " << cqt_out.size()
                  << " expected " << (128 * latent_frames) << std::endl;
        return false;
    }
    return true;
}

bool WhaleLiveControls::ensure_stft(std::unique_ptr<internal::WhaleStftKissRfft>& slot, int n_fft, int sample_rate)
{
    if (!slot)
        slot = std::make_unique<internal::WhaleStftKissRfft>();
    return slot->prepare(n_fft, sample_rate);
}

void WhaleLiveControls::compute_rms_cpu_kiss(
    internal::WhaleStftKissRfft& stft,
    const std::vector<float>& mono,
    int hop_length,
    int latent_frames,
    std::vector<float>& rms_dbfs_out)
{
    rms_dbfs_out.assign(static_cast<size_t>(latent_frames), -40.0f);
    const int n_fft = hop_length;
    const int spec_bins = stft.spec_bins();
    const float* a_w = stft.a_weights();
    if (spec_bins <= 0 || a_w == nullptr)
        return;

    std::vector<float> td(static_cast<size_t>(n_fft));
    std::vector<float> fc(static_cast<size_t>(spec_bins) * 2u);
    std::vector<float> mag(static_cast<size_t>(spec_bins));

    for (int fi = 0; fi < latent_frames; ++fi)
    {
        const int base = fi * hop_length;
        float* td_p = td.data();
        float* fc_p = fc.data();
        float* mag_p = mag.data();
        if (base + n_fft > static_cast<int>(mono.size()))
            continue;
        stft.frame_magnitudes(mono.data(), static_cast<int>(mono.size()), base, mag_p, td_p, fc_p);
        float sum_sq = 0.0f;
        for (int k = 0; k < spec_bins; ++k)
        {
            const float m = mag_p[k];
            const float w = a_w[k];
            sum_sq += (m * w) * (m * w);
        }
        const float rms = std::sqrt(sum_sq / static_cast<float>(spec_bins > 0 ? spec_bins : 1));
        rms_dbfs_out[static_cast<size_t>(fi)] = 20.0f * std::log10(rms + 1e-8f);
    }
}

void WhaleLiveControls::compute_cqt_cpu_kiss(
    internal::WhaleStftKissRfft& stft,
    const std::vector<float>& mono,
    int hop_length,
    int latent_frames,
    int n_bins,
    int top_k,
    std::vector<float>& cqt_row_major)
{
    cqt_row_major.assign(static_cast<size_t>(n_bins * latent_frames), 0.0f);
    const int n_fft = hop_length;
    const int spec_bins = stft.spec_bins();
    if (spec_bins <= 0)
        return;

    std::vector<float> td(static_cast<size_t>(n_fft));
    std::vector<float> fc(static_cast<size_t>(spec_bins) * 2u);
    std::vector<float> mag(static_cast<size_t>(spec_bins));
    std::vector<float> pooled(static_cast<size_t>(n_bins));
    std::vector<int> idx(static_cast<size_t>(n_bins));

    for (int fi = 0; fi < latent_frames; ++fi)
    {
        const int base = fi * hop_length;
        float* td_p = td.data();
        float* fc_p = fc.data();
        float* mag_p = mag.data();
        float* pooled_p = pooled.data();
        int* idx_p = idx.data();
        if (base + n_fft > static_cast<int>(mono.size()))
            continue;
        stft.frame_magnitudes(mono.data(), static_cast<int>(mono.size()), base, mag_p, td_p, fc_p);
        for (int b = 0; b < n_bins; ++b)
        {
            const int s0 = (b * spec_bins) / n_bins;
            const int s1 = ((b + 1) * spec_bins) / n_bins;
            float acc = 0.0f;
            for (int s = s0; s < s1 && s < spec_bins; ++s)
                acc += mag_p[s];
            pooled_p[b] = acc;
        }
        const int k_use = std::min(top_k, n_bins);
        std::iota(idx_p, idx_p + n_bins, 0);
        std::partial_sort(
            idx_p,
            idx_p + k_use,
            idx_p + n_bins,
            [&](int ia, int ib) {
                const float pa = pooled_p[ia];
                const float pb = pooled_p[ib];
                if (pa != pb)
                    return pa > pb;
                return ia < ib;
            });
        for (int t = 0; t < k_use; ++t)
        {
            const int bin = idx_p[t];
            cqt_row_major[static_cast<size_t>(bin * latent_frames + fi)] = 1.0f;
        }
    }
}

void WhaleLiveControls::compute_rms_cqt_cpu_fused_kiss(
    internal::WhaleStftKissRfft& stft,
    const std::vector<float>& mono,
    int hop_length,
    int latent_frames,
    int n_bins,
    int top_k,
    std::vector<float>& rms_dbfs_out,
    std::vector<float>& cqt_row_major)
{
    rms_dbfs_out.assign(static_cast<size_t>(latent_frames), -40.0f);
    cqt_row_major.assign(static_cast<size_t>(n_bins * latent_frames), 0.0f);
    const int n_fft = hop_length;
    const int spec_bins = stft.spec_bins();
    const float* a_w = stft.a_weights();
    if (spec_bins <= 0 || a_w == nullptr)
        return;

    std::vector<float> td(static_cast<size_t>(n_fft));
    std::vector<float> fc(static_cast<size_t>(spec_bins) * 2u);
    std::vector<float> mag(static_cast<size_t>(spec_bins));
    std::vector<float> pooled(static_cast<size_t>(n_bins));
    std::vector<int> idx(static_cast<size_t>(n_bins));

    for (int fi = 0; fi < latent_frames; ++fi)
    {
        const int base = fi * hop_length;
        float* td_p = td.data();
        float* fc_p = fc.data();
        float* mag_p = mag.data();
        float* pooled_p = pooled.data();
        int* idx_p = idx.data();
        if (base + n_fft > static_cast<int>(mono.size()))
            continue;
        stft.frame_magnitudes(mono.data(), static_cast<int>(mono.size()), base, mag_p, td_p, fc_p);

        float sum_sq = 0.0f;
        for (int k = 0; k < spec_bins; ++k)
        {
            const float m = mag_p[k];
            const float w = a_w[k];
            sum_sq += (m * w) * (m * w);
        }
        const float rms = std::sqrt(sum_sq / static_cast<float>(spec_bins > 0 ? spec_bins : 1));
        rms_dbfs_out[static_cast<size_t>(fi)] = 20.0f * std::log10(rms + 1e-8f);

        for (int b = 0; b < n_bins; ++b)
        {
            const int s0 = (b * spec_bins) / n_bins;
            const int s1 = ((b + 1) * spec_bins) / n_bins;
            float acc = 0.0f;
            for (int s = s0; s < s1 && s < spec_bins; ++s)
                acc += mag_p[s];
            pooled_p[b] = acc;
        }
        const int k_use = std::min(top_k, n_bins);
        std::iota(idx_p, idx_p + n_bins, 0);
        std::partial_sort(
            idx_p,
            idx_p + k_use,
            idx_p + n_bins,
            [&](int ia, int ib) {
                const float pa = pooled_p[ia];
                const float pb = pooled_p[ib];
                if (pa != pb)
                    return pa > pb;
                return ia < ib;
            });
        for (int t = 0; t < k_use; ++t)
        {
            const int bin = idx_p[t];
            cqt_row_major[static_cast<size_t>(bin * latent_frames + fi)] = 1.0f;
        }
    }
}

WhaleLiveControls::WhaleLiveControls(WhaleControlsOnnxModels onnx, const std::string& native_cqt_bases_path)
    : m_onnx(std::move(onnx))
{
    if (!native_cqt_bases_path.empty() && std::filesystem::exists(native_cqt_bases_path))
    {
        m_native_cqt = std::make_unique<WhaleNativeCqtContext>(native_cqt_bases_path);
        if (m_native_cqt->valid())
            std::cout << "[WhaleLiveControls] Native librosa CQT bases loaded: " << native_cqt_bases_path << std::endl;
        else
            m_native_cqt.reset();
    }
}

WhaleLiveControls::~WhaleLiveControls() = default;

void WhaleLiveControls::compute(
    const std::vector<float>& mono_model_sr,
    const ZenonPipelineConfig& config,
    std::vector<float>& rms_out,
    std::vector<float>& cqt_out,
    Diagnostics* diagnostics)
{
    using Clock = std::chrono::steady_clock;

    const int T = config.latent_length;
    const int ds = config.downsampling_ratio;
    const int need = T * ds;
    if (diagnostics != nullptr)
    {
        diagnostics->used_rms_onnx = false;
        diagnostics->used_cqt_onnx = false;
        diagnostics->rms_compute_ms = 0.0;
        diagnostics->cqt_compute_ms = 0.0;
        diagnostics->cpu_fused_stft_only_ms = 0.0;
        diagnostics->used_cpu_fused_stft = false;
        diagnostics->latent_frames = T;
        diagnostics->input_samples = static_cast<int>(mono_model_sr.size());
    }
    if (static_cast<int>(mono_model_sr.size()) < need)
    {
        std::cerr << "[WhaleLiveControls] mono too short: " << mono_model_sr.size() << " need " << need << std::endl;
        rms_out.clear();
        cqt_out.clear();
        return;
    }
    std::vector<float> mono(mono_model_sr.begin(), mono_model_sr.begin() + static_cast<std::ptrdiff_t>(need));

    const auto t_rms_try = Clock::now();
    bool ok_rms = m_onnx.run_rms(mono, T, rms_out);
    const double dur_rms_try = elapsed_ms(t_rms_try);

    const auto t_cqt_try = Clock::now();
    bool ok_cqt = m_onnx.run_cqt(mono, T, cqt_out);
    const double dur_cqt_try = elapsed_ms(t_cqt_try);

    if (diagnostics != nullptr)
    {
        diagnostics->used_rms_onnx = ok_rms;
        diagnostics->used_cqt_onnx = ok_cqt;
        diagnostics->used_cqt_native = false;
        diagnostics->used_cpu_fused_stft = false;
        diagnostics->cpu_fused_stft_only_ms = 0.0;
    }

    // --- RMS fallback (Kiss CPU) ---
    if (!ok_rms)
    {
        if (!ensure_stft(m_stft, ds, config.sample_rate))
        {
            std::cerr << "[WhaleLiveControls] Kiss STFT prepare failed (RMS)\n";
            rms_out.clear();
            cqt_out.clear();
            return;
        }
        const auto t_cpu = Clock::now();
        compute_rms_cpu_kiss(*m_stft, mono, ds, T, rms_out);
        if (diagnostics != nullptr)
            diagnostics->rms_compute_ms = dur_rms_try + elapsed_ms(t_cpu);
    }
    else if (diagnostics != nullptr)
        diagnostics->rms_compute_ms = dur_rms_try;

    // --- CQT fallback: native librosa bases -> Kiss CPU surrogate ---
    if (!ok_cqt)
    {
        bool ok_native = false;
        if (m_native_cqt)
        {
            const auto t_nat = Clock::now();
            cqt_out = m_native_cqt->compute(mono, config.sample_rate, ds, T);
            const double dur_nat = elapsed_ms(t_nat);
            if (static_cast<int>(cqt_out.size()) == 128 * T)
            {
                ok_native = true;
                if (diagnostics != nullptr)
                {
                    diagnostics->used_cqt_native = true;
                    diagnostics->cqt_compute_ms = dur_cqt_try + dur_nat;
                }
            }
            else
            {
                std::cerr << "[WhaleLiveControls] Native CQT returned wrong size; falling back to Kiss CPU\n";
            }
        }

        if (!ok_native)
        {
            if (!ensure_stft(m_stft, ds, config.sample_rate))
            {
                std::cerr << "[WhaleLiveControls] Kiss STFT prepare failed (CQT)\n";
                cqt_out.clear();
                return;
            }
            const auto t_cpu = Clock::now();
            compute_cqt_cpu_kiss(*m_stft, mono, ds, T, 128, 4, cqt_out);
            if (diagnostics != nullptr)
                diagnostics->cqt_compute_ms = dur_cqt_try + elapsed_ms(t_cpu);
        }
    }
    else if (diagnostics != nullptr)
        diagnostics->cqt_compute_ms = dur_cqt_try;
}

} // namespace sao
