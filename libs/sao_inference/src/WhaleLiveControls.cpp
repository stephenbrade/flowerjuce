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

extern "C" {
#include <soxr.h>
}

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

void WhaleLiveControls::compute_rms_a_weighted_16k(
    internal::WhaleStftKissRfft& stft_16k,
    const std::vector<float>& mono_model_sr,
    int model_sr,
    int latent_frames,
    std::vector<float>& rms_dbfs_out,
    bool use_global_db_floor)
{
    constexpr int kTargetSR = 16000;
    constexpr int kNfft = 1024;
    constexpr int kHop = 160;
    constexpr int kBins = kNfft / 2 + 1; // 513
    constexpr float kMinDB = -100.0f;

    rms_dbfs_out.assign(static_cast<size_t>(latent_frames), kMinDB);

    if (mono_model_sr.empty() || model_sr <= 0)
        return;

    // --- Resample to 16 kHz ---
    std::vector<float> mono_16k;
    if (model_sr == kTargetSR)
    {
        mono_16k = mono_model_sr;
    }
    else
    {
        const double ratio = static_cast<double>(kTargetSR) / static_cast<double>(model_sr);
        const size_t out_len = static_cast<size_t>(
            std::ceil(static_cast<double>(mono_model_sr.size()) * ratio));
        mono_16k.resize(out_len);
        size_t odone = 0;
        soxr_io_spec_t io_spec;
        io_spec.itype = SOXR_FLOAT32_I;
        io_spec.otype = SOXR_FLOAT32_I;
        io_spec.scale = 1.0;
        io_spec.e = nullptr;
        io_spec.flags = 0;
        soxr_quality_spec_t q_spec = soxr_quality_spec(SOXR_HQ, 0);
        soxr_error_t err = soxr_oneshot(
            static_cast<double>(model_sr),
            static_cast<double>(kTargetSR),
            1u,
            mono_model_sr.data(),
            mono_model_sr.size(),
            nullptr,
            mono_16k.data(),
            out_len,
            &odone,
            &io_spec,
            &q_spec,
            nullptr);
        if (err != nullptr)
        {
            std::cerr << "[compute_rms_a_weighted_16k] soxr resample failed: "
                      << soxr_strerror(err) << std::endl;
            return;
        }
        mono_16k.resize(odone);
    }

    if (mono_16k.empty())
        return;

    // --- Prepare 16kHz STFT (if not already) ---
    if (!stft_16k.prepare(kNfft, kTargetSR))
    {
        std::cerr << "[compute_rms_a_weighted_16k] STFT prepare failed\n";
        return;
    }

    // --- Precompute A-weighting curve in dB (librosa-compatible) ---
    // Python: freqs = librosa.fft_frequencies(sr=16000, n_fft=1024)
    //         a_weight = librosa.A_weighting(freqs) - REF_DB
    // REF_DB = 20
    static std::vector<float> a_weight_db;
    if (a_weight_db.empty())
    {
        a_weight_db.resize(kBins);
        for (int k = 0; k < kBins; ++k)
        {
            const float f = static_cast<float>(k) * static_cast<float>(kTargetSR)
                            / static_cast<float>(kNfft);
            float f2 = f * f;
            if (f2 < 1e-8f) f2 = 1e-8f;
            float f4 = f2 * f2;
            // A-weighting transfer function (IEC 61672-1)
            float num = 12194.0f * 12194.0f * f4;
            float den = (f2 + 20.6f * 20.6f)
                      * std::sqrt((f2 + 107.7f * 107.7f) * (f2 + 737.9f * 737.9f))
                      * (f2 + 12194.0f * 12194.0f);
            float ra = (den > 0.0f) ? (num / den) : 0.0f;
            // Normalize to 0 dB at 1kHz
            constexpr float f1k = 1000.0f;
            constexpr float f1k2 = f1k * f1k;
            constexpr float f1k4 = f1k2 * f1k2;
            constexpr float ra_1k_num = 12194.0f * 12194.0f * f1k4;
            const float ra_1k_den = (f1k2 + 20.6f * 20.6f)
                * std::sqrt((f1k2 + 107.7f * 107.7f) * (f1k2 + 737.9f * 737.9f))
                * (f1k2 + 12194.0f * 12194.0f);
            const float ra_1k = ra_1k_num / ra_1k_den;
            float ra_norm = (ra_1k > 0.0f) ? (ra / ra_1k) : 0.0f;
            // Convert to dB and subtract REF_DB=20
            float db_val = (ra_norm > 0.0f) ? (20.0f * std::log10(ra_norm)) : kMinDB;
            a_weight_db[static_cast<size_t>(k)] = db_val - 20.0f;
        }
    }

    // --- Center-padded STFT (center=True) ---
    const int pad = kNfft / 2;
    const int padded_len = static_cast<int>(mono_16k.size()) + 2 * pad;
    std::vector<float> padded(static_cast<size_t>(padded_len), 0.0f);
    std::memcpy(padded.data() + pad, mono_16k.data(), mono_16k.size() * sizeof(float));

    const int n_frames_fine = (padded_len >= kNfft) ? (1 + (padded_len - kNfft) / kHop) : 0;
    if (n_frames_fine <= 0)
        return;

    // --- STFT frames → power → dB → A-weight → mean ---
    std::vector<float> td(kNfft);
    std::vector<float> fc(static_cast<size_t>(kBins) * 2u);
    std::vector<float> mag(kBins);
    std::vector<float> frame_db(n_frames_fine);

    float global_max_db = -std::numeric_limits<float>::infinity();

    // First pass: compute power dB per bin per frame, find global max
    // (Python clips db to max-80 globally, so we need two passes)
    std::vector<float> all_power_db(static_cast<size_t>(n_frames_fine) * kBins);

    for (int fi = 0; fi < n_frames_fine; ++fi)
    {
        const int base = fi * kHop;
        stft_16k.frame_magnitudes(padded.data(), padded_len, base, mag.data(), td.data(), fc.data());
        for (int k = 0; k < kBins; ++k)
        {
            float power = mag[static_cast<size_t>(k)] * mag[static_cast<size_t>(k)];
            float db = 10.0f * std::log10(std::max(1e-10f, power));
            all_power_db[static_cast<size_t>(fi) * kBins + static_cast<size_t>(k)] = db;
            if (db > global_max_db) global_max_db = db;
        }
    }

    // Second pass: optionally clip to global-max-80dB floor, A-weight, clamp, mean across bins
    const float clip_floor = global_max_db - 80.0f;
    for (int fi = 0; fi < n_frames_fine; ++fi)
    {
        float sum = 0.0f;
        for (int k = 0; k < kBins; ++k)
        {
            float db = all_power_db[static_cast<size_t>(fi) * kBins + static_cast<size_t>(k)];
            if (use_global_db_floor)
                db = std::max(db, clip_floor);
            float weighted = db + a_weight_db[static_cast<size_t>(k)];
            weighted = std::max(weighted, kMinDB);
            sum += weighted;
        }
        frame_db[static_cast<size_t>(fi)] = sum / static_cast<float>(kBins);
    }

    // --- Linear interpolation from fine frames to latent_frames ---
    if (latent_frames == 1)
    {
        rms_dbfs_out[0] = frame_db[0];
        return;
    }
    for (int t = 0; t < latent_frames; ++t)
    {
        float src_pos = static_cast<float>(t) * static_cast<float>(n_frames_fine - 1)
                        / static_cast<float>(latent_frames - 1);
        int i0 = static_cast<int>(std::floor(src_pos));
        int i1 = std::min(i0 + 1, n_frames_fine - 1);
        float frac = src_pos - static_cast<float>(i0);
        rms_dbfs_out[static_cast<size_t>(t)] =
            frame_db[static_cast<size_t>(i0)] * (1.0f - frac)
            + frame_db[static_cast<size_t>(i1)] * frac;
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

    // --- RMS fallback ---
    if (!ok_rms)
    {
        const auto t_cpu = Clock::now();
        const bool use_16k_path = (config.block_size > 0);
        if (use_16k_path)
        {
            if (!m_stft_16k)
                m_stft_16k = std::make_unique<internal::WhaleStftKissRfft>();
            compute_rms_a_weighted_16k(*m_stft_16k, mono, config.sample_rate, T, rms_out, config.rms_use_global_db_floor);
        }
        else
        {
            if (!ensure_stft(m_stft, ds, config.sample_rate))
            {
                std::cerr << "[WhaleLiveControls] Kiss STFT prepare failed (RMS)\n";
                rms_out.clear();
                cqt_out.clear();
                return;
            }
            compute_rms_cpu_kiss(*m_stft, mono, ds, T, rms_out);
        }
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
            const int top_k = std::max(1, std::min(config.cqt_top_k, 128));
            cqt_out = m_native_cqt->compute(mono, config.sample_rate, ds, T, top_k);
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
            const int top_k = std::max(1, std::min(config.cqt_top_k, 128));
            const auto t_cpu = Clock::now();
            compute_cqt_cpu_kiss(*m_stft, mono, ds, T, 128, top_k, cqt_out);
            if (diagnostics != nullptr)
                diagnostics->cqt_compute_ms = dur_cqt_try + elapsed_ms(t_cpu);
        }
    }
    else if (diagnostics != nullptr)
        diagnostics->cqt_compute_ms = dur_cqt_try;
}

} // namespace sao
