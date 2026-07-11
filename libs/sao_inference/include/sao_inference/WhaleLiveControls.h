#pragma once

#include "OnnxModel.h"
#include "WhaleLibrosaCqtNative.h"
#include "ZenonPipelineConfig.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sao {

namespace internal {
class WhaleStftKissRfft;
}

/// Optional ONNX Runtime models for RMS / CQT (Whale manifest `onnx_files` keys).
class WhaleControlsOnnxModels {
public:
    WhaleControlsOnnxModels() = default;
    WhaleControlsOnnxModels(const std::string& rms_onnx, const std::string& cqt_onnx, bool use_cuda);

    WhaleControlsOnnxModels(const WhaleControlsOnnxModels&) = delete;
    WhaleControlsOnnxModels& operator=(const WhaleControlsOnnxModels&) = delete;
    WhaleControlsOnnxModels(WhaleControlsOnnxModels&&) noexcept = default;
    WhaleControlsOnnxModels& operator=(WhaleControlsOnnxModels&&) noexcept = default;
    ~WhaleControlsOnnxModels() = default;

    bool has_rms() const { return m_rms != nullptr; }
    bool has_cqt() const { return m_cqt != nullptr; }

    bool run_rms(const std::vector<float>& mono, int latent_frames, std::vector<float>& rms_out);
    bool run_cqt(const std::vector<float>& mono, int latent_frames, std::vector<float>& cqt_out);

private:
    std::unique_ptr<OnnxModel> m_rms;
    std::unique_ptr<OnnxModel> m_cqt;
};

/// Live timeline audio -> RMS + CQT tensors for Whale block-AR (latent frame rate).
///
/// CQT fallback priority: ONNX model -> native librosa CQT (npz bases) -> Kiss CPU surrogate.
class WhaleLiveControls {
public:
    struct Diagnostics {
        bool used_rms_onnx = false;
        bool used_cqt_onnx = false;
        bool used_cqt_native = false;
        double rms_compute_ms = 0.0;
        double cqt_compute_ms = 0.0;
        /// When both paths use the fused CPU STFT, wall time for Kiss + pooling only (no ONNX).
        double cpu_fused_stft_only_ms = 0.0;
        bool used_cpu_fused_stft = false;
        int latent_frames = 0;
        int input_samples = 0;
    };

    /// Construct with optional ONNX models and optional path to ``whale_librosa_cqt_bases.npz``.
    /// If ``native_cqt_bases_path`` is non-empty and points to a valid file, the native librosa CQT
    /// will be loaded once and used as fallback when ONNX CQT is unavailable.
    explicit WhaleLiveControls(
        WhaleControlsOnnxModels onnx = {},
        const std::string& native_cqt_bases_path = {});
    ~WhaleLiveControls();

    void compute(
        const std::vector<float>& mono_model_sr,
        const ZenonPipelineConfig& config,
        std::vector<float>& rms_out,
        std::vector<float>& cqt_out,
        Diagnostics* diagnostics = nullptr);

    /// A-weighted RMS matching Python ``a_weighted_gpu`` from training:
    /// resample to 16 kHz, STFT(1024, 160), power→dB, A-weight in dB domain, mean.
    /// Produces values in ~[-100, -10] range for typical audio.
    static void compute_rms_a_weighted_16k(
        internal::WhaleStftKissRfft& stft_16k,
        const std::vector<float>& mono_model_sr,
        int model_sr,
        int latent_frames,
        std::vector<float>& rms_dbfs_out,
        bool use_global_db_floor = true);

private:
    WhaleControlsOnnxModels m_onnx;
    std::unique_ptr<WhaleNativeCqtContext> m_native_cqt;
    std::unique_ptr<internal::WhaleStftKissRfft> m_stft;

    static bool ensure_stft(std::unique_ptr<internal::WhaleStftKissRfft>& slot, int n_fft, int sample_rate);

    static void compute_rms_cpu_kiss(
        internal::WhaleStftKissRfft& stft,
        const std::vector<float>& mono,
        int hop_length,
        int latent_frames,
        std::vector<float>& rms_dbfs_out);

    std::unique_ptr<internal::WhaleStftKissRfft> m_stft_16k;

    static void compute_cqt_cpu_kiss(
        internal::WhaleStftKissRfft& stft,
        const std::vector<float>& mono,
        int hop_length,
        int latent_frames,
        int n_bins,
        int top_k,
        std::vector<float>& cqt_row_major);

    static void compute_rms_cqt_cpu_fused_kiss(
        internal::WhaleStftKissRfft& stft,
        const std::vector<float>& mono,
        int hop_length,
        int latent_frames,
        int n_bins,
        int top_k,
        std::vector<float>& rms_dbfs_out,
        std::vector<float>& cqt_row_major);
};

} // namespace sao
