#pragma once

#include "ZenonPipeline.h"
#include "ZenonPipelineConfig.h"
#include "RectifiedFlowSampler.h"
#include "T5Encoder.h"
#include "DiTInpaintModel.h"
#include "IVaeDecoder.h"
#include "IVaeEncoder.h"
#include "NumberEmbedder.h"

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace sao {

/// Block-autoregressive enc-dec inference (RMS + CQT controls), ONNX DiT + shared Zenon T5/VAE.
///
/// Structurally identical to WhalePipeline but with configurable context/block latent split
/// (from manifest `enc_dec.context_latents`) and zero-initialization instead of silence stats.
class EncDecPipeline {
public:
    explicit EncDecPipeline(const ZenonPipelineConfig& config, bool use_fp16_models = false);

    /// Single-block live inference: one DiT pass producing `block_latent` novel latents,
    /// VAE-decoded to stereo audio samples.
    ///
    /// `rms_block` / `cqt_block`: pre-sized to `(1, W)` and `(128, W)` respectively.
    /// `inpaint_carry_in` / `inpaint_carry_out`: sliding `(C, W)` inpaint buffer across jobs.
    /// Null `carry_in` triggers cold-start zero initialization.
    std::vector<float> generate_single_block(
        const std::vector<int64_t>& input_ids,
        const std::vector<int64_t>& attention_mask,
        const std::vector<float>& rms_block,
        const std::vector<float>& cqt_block,
        uint32_t seed,
        int steps,
        float cfg_scale,
        const std::vector<float>* inpaint_carry_in,
        std::vector<float>* inpaint_carry_out,
        const std::string& dump_tensor_dir = {},
        int dump_job_id = -1);

    /// Full multi-block generate (offline / CLI).
    std::vector<float> generate(
        const std::vector<int64_t>& input_ids,
        const std::vector<int64_t>& attention_mask,
        const std::vector<float>& ref_audio_planar,
        const std::vector<float>& init_audio_planar,
        const std::string& rms_npy_path,
        const std::string& cqt_npy_path,
        int latent_frames_cap,
        uint32_t seed,
        int steps,
        float cfg_scale,
        StepCallback callback = nullptr,
        const std::string& dump_controls_dir = std::string(),
        bool dump_block_controls_only = false,
        const std::string& dump_full_rms_npy = std::string(),
        const std::string& dump_full_cqt_npy = std::string(),
        const std::string& whale_native_cqt_bases = std::string(),
        const std::string& librosa_cqt_script = std::string(),
        const std::string& python_for_librosa_cqt = std::string("python3"),
        const std::vector<float>* rms_controls_override = nullptr,
        const std::vector<float>* cqt_controls_override = nullptr,
        const std::vector<float>* inpaint_carry_in = nullptr,
        std::vector<float>* inpaint_carry_out = nullptr);

    const ZenonTimingReport& timing() const { return m_timing; }
    void set_verbose(bool verbose) { m_verbose = verbose; }
    void set_full_vae_decode(bool on) { m_full_vae_decode = on; }
    bool full_vae_decode() const { return m_full_vae_decode; }

    int context_latents() const { return m_context_latents; }
    int block_latents() const { return m_block_latents; }

private:
    ZenonPipelineConfig m_config;
    int m_context_latents;
    int m_block_latents;
    std::unique_ptr<T5Encoder> m_t5;
    std::unique_ptr<DiTInpaintModel> m_dit;
    std::unique_ptr<IVaeEncoder> m_vae_encoder;
    std::unique_ptr<IVaeDecoder> m_vae_decoder;
    std::unique_ptr<NumberEmbedder> m_number_embedder;
    ZenonTimingReport m_timing{};
    bool m_verbose = true;
    bool m_full_vae_decode = false;
};

} // namespace sao
