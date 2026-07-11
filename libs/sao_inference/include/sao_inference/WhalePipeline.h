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

/// Block autoregressive whale inference (RMS + CQT controls), ONNX DiT + shared Zenon T5/VAE.
/// Control flow mirrors `generate_diffusion_cond_blockar_test` in stable_audio_tools (outpaint, enc-enc mask).
class WhalePipeline {
public:
    /// \param use_fp16_models If true, prefer manifest ``*_fp16`` ONNX paths when set and use FP16 NumberEmbedder compute.
    explicit WhalePipeline(const ZenonPipelineConfig& config, bool use_fp16_models = false);

    /// Planar stereo audio `(2 * num_samples)` = [L..., R...] per `OnnxVaeEncoder`.
    /// `ref_audio` / `init_audio` must be padded to `config.sample_size` externally.
    /// If `rms_npy_path` / `cqt_npy_path` non-empty, load controls from disk; else compute RMS in C++
    /// and require `cqt_npy_path` or leave CQT zeros (caller should pass `--cqt-npy`).
    /// ``dump_controls_dir``: if non-empty, save ``block_XXXX_rms.npy`` / ``block_XXXX_cqt.npy`` (shapes (1,W), (128,W))
    /// after PassThrough + mask rules, matching Python ORT dumps.
    /// ``dump_block_controls_only``: slice+assemble per block only (no DiT / VAE); returns empty audio.
    /// ``dump_full_rms_npy``: if non-empty, write the full-length RMS curve (``T_full`` floats, latent-frame
    /// rate, same units as ``--rms-npy`` / ``whale_extract_rms_controls``) after load or C++ computation.
    /// ``dump_full_cqt_npy``: if non-empty, write ``cqt_full`` as float32 ``(128, T_full)`` (row-major),
    /// same layout as ``--cqt-npy`` / ``whale_load_cqt_npy``.
    /// ``whale_native_cqt_bases``: path to ``whale_librosa_cqt_bases.npz`` (see
    /// ``stable-audio-tools/scripts/export_whale_librosa_cqt_bases.py``) for native C++ CQT matching librosa.
    /// If non-empty and the file exists, used when ``cqt_npy_path`` is empty (before any Python subprocess fallback).
    ///
    /// ``inpaint_carry_in`` / ``inpaint_carry_out``: optional ``latent_dim * latent_length`` row-major latent
    /// inpaint buffer (sliding ``inpaint_input`` in ``generate_diffusion_cond_blockar_test``). Valid carry-in
    /// skips silence-based init. After a successful decode, final sliding state is written to ``inpaint_carry_out``.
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

    /// Single-block live inference: one DiT pass producing ``block_latent`` (47) novel latents,
    /// VAE-decoded to ``kBlockSizeAudio`` (96256) stereo samples.  Designed for StreamGen live
    /// mode where each job advances by exactly one block.
    ///
    /// ``rms_block`` / ``cqt_block``: pre-sized to ``(1, W)`` and ``(128, W)`` respectively —
    /// caller supplies the full 255-frame control window (no internal ``slice_control_window``).
    /// ``inpaint_carry_in`` / ``inpaint_carry_out``: sliding ``(C, W)`` inpaint buffer across jobs.
    /// Null ``carry_in`` triggers cold-start silence initialization.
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

    const ZenonTimingReport& timing() const { return m_timing; }
    void set_verbose(bool verbose) { m_verbose = verbose; }

    /// When true, `generate_single_block` decodes the full W-frame sampled window
    /// through the VAE and slices out the novel-tail audio (slowest, most context).
    /// When false (default), decodes the last 100 latent frames of the sampled window
    /// and slices the novel block audio (see `WhalePipeline.cpp`).
    /// Toggled at runtime via `SAO_WHALE_FULL_VAE_DECODE=1` or `set_full_vae_decode(true)`.
    void set_full_vae_decode(bool on) { m_full_vae_decode = on; }
    bool full_vae_decode() const { return m_full_vae_decode; }

private:
    ZenonPipelineConfig m_config;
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
