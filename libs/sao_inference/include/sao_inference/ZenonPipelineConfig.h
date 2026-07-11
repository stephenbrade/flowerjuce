#pragma once

#include "InputAddTensor.h"
#include <string>
#include <vector>

namespace sao {

/// Distribution shift parameters for rectified flow sampling.
///
/// Loaded from the "distribution_shift" object in the manifest.
/// When present, the time schedule is shifted via time_shift() before sampling.
struct DistributionShiftConfig {
    float base_shift = 0.5f;
    float max_shift = 1.15f;
    int min_length = 256;
    int max_length = 4096;
    bool enabled = false;
};

/// Pipeline configuration loaded from zenon_pipeline_manifest.json.
///
/// This is the single source of truth for the C++ side. No dimensions,
/// key names, or architectural decisions should be hardcoded elsewhere.
///
/// Manifest fields:
///     sample_rate, sample_size, latent_dim, latent_length, downsampling_ratio,
///     cond_token_dim, global_cond_dim, embed_dim, cross_attn_cond_ids,
///     global_cond_ids, input_add_keys[], distribution_shift{}, diffusion_objective,
///     vae_scale, onnx_files{}, number_embedder_weights_dir
///     Optional Whale-only onnx_files keys: whale_rms_control, whale_cqt_control (paths relative to manifest;
///     see models/whale/live_controls_onnx.txt). ONNX parity is vs training/Python extractors, not the CPU
///     Kiss STFT + top-k surrogate used when these keys are absent.
struct ZenonPipelineConfig {
    std::string manifest_dir;

    int sample_rate = 44100;
    int sample_size = 524288;
    int latent_dim = 64;
    int latent_length = 256;
    int downsampling_ratio = 2048;
    int cond_token_dim = 768;
    int global_cond_dim = 768;
    int embed_dim = 1024;

    std::vector<std::string> cross_attn_cond_ids;
    std::vector<std::string> global_cond_ids;
    std::vector<InputAddKeyDescriptor> input_add_keys;

    DistributionShiftConfig dist_shift;
    std::string diffusion_objective = "rectified_flow";
    float vae_scale = 1.0f;

    std::string t5_onnx_path;
    std::string dit_onnx_path;
    std::string vae_encoder_onnx_path;
    std::string vae_decoder_onnx_path;
    /// Optional: ONNX paths with float16 I/O (StreamGen / InferenceWorker: set env ``SAO_WHALE_FP16_MODELS=1``
    /// so ``WhalePipeline`` prefers these when non-empty).
    /// Empty means fall back to the paths above (dtype is inferred from each ONNX session).
    std::string t5_onnx_fp16_path;
    std::string dit_onnx_fp16_path;
    std::string vae_encoder_onnx_fp16_path;
    std::string vae_decoder_onnx_fp16_path;
    /// Optional Whale-only: ONNX models for live RMS / CQT (input ``waveform`` [1,N], outputs per ``WhaleControlsOnnxModels``).
    std::string whale_rms_control_onnx_path;
    std::string whale_cqt_control_onnx_path;
    std::string number_embedder_weights_dir;

    /// Optional whale manifest: resolved paths to silence init stats (`silence_stats.json` + binaries).
    /// Empty when the manifest omits `silence_mean` / `silence_scale`.
    std::string silence_stats_json_path;
    std::string silence_mean_bin_path;
    std::string silence_scale_bin_path;

    // -----------------------------------------------------------------------
    // Enc-Dec block-AR (same architecture as Whale, configurable context size)
    // -----------------------------------------------------------------------
    /// Context (prefix) latent frames for enc-dec models. block_latent = latent_length - enc_dec_context_latents.
    /// 0 means this is NOT an enc-dec model.
    int enc_dec_context_latents = 0;

    // -----------------------------------------------------------------------
    // SAOS Self-Forcing (arc-distilled DiT with KV-cache prefill+decode)
    // -----------------------------------------------------------------------
    /// Prefill ONNX: processes full context window (context_size + block_size frames),
    /// emits v + 64 KV-cache tensors (32 self-attn + 32 cross-attn).
    std::string dit_prefill_onnx_path;
    /// Decode ONNX: takes 73 inputs (9 standard + 64 cache), emits v for block_size frames.
    std::string dit_decode_onnx_path;
    /// Number of context (encoder) frames passed to the prefill model.
    int context_size = 0;
    /// Number of novel decoder frames generated per decode step.
    /// 0 means this is NOT an SAOS self-forcing model.
    int block_size = 0;
    /// Pingpong (rectified-flow) sampler steps per block.
    int num_pingpong_steps = 10;
    /// Text guidance scale (s_T in double-CFG).
    float cfg_scale = 6.0f;
    /// input_add guidance scale (s_I in double-CFG).
    float input_add_cfg_scale = 1.0f;

    /// When true, VAE uses MLX Metal (see manifest `mlx/` paths) instead of ONNX CPU.
    bool use_mlx_vae = false;
    std::string mlx_vae_weights_path;
    std::string mlx_vae_config_path;

    bool use_cuda = false;
    bool use_coreml = false;

    /// PassThrough conditioner ranges (``whale_saos_rms_cqt.json`` / manifest). Used when padding
    /// sliding RMS/CQT windows: pad with ``*_pass_through_min`` so normalization maps padding to 0.
    float rms_pass_through_min = -40.0f;
    float rms_pass_through_max = 12.0f;
    float cqt_pass_through_min = 0.0f;
    float cqt_pass_through_max = 1.0f;

    /// When false, skip the global-max-80dB dynamic floor in compute_rms_a_weighted_16k,
    /// letting raw dB values pass through (only clamped to kMinDB=-100).
    bool rms_use_global_db_floor = true;

    /// CQT top-k binarization (native librosa + Kiss CPU paths). ONNX ``whale_cqt_control`` bakes in k.
    int cqt_top_k = 4;

    /// Load configuration from a zenon_pipeline_manifest.json file.
    ///
    /// Args:
    ///     manifest_path: Path to the manifest JSON file.
    ///
    /// Populates all fields and resolves ONNX file paths relative to the
    /// manifest's parent directory.
    static ZenonPipelineConfig load(const std::string& manifest_path);
};

} // namespace sao
