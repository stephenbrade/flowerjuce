#pragma once

#include "ZenonPipelineConfig.h"
#include "DitSelfForcingModel.h"
#include "T5Encoder.h"
#include "IVaeDecoder.h"
#include "NumberEmbedder.h"
#include "SaosCfgBatch.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sao {

/// Block-autoregressive SAOS self-forcing inference pipeline.
///
/// Each call to generate_single_block():
///   1. T5-encodes the text prompt.
///   2. Embeds seconds_total.
///   3. Runs the pingpong sampler (steps pingpong steps):
///      - Step 0: prefill ONNX (full context+decoder pass, populates KV cache).
///      - Steps 1+: decode ONNX (decoder-only, reuses KV cache).
///      Double-CFG (B=3 batch) applied at each step.
///   4. VAE-decodes the novel block_size latent frames.
///   5. Updates the carry buffer (sliding inpaint_input window).
class SaosSelfForcingPipeline {
public:
    explicit SaosSelfForcingPipeline(const ZenonPipelineConfig& config);

    /// Generate one block of audio (block_size latent frames = ~0.93 s at 44.1 kHz).
    ///
    /// Args:
    ///     input_ids:             T5 token IDs (length 64).
    ///     attention_mask:        T5 attention mask (length 64).
    ///     rms_block:             A-weighted RMS controls, flat (latent_length,) in dBFS.
    ///     cqt_block:             CQT controls, flat (128, latent_length) row-major.
    ///     seed:                  RNG seed for this block.
    ///     inpaint_carry_in:      If non-null, (C, latent_length) inpaint context buffer from previous block.
    ///                            Null triggers cold-start (zero context).
    ///     inpaint_carry_out:     If non-null, receives the updated carry buffer after generation.
    ///     precomputed_t5_masked: If non-null, skip T5 ONNX encode and use these (64 * cond_token_dim)
    ///                            masked embeddings directly. Caller is responsible for masking by
    ///                            attention_mask.
    ///
    /// Returns:
    ///     Planar stereo PCM, (2 * block_size * downsampling_ratio) samples = [L..., R...].
    std::vector<float> generate_single_block(
        const std::vector<int64_t>& input_ids,
        const std::vector<int64_t>& attention_mask,
        const std::vector<float>& rms_block,
        const std::vector<float>& cqt_block,
        uint32_t seed,
        float cfg_scale,
        float input_add_cfg_scale,
        const std::vector<float>* inpaint_carry_in  = nullptr,
        std::vector<float>* inpaint_carry_out        = nullptr,
        const std::vector<float>* precomputed_t5_masked = nullptr
    );

    /// After generate_single_block, returns the masked T5 embeddings from the last call
    /// (attention_mask already applied). Can be cached by the caller and passed back via
    /// precomputed_t5_masked to skip T5 ONNX on subsequent blocks with the same prompt.
    const std::vector<float>& last_masked_t5_embeddings() const { return m_last_t5_masked; }

    struct BlockTimings {
        double t5_ms      = 0.0;
        double cond_ms    = 0.0;
        double dit_ms     = 0.0;
        double vae_ms     = 0.0;
        double carry_ms   = 0.0;
        double total_ms   = 0.0;
    };
    const BlockTimings& last_block_timings() const { return m_last_timings; }

    void set_verbose(bool v) { m_verbose = v; }

private:
    ZenonPipelineConfig    m_config;
    std::unique_ptr<T5Encoder>           m_t5;
    std::unique_ptr<DitSelfForcingModel> m_dit;
    std::unique_ptr<IVaeDecoder>         m_vae_decoder;
    std::unique_ptr<NumberEmbedder>      m_number_embedder;
    bool                   m_verbose = false;
    std::vector<float>     m_last_t5_masked;
    BlockTimings           m_last_timings;

    static constexpr int kT5SeqLen = 64;
};

} // namespace sao
