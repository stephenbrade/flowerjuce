#pragma once

#include "OnnxModel.h"
#include "InputAddTensor.h"
#include <string>
#include <vector>

namespace sao {

/// Two-phase DiT for SAOS self-forcing (arc-distilled model with KV-cache).
///
/// Prefill ONNX (9 inputs → 66 outputs):
///   Standard inputs: x, t, cross_attn_cond, global_embed, enc_enc_mask,
///                    inpaint_mask, inpaint_masked_input, rms, cqt
///   Outputs: v(B,64,240), encoder_output(B,64,230),
///            sa_cache_k_0..15 / sa_cache_v_0..15  (B,8,230,128)
///            xa_cache_k_0..15 / xa_cache_v_0..15  (B,8,65,128)
///
/// Decode ONNX (9 standard + 64 cache = 73 inputs → 1 output):
///   Same 9 standard inputs + 64 cache tensors → v(B,64,10)
///
/// Usage:
///   1. Call prefill() once per new context window.
///      This populates the internal KV cache.
///   2. Call decode() for each subsequent block of block_size frames.
///      The internal cache is NOT updated after decode (it is the fixed
///      encoder-side context; new tokens are provided via inpaint_masked_input).
class DitSelfForcingModel {
public:
    /// Load both ONNX sessions.
    ///
    /// Args:
    ///     prefill_onnx_path: Path to saos_self_forcing_dit_prefill.onnx
    ///     decode_onnx_path:  Path to saos_self_forcing_dit_decode.onnx
    ///     depth:       Number of transformer layers (default 16).
    ///     context_size: Number of encoder frames in self-attn KV cache (default 230).
    ///     t5_len:      Cross-attention sequence length (default 65).
    ///     kv_heads:    Attention heads (default 8).
    ///     head_dim:    Attention head dimension (default 128).
    ///     use_cuda:    If true, use CUDA EP for both sessions.
    explicit DitSelfForcingModel(
        const std::string& prefill_onnx_path,
        const std::string& decode_onnx_path,
        int depth       = 16,
        int context_size = 230,
        int t5_len      = 65,
        int kv_heads    = 8,
        int head_dim    = 128,
        bool use_cuda   = false
    );

    /// Run the prefill pass and cache the resulting KV tensors internally.
    ///
    /// Args:
    ///     x:                    (B, C, T) noisy latent
    ///     t:                    (B,) timestep
    ///     cross_attn_cond:      (B, seq_len, cond_dim) T5 + seconds_total
    ///     global_embed:         (B, global_dim)
    ///     enc_enc_mask:         (B, 1, T)
    ///     input_add:            named input_add tensors in manifest order
    ///     batch_size:           B
    ///     seq_len:              cross-attention sequence length
    ///     latent_channels:      C
    ///     latent_length:        T (= context_size + block_size)
    ///     cond_dim:             conditioning token dimension
    ///
    /// Returns:
    ///     Predicted velocity v, flat row-major (B, C, T).
    std::vector<float> prefill(
        const std::vector<float>& x,
        const std::vector<float>& t,
        const std::vector<float>& cross_attn_cond,
        const std::vector<float>& global_embed,
        const std::vector<float>& enc_enc_mask,
        const std::vector<InputAddTensor>& input_add,
        int batch_size,
        int seq_len,
        int latent_channels,
        int latent_length,
        int cond_dim
    );

    /// Run the decode pass using the cached KV tensors.
    ///
    /// Identical parameters to prefill(). The difference is that x has
    /// block_size frames in the decoder region (positions context_size..T-1).
    ///
    /// Returns:
    ///     Predicted velocity v for block_size frames, flat (B, C, block_size).
    std::vector<float> decode(
        const std::vector<float>& x,
        const std::vector<float>& t,
        const std::vector<float>& cross_attn_cond,
        const std::vector<float>& global_embed,
        const std::vector<float>& enc_enc_mask,
        const std::vector<InputAddTensor>& input_add,
        int batch_size,
        int seq_len,
        int latent_channels,
        int latent_length,
        int cond_dim
    );

    /// Clear the internal KV cache (call before processing a new audio clip).
    void clear_cache();

    /// Returns true if the prefill cache has been populated.
    bool has_cache() const { return !m_sa_cache.empty(); }

    /// Cached encoder output from the last prefill call, shape (B, C, context_size).
    /// Used to reconstruct full latent frames for VAE decode.
    const std::vector<float>& encoder_output() const { return m_encoder_output; }

private:
    OnnxModel m_prefill_model;
    OnnxModel m_decode_model;

    int m_depth;
    int m_context_size;
    int m_t5_len;
    int m_kv_heads;
    int m_head_dim;

    // Cached encoder postprocess_conv output from prefill, (B, C, context_size)
    std::vector<float> m_encoder_output;

    // Flat float storage for KV caches, each (B, kv_heads, seq, head_dim).
    // m_sa_cache[2*i]   = sa_cache_k_i
    // m_sa_cache[2*i+1] = sa_cache_v_i
    // m_xa_cache[2*i]   = xa_cache_k_i
    // m_xa_cache[2*i+1] = xa_cache_v_i
    std::vector<std::vector<float>> m_sa_cache;  // 2*depth entries
    std::vector<std::vector<float>> m_xa_cache;  // 2*depth entries

    // Shapes for the cached tensors (populated on first prefill)
    std::vector<int64_t> m_sa_cache_shape;  // {B, kv_heads, context_size, head_dim}
    std::vector<int64_t> m_xa_cache_shape;  // {B, kv_heads, t5_len, head_dim}

    // Pre-built ONNX input name strings for cache tensors
    std::vector<std::string> m_sa_k_names;  // "sa_cache_k_0".."sa_cache_k_{depth-1}"
    std::vector<std::string> m_sa_v_names;  // "sa_cache_v_0"..
    std::vector<std::string> m_xa_k_names;  // "xa_cache_k_0"..
    std::vector<std::string> m_xa_v_names;  // "xa_cache_v_0"..

    std::vector<Ort::Value> m_run_forward(
        OnnxModel& model,
        const std::vector<float>& x,
        const std::vector<float>& t,
        const std::vector<float>& cross_attn_cond,
        const std::vector<float>& global_embed,
        const std::vector<float>& enc_enc_mask,
        const std::vector<InputAddTensor>& input_add,
        int batch_size, int seq_len, int latent_channels, int latent_length, int cond_dim,
        bool include_cache_inputs  // true for decode
    );
};

} // namespace sao
