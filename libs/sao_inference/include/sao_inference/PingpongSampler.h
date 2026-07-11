#pragma once

#include "DitSelfForcingModel.h"
#include "SaosCfgBatch.h"
#include "InputAddTensor.h"
#include <functional>
#include <vector>

namespace sao {

/// Rectified-flow ping-pong sampler for SAOS self-forcing.
///
/// Implements the distilled model sampling loop:
///   for each step i from sigma_max→0:
///     1. noise the context region of x via inpaint_mask/inpaint_masked_input
///     2. call DiT (prefill on step 0, decode on subsequent steps)
///     3. euler step: x = (1-t_next)*denoised + t_next*noise
///   At the end, restore context from inpaint_masked_input.
///
/// Both prefill and decode use the same double-CFG batch (B=3 → combine → B=1).
class PingpongSampler {
public:
    /// Model call signature (after CFG batch is built externally).
    /// Args: x(1,C,T), t(1), cross(1,S,D), glob(1,D), enc_mask(1,1,T),
    ///       input_add(1 batch), seq_len, C, T, D
    /// Returns: v(1,C,T)
    using ModelFn = std::function<std::vector<float>(
        const std::vector<float>& /* x */,
        const std::vector<float>& /* t */,
        const std::vector<float>& /* cross_attn_cond */,
        const std::vector<float>& /* global_embed */,
        const std::vector<float>& /* enc_enc_mask */,
        const std::vector<InputAddTensor>& /* input_add */,
        int /* seq_len */, int /* C */, int /* T */, int /* cond_dim */
    )>;

    /// Run the full pingpong sampling loop for one block.
    ///
    /// Args:
    ///     model_fn:           Callable that runs (prefill or decode) and returns v.
    ///                         Called with B=1 inputs; the implementation applies
    ///                         double-CFG batching internally.
    ///     x_init:             (1, C, T) initial noisy latent (noise in decoder region).
    ///     cross_attn_cond:    (1, seq_len, cond_dim) T5 conditioning.
    ///     global_embed:       (1, cond_dim) global embed (seconds_total).
    ///     enc_enc_mask:       (1, 1, T) encoder mask.
    ///     inpaint_mask:       (1, 1, T) 1=context, 0=decoder frames.
    ///     inpaint_masked_input: (1, C, T) clean context latent (decoder region is zero).
    ///     input_add:          other input_add tensors (rms, cqt) as B=1 tensors.
    ///     steps:              number of pingpong steps.
    ///     sigma_max:          starting noise level (default 1.0).
    ///     cfg_scale:          text guidance scale (s_T).
    ///     input_add_cfg_scale: input_add guidance scale (s_I).
    ///     seq_len, C, T, cond_dim: dimensions.
    ///
    /// Returns:
    ///     (1, C, T) denoised latent.
    static std::vector<float> sample(
        const ModelFn& model_fn,
        const std::vector<float>& x_init,
        const std::vector<float>& cross_attn_cond,
        const std::vector<float>& global_embed,
        const std::vector<float>& enc_enc_mask,
        const std::vector<float>& inpaint_mask,
        const std::vector<float>& inpaint_masked_input,
        const std::vector<InputAddTensor>& input_add,
        int steps,
        float sigma_max,
        float cfg_scale,
        float input_add_cfg_scale,
        int seq_len, int C, int T, int cond_dim
    );
};

} // namespace sao
