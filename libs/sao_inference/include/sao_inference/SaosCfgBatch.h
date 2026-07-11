#pragma once

#include "InputAddTensor.h"
#include <string>
#include <unordered_set>
#include <vector>

namespace sao {

/// Double Classifier-Free Guidance (double-CFG) batch builder and output combiner.
///
/// Given single-item (B=1) inputs, builds a B=3 batch:
///   [cond, partial, uncond]
///   - cond    = fully conditioned (text + input_add)
///   - partial = text zeroed, input_add preserved
///   - uncond  = text zeroed, input_add zeroed EXCEPT _CFG_MASK_IDS channels
///
/// Combined output:
///   v = uncond + s_I * (partial - uncond) + s_T * (cond - partial)
///
/// The channels that survive zeroing in the uncond branch are defined by
/// cfg_mask_ids (defaults to {"inpaint_mask", "inpaint_masked_input"} per Python).
struct SaosCfgBatch {
    /// Names of input_add channels that are preserved (not zeroed) in the uncond branch.
    static const std::unordered_set<std::string> default_cfg_mask_ids;

    /// Build a B=3 batch from B=1 inputs.
    ///
    /// Args:
    ///     x:                  (1, C, T) noisy latent → replicated ×3
    ///     t:                  (1,) timestep → replicated ×3
    ///     cross_attn_cond:    (1, seq_len, cond_dim) T5; zeroed for partial/uncond
    ///     global_embed:       (1, global_dim); replicated ×3 (seconds_total is always kept)
    ///     enc_enc_mask:       (1, 1, T); replicated ×3
    ///     input_add:          named tensors; uncond branch zeroes non-mask-id channels
    ///     cfg_mask_ids:       channel names to preserve in uncond (default: inpaint_mask / inpaint_masked_input)
    ///
    ///     [out] x3:            (3, C, T)
    ///     [out] t3:            (3,)
    ///     [out] cross3:        (3, seq_len, cond_dim)
    ///     [out] glob3:         (3, global_dim)
    ///     [out] enc3:          (3, 1, T)
    ///     [out] input_add3:    same names, channels (3, C_key, T)
    static void build_b3_batch(
        const std::vector<float>& x,
        const std::vector<float>& t,
        const std::vector<float>& cross_attn_cond,
        const std::vector<float>& global_embed,
        const std::vector<float>& enc_enc_mask,
        const std::vector<InputAddTensor>& input_add,
        int C, int T, int seq_len, int cond_dim,
        // outputs
        std::vector<float>& x3,
        std::vector<float>& t3,
        std::vector<float>& cross3,
        std::vector<float>& glob3,
        std::vector<float>& enc3,
        std::vector<InputAddTensor>& input_add3,
        const std::unordered_set<std::string>& cfg_mask_ids = default_cfg_mask_ids
    );

    /// Combine B=3 velocity output using double-CFG formula.
    ///
    ///   v = v_uncond + s_I*(v_partial - v_uncond) + s_T*(v_cond - v_partial)
    ///
    /// Args:
    ///     v3:    (3, C, T) raw velocity from the ONNX model
    ///     C:     latent channels
    ///     T:     latent frames
    ///     s_T:   text guidance scale
    ///     s_I:   input_add guidance scale
    ///
    /// Returns:
    ///     (1, C, T) combined velocity
    static std::vector<float> combine_double_cfg(
        const std::vector<float>& v3,
        int C, int T,
        float s_T, float s_I
    );
};

} // namespace sao
