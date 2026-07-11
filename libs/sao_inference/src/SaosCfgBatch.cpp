#include "sao_inference/SaosCfgBatch.h"
#include <cassert>
#include <cstring>
#include <stdexcept>

namespace sao {

const std::unordered_set<std::string> SaosCfgBatch::default_cfg_mask_ids = {
    "inpaint_mask",
    "inpaint_masked_input"
};

// ---------------------------------------------------------------------------
// Helper: tile a flat buffer 3× into dst.
// ---------------------------------------------------------------------------
static void tile3(const float* src, size_t n, float* dst)
{
    std::memcpy(dst,         src, n * sizeof(float));
    std::memcpy(dst + n,     src, n * sizeof(float));
    std::memcpy(dst + 2 * n, src, n * sizeof(float));
}

// ---------------------------------------------------------------------------
// build_b3_batch
// ---------------------------------------------------------------------------
void SaosCfgBatch::build_b3_batch(
    const std::vector<float>& x,
    const std::vector<float>& t,
    const std::vector<float>& cross_attn_cond,
    const std::vector<float>& global_embed,
    const std::vector<float>& enc_enc_mask,
    const std::vector<InputAddTensor>& input_add,
    int C, int T, int seq_len, int cond_dim,
    std::vector<float>& x3,
    std::vector<float>& t3,
    std::vector<float>& cross3,
    std::vector<float>& glob3,
    std::vector<float>& enc3,
    std::vector<InputAddTensor>& input_add3,
    const std::unordered_set<std::string>& cfg_mask_ids)
{
    const size_t x_n    = static_cast<size_t>(C) * T;
    const size_t t_n    = 1;
    const size_t cross_n = static_cast<size_t>(seq_len) * cond_dim;
    const size_t glob_n  = static_cast<size_t>(cond_dim);
    const size_t enc_n   = static_cast<size_t>(T);

    assert(x.size() == x_n);
    assert(t.size() == t_n);
    assert(cross_attn_cond.size() == cross_n);
    assert(global_embed.size() == glob_n);
    assert(enc_enc_mask.size() == enc_n);

    // x, t, global_embed, enc_enc_mask: tile ×3 (same for all branches)
    x3.resize(3 * x_n);    tile3(x.data(),             x_n,    x3.data());
    t3.resize(3 * t_n);    tile3(t.data(),             t_n,    t3.data());
    glob3.resize(3 * glob_n); tile3(global_embed.data(), glob_n, glob3.data());
    enc3.resize(3 * enc_n);   tile3(enc_enc_mask.data(), enc_n,  enc3.data());

    // cross_attn_cond: [cond, zeros, zeros]
    cross3.assign(3 * cross_n, 0.0f);
    std::memcpy(cross3.data(), cross_attn_cond.data(), cross_n * sizeof(float));
    // partial (index 1) and uncond (index 2) remain zero

    // input_add: build 3× tensors
    // cond    (0): original data
    // partial (1): same as cond  (text zeroed, input_add kept)
    // uncond  (2): zero non-cfg_mask_id channels
    input_add3.clear();
    input_add3.reserve(input_add.size());

    for (const auto& src : input_add) {
        const size_t ch_n = static_cast<size_t>(src.channels) * T;
        InputAddTensor dst;
        dst.name     = src.name;
        dst.channels = src.channels;
        dst.data.resize(3 * ch_n);

        // slot 0 = cond (original)
        std::memcpy(dst.data.data(),          src.data.data(), ch_n * sizeof(float));
        // slot 1 = partial (same as cond)
        std::memcpy(dst.data.data() + ch_n,   src.data.data(), ch_n * sizeof(float));
        // slot 2 = uncond: copy first, then zero non-mask channels
        std::memcpy(dst.data.data() + 2*ch_n, src.data.data(), ch_n * sizeof(float));
        if (cfg_mask_ids.find(src.name) == cfg_mask_ids.end()) {
            // Zero the uncond slot for non-mask channels
            std::fill(dst.data.data() + 2*ch_n,
                      dst.data.data() + 3*ch_n, 0.0f);
        }

        input_add3.push_back(std::move(dst));
    }
}

// ---------------------------------------------------------------------------
// combine_double_cfg
// ---------------------------------------------------------------------------
std::vector<float> SaosCfgBatch::combine_double_cfg(
    const std::vector<float>& v3,
    int C, int T,
    float s_T, float s_I)
{
    const size_t n = static_cast<size_t>(C) * T;
    assert(v3.size() == 3 * n);

    // Batch layout: [cond (0), partial (1), uncond (2)]
    const float* v_cond    = v3.data();
    const float* v_partial = v3.data() + n;
    const float* v_uncond  = v3.data() + 2 * n;

    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = v_uncond[i]
               + s_I * (v_partial[i] - v_uncond[i])
               + s_T * (v_cond[i]    - v_partial[i]);
    }
    return out;
}

} // namespace sao
