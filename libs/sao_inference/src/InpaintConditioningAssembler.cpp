#include "sao_inference/InpaintConditioningAssembler.h"
#include "sao_inference/DebugWhaleEnv.h"
#include <algorithm>
#include <cassert>
#include <iostream>

namespace sao {

/// Match ``PassThroughConditioner`` (Python ``conditioners.py``): clamp to [min,max] then map to ~[0,1].
/// ONNX ``to_input_add_embed`` was trained on these normalized values, not raw dB / raw CQT magnitudes.
static void pass_through_normalize_inplace(std::vector<float>& data, float min_val, float max_val)
{
    const float denom = max_val - min_val;
    if (denom <= 0.0f) {
        return;
    }
    for (float& v : data) {
        const float x = std::max(min_val, std::min(max_val, v));
        v = (x - min_val) / denom;
    }
}

static void apply_mask_rule(
    std::vector<float>& data,
    const std::vector<float>& mask,
    MaskRule rule,
    int channels,
    int length)
{
    assert(static_cast<int>(mask.size()) == length);

    if (rule == MaskRule::pass_through) {
        return;
    }

    assert(static_cast<int>(data.size()) == channels * length);

    for (int c = 0; c < channels; ++c) {
        for (int t = 0; t < length; ++t) {
            float m = mask[t];
            float factor = (rule == MaskRule::multiply_by_mask) ? m : (1.0f - m);
            data[c * length + t] *= factor;
        }
    }
}

InpaintConditioning assemble_inpaint_conditioning(
    const std::vector<float>& t5_embeddings,
    int t5_seq_len,
    const std::vector<float>& seconds_total_embed,
    int embed_dim,
    const std::vector<float>& streamgen_latent,
    const std::vector<float>& inpaint_mask,
    const std::vector<float>& inpaint_masked_input,
    const std::vector<InputAddKeyDescriptor>& key_descriptors,
    int latent_channels,
    int latent_length)
{
    InpaintConditioning cond;

    cond.cross_attn_seq_len = t5_seq_len + 1;
    cond.cross_attn_cond.reserve(cond.cross_attn_seq_len * embed_dim);
    cond.cross_attn_cond.insert(cond.cross_attn_cond.end(),
                                 t5_embeddings.begin(), t5_embeddings.end());
    cond.cross_attn_cond.insert(cond.cross_attn_cond.end(),
                                 seconds_total_embed.begin(), seconds_total_embed.end());

    cond.global_embed = seconds_total_embed;

    for (const auto& desc : key_descriptors) {
        InputAddTensor add;
        add.name = desc.name;
        add.channels = desc.channels;

        if (desc.name == "streamgen_latent") {
            add.data = streamgen_latent;
        } else if (desc.name == "inpaint_mask") {
            add.data = inpaint_mask;
        } else if (desc.name == "inpaint_masked_input") {
            add.data = inpaint_masked_input;
        } else {
            std::cerr << "[InpaintConditioningAssembler] Unknown input_add key: "
                      << desc.name << ", filling with zeros" << std::endl;
            add.data.resize(desc.channels * latent_length, 0.0f);
        }

        assert(static_cast<int>(add.data.size()) == desc.channels * latent_length);

        apply_mask_rule(add.data, inpaint_mask, desc.mask_rule, desc.channels, latent_length);

        cond.input_add.push_back(std::move(add));
    }

    return cond;
}

InpaintConditioning assemble_inpaint_conditioning_whale(
    const std::vector<float>& t5_embeddings,
    int t5_seq_len,
    const std::vector<float>& seconds_total_embed,
    int embed_dim,
    const std::vector<float>& inpaint_mask,
    const std::vector<float>& inpaint_masked_input,
    const std::vector<float>& rms,
    const std::vector<float>& cqt,
    const std::vector<InputAddKeyDescriptor>& key_descriptors,
    int latent_channels,
    int latent_length)
{
    (void)latent_channels;

    InpaintConditioning cond;
    cond.cross_attn_seq_len = t5_seq_len + 1;
    cond.cross_attn_cond.reserve(cond.cross_attn_seq_len * embed_dim);
    cond.cross_attn_cond.insert(cond.cross_attn_cond.end(),
                                 t5_embeddings.begin(), t5_embeddings.end());
    cond.cross_attn_cond.insert(cond.cross_attn_cond.end(),
                                 seconds_total_embed.begin(), seconds_total_embed.end());
    cond.global_embed = seconds_total_embed;

    for (const auto& desc : key_descriptors) {
        InputAddTensor add;
        add.name = desc.name;
        add.channels = desc.channels;

        if (desc.name == "inpaint_mask") {
            add.data = inpaint_mask;
        } else if (desc.name == "inpaint_masked_input") {
            add.data = inpaint_masked_input;
        } else if (desc.name == "rms") {
            add.data = rms;
            // whale_saos_rms_cqt.json: min_val -40, max_val 12 (dBFS)
            pass_through_normalize_inplace(add.data, -40.0f, 12.0f);
        } else if (desc.name == "cqt") {
            add.data = cqt;
            pass_through_normalize_inplace(add.data, 0.0f, 1.0f);
        } else {
            std::cerr << "[InpaintConditioningAssembler] Unknown whale input_add key: "
                      << desc.name << ", filling with zeros" << std::endl;
            add.data.resize(desc.channels * latent_length, 0.0f);
        }

        assert(static_cast<int>(add.data.size()) == desc.channels * latent_length);

        apply_mask_rule(add.data, inpaint_mask, desc.mask_rule, desc.channels, latent_length);

        cond.input_add.push_back(std::move(add));
    }

    cond.enc_enc_mask.resize(static_cast<size_t>(latent_length));
    for (int ti = 0; ti < latent_length; ++ti) {
        float m = inpaint_mask[static_cast<size_t>(ti)];
        cond.enc_enc_mask[static_cast<size_t>(ti)] = 1.0f - m;
    }

    if (debug_whale_env_enabled()) {
        std::cerr << "[assemble_inpaint_conditioning_whale] WHALE_DEBUG cross_attn_cond.size="
                  << cond.cross_attn_cond.size() << " (expect " << (cond.cross_attn_seq_len * embed_dim)
                  << ") global_embed.size=" << cond.global_embed.size() << " latent_length=" << latent_length
                  << std::endl;
        for (const auto& add : cond.input_add) {
            std::cerr << "[assemble_inpaint_conditioning_whale] WHALE_DEBUG input_add name=" << add.name
                      << " channels=" << add.channels << " flat_size=" << add.data.size() << " (B=1 C="
                      << add.channels << " T=" << latent_length << ")" << std::endl;
        }
    }

    return cond;
}

} // namespace sao
