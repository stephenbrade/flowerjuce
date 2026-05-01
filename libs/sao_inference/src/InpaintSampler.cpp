#include "sao_inference/InpaintSampler.h"
#include "sao_inference/DebugWhaleEnv.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>

namespace sao {

static const std::vector<float>* enc_mask_ptr_for_batch(
    const InpaintConditioning& conditioning,
    int batch_size,
    int latent_length,
    std::vector<float>& scratch_dup)
{
    if (conditioning.enc_enc_mask.empty()) {
        return nullptr;
    }
    assert(static_cast<int>(conditioning.enc_enc_mask.size()) == latent_length);
    if (batch_size == 1) {
        return &conditioning.enc_enc_mask;
    }
    scratch_dup.resize(static_cast<size_t>(2 * latent_length));
    std::memcpy(scratch_dup.data(), conditioning.enc_enc_mask.data(),
                static_cast<size_t>(latent_length) * sizeof(float));
    std::memcpy(scratch_dup.data() + latent_length, conditioning.enc_enc_mask.data(),
                static_cast<size_t>(latent_length) * sizeof(float));
    return &scratch_dup;
}

void apply_distribution_shift(
    std::vector<float>& schedule,
    const DistributionShiftConfig& config,
    int seq_len)
{
    assert(config.enabled);

    // Clamp so `seq_len < min_length` (e.g. Whale T=255 vs manifest min_length=256) does not
    // produce a negative length_ratio and corrupt the time schedule (NaNs / invalid t).
    const int min_l = std::min(seq_len, config.min_length);
    const int denom = config.max_length - min_l;
    if (denom <= 0) {
        std::cerr << "[apply_distribution_shift] invalid distribution_shift: max_length ("
                  << config.max_length << ") must be greater than min(seq_len, min_length) ("
                  << min_l << "); skipping shift" << std::endl;
        return;
    }

    const float length_ratio = static_cast<float>(seq_len - min_l) / static_cast<float>(denom);
    float mu = -(config.base_shift + (config.max_shift - config.base_shift) * length_ratio);
    float sigma = 1.0f;

    float exp_mu = std::exp(mu);

    for (size_t i = 0; i < schedule.size(); ++i) {
        float t = schedule[i];
        if (t <= 0.0f || t >= 1.0f) continue;

        float inv_term = std::pow(1.0f / (1.0f - t) - 1.0f, sigma);
        schedule[i] = 1.0f - exp_mu / (exp_mu + inv_term);
    }
}

std::vector<float> sample_euler_cfg_inpaint(
    DiTInpaintModel& dit,
    const std::vector<float>& noise,
    const InpaintConditioning& conditioning,
    const SamplerConfig& config,
    const ZenonPipelineConfig& pipeline_config,
    StepCallback callback)
{
    int C = config.latent_channels;
    int T = config.latent_length;
    int latent_size = C * T;
    int cond_dim = pipeline_config.cond_token_dim;
    int seq_len = conditioning.cross_attn_seq_len;

    assert(static_cast<int>(noise.size()) == latent_size);

    auto t_schedule = build_time_schedule(config.steps, config.sigma_max);

    if (pipeline_config.dist_shift.enabled) {
        apply_distribution_shift(t_schedule, pipeline_config.dist_shift, T);
    }

    std::vector<float> x = noise;

    std::vector<float> enc_mask_scratch;
    const bool cfg_one = (config.cfg_scale == 1.0f);

    std::vector<float> batch_t;
    std::vector<float> cross_uncond;
    if (!cfg_one)
        cross_uncond.assign(static_cast<size_t>(seq_len * cond_dim), 0.0f);

    std::vector<float> v(static_cast<size_t>(latent_size));

    for (int i = 0; i < config.steps; ++i) {
        float t_curr = t_schedule[i];
        float t_prev = t_schedule[i + 1];
        float dt = t_prev - t_curr;

        if (debug_whale_env_enabled() && i == 0) {
            float x0 = noise.empty() ? 0.0f : noise[0];
            std::cerr << "[sample_euler_cfg_inpaint] WHALE_DEBUG euler_step=0/" << config.steps << " T=" << T
                      << " C=" << C << " seq_len=" << seq_len << " cfg_scale=" << config.cfg_scale
                      << " noise[0]=" << x0 << " t_curr=" << t_curr << " t_prev=" << t_prev << " dt=" << dt
                      << std::endl;
        }

        const std::vector<float>* enc_ptr =
            enc_mask_ptr_for_batch(conditioning, 1, T, enc_mask_scratch);

        if (cfg_one) {
            batch_t.resize(1);
            batch_t[0] = t_curr;
            v = dit.forward(
                x,
                batch_t,
                conditioning.cross_attn_cond,
                conditioning.global_embed,
                conditioning.input_add,
                1,
                seq_len,
                C,
                T,
                cond_dim,
                enc_ptr);
        } else {
            batch_t.resize(1);
            batch_t[0] = t_curr;

            std::vector<float> out_cond = dit.forward(
                x,
                batch_t,
                conditioning.cross_attn_cond,
                conditioning.global_embed,
                conditioning.input_add,
                1,
                seq_len,
                C,
                T,
                cond_dim,
                enc_ptr);

            std::vector<float> out_uncond = dit.forward(
                x,
                batch_t,
                cross_uncond,
                conditioning.global_embed,
                conditioning.input_add,
                1,
                seq_len,
                C,
                T,
                cond_dim,
                enc_ptr);

            for (int j = 0; j < latent_size; ++j) {
                float cond_out = out_cond[static_cast<size_t>(j)];
                float uncond_out = out_uncond[static_cast<size_t>(j)];
                v[static_cast<size_t>(j)] =
                    uncond_out + config.cfg_scale * (cond_out - uncond_out);
            }
        }

        for (int j = 0; j < latent_size; ++j) {
            x[j] += dt * v[static_cast<size_t>(j)];
        }

        if (callback) {
            callback(i, t_curr, x);
        }
    }

    return x;
}

std::vector<float> sample_euler_cfg_inpaint_whale(
    DiTInpaintModel& dit,
    const std::vector<float>& noise,
    const InpaintConditioning& conditioning,
    const SamplerConfig& config,
    const ZenonPipelineConfig& pipeline_config,
    const std::vector<float>& inpaint_mask_time,
    const std::vector<float>& inpaint_masked_input,
    StepCallback callback,
    std::mt19937& rng)
{
    int C = config.latent_channels;
    int T = config.latent_length;
    int latent_size = C * T;
    int cond_dim = pipeline_config.cond_token_dim;
    int seq_len = conditioning.cross_attn_seq_len;

    assert(static_cast<int>(noise.size()) == latent_size);
    assert(static_cast<int>(inpaint_mask_time.size()) == T);
    assert(static_cast<int>(inpaint_masked_input.size()) == latent_size);

    auto t_schedule = build_time_schedule(config.steps, config.sigma_max);

    if (pipeline_config.dist_shift.enabled) {
        apply_distribution_shift(t_schedule, pipeline_config.dist_shift, T);
    }

    std::vector<float> x = noise;

    std::vector<float> enc_mask_scratch;
    const bool cfg_one = (config.cfg_scale == 1.0f);

    std::vector<float> batch_t;
    std::vector<float> cross_uncond;
    if (!cfg_one)
        cross_uncond.assign(static_cast<size_t>(seq_len * cond_dim), 0.0f);

    std::vector<float> v(static_cast<size_t>(latent_size));
    std::normal_distribution<float> normal(0.0f, 1.0f);

    for (int i = 0; i < config.steps; ++i) {
        float t_curr = t_schedule[i];
        float t_prev = t_schedule[i + 1];
        float dt = t_prev - t_curr;

        for (int c = 0; c < C; ++c) {
            for (int t_idx = 0; t_idx < T; ++t_idx) {
                float m = inpaint_mask_time[static_cast<size_t>(t_idx)];
                size_t ix = static_cast<size_t>(c * T + t_idx);
                float n =
                    inpaint_masked_input[ix] * (1.0f - t_curr) + normal(rng) * t_curr;
                x[ix] = x[ix] * (1.0f - m) + n * m;
            }
        }

        const std::vector<float>* enc_ptr =
            enc_mask_ptr_for_batch(conditioning, 1, T, enc_mask_scratch);

        if (cfg_one) {
            batch_t.resize(1);
            batch_t[0] = t_curr;
            v = dit.forward(
                x,
                batch_t,
                conditioning.cross_attn_cond,
                conditioning.global_embed,
                conditioning.input_add,
                1,
                seq_len,
                C,
                T,
                cond_dim,
                enc_ptr);
        } else {
            batch_t.resize(1);
            batch_t[0] = t_curr;

            std::vector<float> out_cond = dit.forward(
                x,
                batch_t,
                conditioning.cross_attn_cond,
                conditioning.global_embed,
                conditioning.input_add,
                1,
                seq_len,
                C,
                T,
                cond_dim,
                enc_ptr);

            std::vector<float> out_uncond = dit.forward(
                x,
                batch_t,
                cross_uncond,
                conditioning.global_embed,
                conditioning.input_add,
                1,
                seq_len,
                C,
                T,
                cond_dim,
                enc_ptr);

            for (int j = 0; j < latent_size; ++j) {
                float cond_out = out_cond[static_cast<size_t>(j)];
                float uncond_out = out_uncond[static_cast<size_t>(j)];
                v[static_cast<size_t>(j)] =
                    uncond_out + config.cfg_scale * (cond_out - uncond_out);
            }
        }

        for (int j = 0; j < latent_size; ++j) {
            x[static_cast<size_t>(j)] += dt * v[static_cast<size_t>(j)];
        }

        if (callback) {
            callback(i, t_curr, x);
        }
    }

    for (int c = 0; c < C; ++c) {
        for (int t_idx = 0; t_idx < T; ++t_idx) {
            float m = inpaint_mask_time[static_cast<size_t>(t_idx)];
            size_t ix = static_cast<size_t>(c * T + t_idx);
            x[ix] = x[ix] * (1.0f - m) + inpaint_masked_input[ix] * m;
        }
    }

    return x;
}

} // namespace sao
