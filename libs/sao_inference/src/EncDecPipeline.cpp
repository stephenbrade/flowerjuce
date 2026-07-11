#include "sao_inference/EncDecPipeline.h"
#include "sao_inference/InpaintConditioningAssembler.h"
#include "sao_inference/InpaintSampler.h"
#include "sao_inference/OnnxVaeDecoder.h"
#include "sao_inference/OnnxVaeEncoder.h"
#include "sao_inference/WhaleLibrosaCqtNative.h"
#include "sao_inference/WhaleRmsCqt.h"

#include <cnpy.h>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>

namespace sao {

namespace {

using Clock = std::chrono::high_resolution_clock;

static double elapsed_ms(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static void slice_control_window(
    const float* full,
    int channels,
    int T_full,
    int W,
    int block_latent,
    int total_generated,
    float pad_value,
    float* out)
{
    int lat_start = total_generated - (W - block_latent);
    int lat_end = total_generated + block_latent;
    std::fill(
        out,
        out + static_cast<size_t>(channels * W),
        pad_value);
    int src_start = std::max(lat_start, 0);
    int src_end = std::min(lat_end, T_full);
    int dst_start = std::max(-lat_start, 0);
    if (src_end <= src_start)
        return;
    int span = src_end - src_start;
    for (int c = 0; c < channels; ++c) {
        const float* src_row = full + static_cast<size_t>(c * T_full + src_start);
        float* dst_row = out + static_cast<size_t>(c * W + dst_start);
        std::memcpy(dst_row, src_row, sizeof(float) * static_cast<size_t>(span));
    }
}

namespace fs = std::filesystem;

static std::string pick_onnx_path(bool fp16, const std::string& base, const std::string& fp16_alt)
{
    if (fp16 && !fp16_alt.empty())
        return fp16_alt;
    return base;
}

} // namespace

EncDecPipeline::EncDecPipeline(const ZenonPipelineConfig& config, bool use_fp16_models)
    : m_config(config)
    , m_context_latents(config.enc_dec_context_latents)
    , m_block_latents(config.latent_length - config.enc_dec_context_latents)
{
    auto t0 = Clock::now();
    const std::string t5p = pick_onnx_path(use_fp16_models, config.t5_onnx_path, config.t5_onnx_fp16_path);
    const std::string ditp = pick_onnx_path(use_fp16_models, config.dit_onnx_path, config.dit_onnx_fp16_path);
    const std::string vaee = pick_onnx_path(use_fp16_models, config.vae_encoder_onnx_path, config.vae_encoder_onnx_fp16_path);
    const std::string vaed = pick_onnx_path(use_fp16_models, config.vae_decoder_onnx_path, config.vae_decoder_onnx_fp16_path);

    m_t5 = std::make_unique<T5Encoder>(t5p, config.use_cuda, config.use_coreml);
    m_dit = std::make_unique<DiTInpaintModel>(ditp, config.use_cuda, config.use_coreml);
    m_vae_encoder = std::make_unique<OnnxVaeEncoder>(vaee, config.use_cuda, false);
    m_vae_decoder = std::make_unique<OnnxVaeDecoder>(vaed, config.vae_scale, config.use_cuda, false);
    m_number_embedder = std::make_unique<NumberEmbedder>(config.number_embedder_weights_dir, use_fp16_models);
    m_timing.model_load_ms = elapsed_ms(t0);

    {
        const char* e = std::getenv("SAO_ENC_DEC_FULL_VAE_DECODE");
        m_full_vae_decode = (e != nullptr && e[0] == '1' && e[1] == '\0');
        if (m_full_vae_decode)
            std::cerr << "[EncDecPipeline] SAO_ENC_DEC_FULL_VAE_DECODE=1: single_block will decode full window" << std::endl;
    }

    std::cerr << "[EncDecPipeline] Loaded: latent_length=" << config.latent_length
              << " context=" << m_context_latents
              << " block=" << m_block_latents << std::endl;
}

std::vector<float> EncDecPipeline::generate(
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
    StepCallback callback,
    const std::string& dump_controls_dir,
    bool dump_block_controls_only,
    const std::string& dump_full_rms_npy,
    const std::string& dump_full_cqt_npy,
    const std::string& whale_native_cqt_bases,
    const std::string& librosa_cqt_script,
    const std::string& python_for_librosa_cqt,
    const std::vector<float>* rms_controls_override,
    const std::vector<float>* cqt_controls_override,
    const std::vector<float>* inpaint_carry_in,
    std::vector<float>* inpaint_carry_out)
{
    constexpr int kT5SeqLen = 64;
    const int ds = m_config.downsampling_ratio;
    const int sample_size_audio = m_config.sample_size;
    const int C = m_config.latent_dim;
    const int W = m_config.latent_length;
    const int block_latent = m_block_latents;
    const int prefix_latent = m_context_latents;
    const int cond_dim = m_config.cond_token_dim;

    int n_samp = sample_size_audio;
    if (static_cast<int>(ref_audio_planar.size()) < 2 * n_samp) {
        std::cerr << "[EncDecPipeline] ref audio too short for sample_size" << std::endl;
        return {};
    }
    (void)init_audio_planar;

    auto t_all = Clock::now();
    m_timing = ZenonTimingReport{};
    m_timing.conditioning_number_embed_ms = 0.0;
    m_timing.conditioning_assemble_ms = 0.0;

    int latent_frames = std::min(n_samp / ds, latent_frames_cap);
    const int gen_latent_target = W;
    const int ar_pad = ((gen_latent_target + block_latent - 1) / block_latent) * block_latent;
    const int T_full = std::max(latent_frames, ar_pad);

    std::vector<float> rms_full(static_cast<size_t>(T_full), m_config.rms_pass_through_min);
    std::vector<float> cqt_full(static_cast<size_t>(128 * T_full), m_config.cqt_pass_through_min);

    const auto t_control_prep = Clock::now();
    auto t_rms_build = Clock::now();
    if (rms_controls_override != nullptr) {
        if (rms_controls_override->size() >= static_cast<size_t>(T_full))
            std::memcpy(rms_full.data(), rms_controls_override->data(), sizeof(float) * static_cast<size_t>(T_full));
    } else if (!rms_npy_path.empty()) {
        auto v = whale_load_rms_npy(rms_npy_path, T_full, m_config.rms_pass_through_min);
        if (v.size() >= static_cast<size_t>(T_full))
            std::memcpy(rms_full.data(), v.data(), sizeof(float) * static_cast<size_t>(T_full));
    } else {
        auto v = whale_extract_rms_controls(
            ref_audio_planar,
            m_config.sample_rate,
            n_samp,
            T_full,
            ds,
            m_config.rms_pass_through_min);
        if (v.size() >= static_cast<size_t>(T_full))
            std::memcpy(rms_full.data(), v.data(), sizeof(float) * static_cast<size_t>(T_full));
    }
    m_timing.pipeline_whale_rms_build_ms = elapsed_ms(t_rms_build);

    if (!dump_full_rms_npy.empty()) {
        try {
            fs::path out_path(dump_full_rms_npy);
            if (out_path.has_parent_path())
                fs::create_directories(out_path.parent_path());
            std::vector<size_t> sh = {static_cast<size_t>(T_full)};
            cnpy::npy_save(dump_full_rms_npy, rms_full.data(), sh, "w");
        } catch (const std::exception& e) {
            std::cerr << "[EncDecPipeline] Failed to save --dump-full-rms-npy: " << e.what() << std::endl;
        }
    }

    auto t_cqt_build = Clock::now();
    if (cqt_controls_override != nullptr) {
        if (cqt_controls_override->size() >= static_cast<size_t>(128 * T_full))
            std::memcpy(cqt_full.data(), cqt_controls_override->data(), sizeof(float) * static_cast<size_t>(128 * T_full));
    } else if (!cqt_npy_path.empty()) {
        auto v = whale_load_cqt_npy(cqt_npy_path, T_full);
        if (v.size() == static_cast<size_t>(128 * T_full))
            cqt_full = std::move(v);
        else
            std::cerr << "[EncDecPipeline] CQT npy missing or wrong shape; using zeros" << std::endl;
    } else if (!whale_native_cqt_bases.empty() && fs::exists(whale_native_cqt_bases)) {
        std::vector<float> mono(static_cast<size_t>(n_samp));
        for (int i = 0; i < n_samp; ++i) {
            float L = ref_audio_planar[static_cast<size_t>(i)];
            float R = ref_audio_planar[static_cast<size_t>(n_samp + i)];
            mono[static_cast<size_t>(i)] = 0.5f * (L + R);
        }
        auto v = whale_compute_cqt_native(
            mono,
            m_config.sample_rate,
            ds,
            T_full,
            whale_native_cqt_bases,
            m_config.cqt_top_k);
        if (v.size() == static_cast<size_t>(128 * T_full))
            cqt_full = std::move(v);
        else
            std::cerr << "[EncDecPipeline] native CQT failed; using flat pass-through min\n";
    } else if (!librosa_cqt_script.empty()) {
        std::vector<float> mono(static_cast<size_t>(n_samp));
        for (int i = 0; i < n_samp; ++i) {
            float L = ref_audio_planar[static_cast<size_t>(i)];
            float R = ref_audio_planar[static_cast<size_t>(n_samp + i)];
            mono[static_cast<size_t>(i)] = 0.5f * (L + R);
        }
        auto v = whale_compute_cqt_via_librosa_script(
            mono,
            m_config.sample_rate,
            ds,
            T_full,
            python_for_librosa_cqt.empty() ? std::string("python3") : python_for_librosa_cqt,
            librosa_cqt_script);
        if (v.size() == static_cast<size_t>(128 * T_full))
            cqt_full = std::move(v);
        else
            std::cerr << "[EncDecPipeline] librosa CQT subprocess failed; using flat pass-through min\n";
    }
    m_timing.pipeline_whale_cqt_build_ms = elapsed_ms(t_cqt_build);

    if (!dump_full_cqt_npy.empty()) {
        try {
            fs::path out_path(dump_full_cqt_npy);
            if (out_path.has_parent_path())
                fs::create_directories(out_path.parent_path());
            std::vector<size_t> sh = {128, static_cast<size_t>(T_full)};
            cnpy::npy_save(dump_full_cqt_npy, cqt_full.data(), sh, "w");
        } catch (const std::exception& e) {
            std::cerr << "[EncDecPipeline] Failed to save --dump-full-cqt-npy: " << e.what() << std::endl;
        }
    }

    m_timing.pipeline_control_prep_ms = elapsed_ms(t_control_prep);

    auto t0 = Clock::now();
    std::vector<float> masked_t5 = m_t5->encode(input_ids, attention_mask);
    for (int i = 0; i < kT5SeqLen; ++i) {
        float mv = static_cast<float>(attention_mask[static_cast<size_t>(i)]);
        for (int j = 0; j < cond_dim; ++j)
            masked_t5[static_cast<size_t>(i * cond_dim + j)] *= mv;
    }
    m_timing.t5_encode_ms = elapsed_ms(t0);

    const auto t_inpaint_bootstrap = Clock::now();
    float seconds_total =
        static_cast<float>(latent_frames) * static_cast<float>(ds) / static_cast<float>(m_config.sample_rate);
    t0 = Clock::now();
    auto seconds_embed = m_number_embedder->embed(seconds_total);
    m_timing.conditioning_number_embed_ms = elapsed_ms(t0);

    std::vector<float> inpaint_mask_w(static_cast<size_t>(W), 0.0f);
    for (int i = 0; i < prefix_latent; ++i)
        inpaint_mask_w[static_cast<size_t>(i)] = 1.0f;

    std::vector<float> inpaint_input(static_cast<size_t>(C * W), 0.0f);

    std::mt19937 rng(static_cast<uint32_t>(seed));

    const size_t carry_elems = static_cast<size_t>(C * W);
    const bool have_carry_in = inpaint_carry_in != nullptr && inpaint_carry_in->size() == carry_elems;
    if (have_carry_in) {
        std::memcpy(inpaint_input.data(), inpaint_carry_in->data(), carry_elems * sizeof(float));
    }

    m_timing.pipeline_inpaint_bootstrap_ms = elapsed_ms(t_inpaint_bootstrap);

    std::vector<float> rms_win(static_cast<size_t>(W));
    std::vector<float> cqt_win(static_cast<size_t>(128 * W));
    std::vector<std::vector<float>> blocks_out;

    int total_generated = 0;
    m_timing.sampling_step_ms.clear();

    int block_idx = 0;
    while (total_generated < gen_latent_target) {
        auto t_block_misc = Clock::now();
        slice_control_window(
            rms_full.data(), 1, T_full, W, block_latent,
            total_generated, m_config.rms_pass_through_min, rms_win.data());
        slice_control_window(
            cqt_full.data(), 128, T_full, W, block_latent,
            total_generated, m_config.cqt_pass_through_min, cqt_win.data());
        m_timing.pipeline_block_bookkeep_ms += elapsed_ms(t_block_misc);

        t0 = Clock::now();
        auto conditioning = assemble_inpaint_conditioning_whale(
            masked_t5, kT5SeqLen, seconds_embed, cond_dim,
            inpaint_mask_w, inpaint_input, rms_win, cqt_win,
            m_config.input_add_keys, C, W);
        m_timing.conditioning_assemble_ms += elapsed_ms(t0);

        ++block_idx;

        if (dump_block_controls_only) {
            total_generated += block_latent;
            continue;
        }

        t_block_misc = Clock::now();
        std::vector<float> noise(static_cast<size_t>(C * W));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& x : noise)
            x = nd(rng);
        m_timing.pipeline_block_bookkeep_ms += elapsed_ms(t_block_misc);

        SamplerConfig sc;
        sc.steps = steps;
        sc.cfg_scale = cfg_scale;
        sc.sigma_max = 1.0f;
        sc.latent_channels = C;
        sc.latent_length = W;

        ZenonPipelineConfig sampler_cfg = m_config;
        sampler_cfg.dist_shift.enabled = false;

        auto step_t0 = Clock::now();
        auto sampled = sample_euler_cfg_inpaint_whale(
            *m_dit, noise, conditioning, sc, sampler_cfg,
            inpaint_mask_w, inpaint_input,
            [&](int step, float tcur, const std::vector<float>& xlat) {
                if (callback)
                    callback(step, tcur, xlat);
            },
            rng);
        m_timing.sampling_step_ms.push_back(elapsed_ms(step_t0));

        t_block_misc = Clock::now();
        std::vector<float> tail(static_cast<size_t>(C * block_latent));
        for (int c = 0; c < C; ++c) {
            int src_t0 = W - block_latent;
            for (int t = 0; t < block_latent; ++t)
                tail[static_cast<size_t>(c * block_latent + t)] =
                    sampled[static_cast<size_t>(c * W + src_t0 + t)];
        }
        blocks_out.push_back(std::move(tail));

        total_generated += block_latent;

        for (int c = 0; c < C; ++c) {
            for (int t = 0; t < block_latent; ++t) {
                int tw = W - block_latent + t;
                inpaint_input[static_cast<size_t>(c * W + tw)] =
                    blocks_out.back()[static_cast<size_t>(c * block_latent + t)];
            }
        }
        std::vector<float> slide(static_cast<size_t>(C * W), 0.0f);
        for (int c = 0; c < C; ++c) {
            for (int t = 0; t < W - block_latent; ++t)
                slide[static_cast<size_t>(c * W + t)] =
                    inpaint_input[static_cast<size_t>(c * W + t + block_latent)];
        }
        inpaint_input = std::move(slide);
        m_timing.pipeline_block_bookkeep_ms += elapsed_ms(t_block_misc);
    }

    m_timing.conditioning_ms = m_timing.conditioning_number_embed_ms + m_timing.conditioning_assemble_ms;

    if (dump_block_controls_only) {
        m_timing.sampling_total_ms = 0.0;
        m_timing.total_ms = elapsed_ms(t_all);
        return {};
    }

    m_timing.sampling_total_ms = 0.0;
    for (double ms : m_timing.sampling_step_ms)
        m_timing.sampling_total_ms += ms;

    int T_cat = static_cast<int>(blocks_out.size()) * block_latent;
    const auto t_lat_pack = Clock::now();
    std::vector<float> lat_wide(static_cast<size_t>(C * T_cat));
    int off = 0;
    for (const auto& b : blocks_out) {
        for (int c = 0; c < C; ++c) {
            std::memcpy(
                lat_wide.data() + static_cast<size_t>(c * T_cat + off),
                b.data() + static_cast<size_t>(c * block_latent),
                sizeof(float) * static_cast<size_t>(block_latent));
        }
        off += block_latent;
    }
    std::vector<float> lat_trim(static_cast<size_t>(C * gen_latent_target));
    for (int c = 0; c < C; ++c) {
        for (int t = 0; t < gen_latent_target; ++t) {
            lat_trim[static_cast<size_t>(c * gen_latent_target + t)] =
                lat_wide[static_cast<size_t>(c * T_cat + t)];
        }
    }
    m_timing.pipeline_latent_pack_ms = elapsed_ms(t_lat_pack);

    t0 = Clock::now();
    auto audio = m_vae_decoder->decode(lat_trim, gen_latent_target);
    m_timing.vae_decode_ms = elapsed_ms(t0);

    int max_samples = std::min(gen_latent_target, latent_frames) * ds;
    if (static_cast<int>(audio.size()) > 2 * max_samples)
        audio.resize(static_cast<size_t>(2 * max_samples));

    if (inpaint_carry_out != nullptr)
        inpaint_carry_out->assign(inpaint_input.begin(), inpaint_input.end());

    m_timing.total_ms = elapsed_ms(t_all);
    return audio;
}

std::vector<float> EncDecPipeline::generate_single_block(
    const std::vector<int64_t>& input_ids,
    const std::vector<int64_t>& attention_mask,
    const std::vector<float>& rms_block,
    const std::vector<float>& cqt_block,
    uint32_t seed,
    int steps,
    float cfg_scale,
    const std::vector<float>* inpaint_carry_in,
    std::vector<float>* inpaint_carry_out,
    const std::string& dump_tensor_dir,
    int dump_job_id)
{
    constexpr int kT5SeqLen = 64;
    const int ds = m_config.downsampling_ratio;
    const int C = m_config.latent_dim;
    const int W = m_config.latent_length;
    const int block_latent = m_block_latents;
    const int prefix_latent = m_context_latents;
    const int cond_dim = m_config.cond_token_dim;

    if (static_cast<int>(rms_block.size()) != W) {
        std::cerr << "[EncDecPipeline] single_block: rms_block size " << rms_block.size()
                  << " != W=" << W << std::endl;
        return {};
    }
    if (static_cast<int>(cqt_block.size()) != 128 * W) {
        std::cerr << "[EncDecPipeline] single_block: cqt_block size " << cqt_block.size()
                  << " != 128*W=" << (128 * W) << std::endl;
        return {};
    }

    auto t_all = Clock::now();
    m_timing = ZenonTimingReport{};

    auto t0 = Clock::now();
    std::vector<float> masked_t5 = m_t5->encode(input_ids, attention_mask);
    for (int i = 0; i < kT5SeqLen; ++i) {
        float mv = static_cast<float>(attention_mask[static_cast<size_t>(i)]);
        for (int j = 0; j < cond_dim; ++j)
            masked_t5[static_cast<size_t>(i * cond_dim + j)] *= mv;
    }
    m_timing.t5_encode_ms = elapsed_ms(t0);

    float seconds_total =
        static_cast<float>(W) * static_cast<float>(ds) / static_cast<float>(m_config.sample_rate);
    t0 = Clock::now();
    auto seconds_embed = m_number_embedder->embed(seconds_total);
    m_timing.conditioning_number_embed_ms = elapsed_ms(t0);

    std::vector<float> inpaint_mask_w(static_cast<size_t>(W), 0.0f);
    for (int i = 0; i < prefix_latent; ++i)
        inpaint_mask_w[static_cast<size_t>(i)] = 1.0f;

    std::vector<float> inpaint_input(static_cast<size_t>(C * W), 0.0f);
    std::mt19937 rng(seed);

    const size_t carry_elems = static_cast<size_t>(C * W);
    const bool have_carry_in = inpaint_carry_in != nullptr && inpaint_carry_in->size() == carry_elems;

    if (have_carry_in) {
        std::memcpy(inpaint_input.data(), inpaint_carry_in->data(), carry_elems * sizeof(float));
    }
    // No silence stats — zero init by default for enc-dec models.

    m_timing.pipeline_inpaint_bootstrap_ms = elapsed_ms(t_all) - m_timing.t5_encode_ms - m_timing.conditioning_number_embed_ms;

    // Cold carry: zero prefix controls to match slice_control_window block-0 behavior
    std::vector<float> rms_conditioned;
    std::vector<float> cqt_conditioned;
    if (!have_carry_in) {
        rms_conditioned = rms_block;
        cqt_conditioned = cqt_block;
        std::fill(rms_conditioned.begin(),
                  rms_conditioned.begin() + prefix_latent,
                  m_config.rms_pass_through_min);
        for (int c = 0; c < 128; ++c)
            std::fill(cqt_conditioned.begin() + c * W,
                      cqt_conditioned.begin() + c * W + prefix_latent,
                      m_config.cqt_pass_through_min);
    }
    const std::vector<float>& rms_for_cond = have_carry_in ? rms_block : rms_conditioned;
    const std::vector<float>& cqt_for_cond = have_carry_in ? cqt_block : cqt_conditioned;

    t0 = Clock::now();
    auto conditioning = assemble_inpaint_conditioning_whale(
        masked_t5, kT5SeqLen, seconds_embed, cond_dim,
        inpaint_mask_w, inpaint_input, rms_for_cond, cqt_for_cond,
        m_config.input_add_keys, C, W);
    m_timing.conditioning_assemble_ms = elapsed_ms(t0);
    m_timing.conditioning_ms = m_timing.conditioning_number_embed_ms + m_timing.conditioning_assemble_ms;

    auto t_noise = Clock::now();
    std::vector<float> noise(static_cast<size_t>(C * W));
    {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& x : noise)
            x = nd(rng);
    }
    m_timing.pipeline_zenon_noise_ms = elapsed_ms(t_noise);

    SamplerConfig sc;
    sc.steps = steps;
    sc.cfg_scale = cfg_scale;
    sc.sigma_max = 1.0f;
    sc.latent_channels = C;
    sc.latent_length = W;

    ZenonPipelineConfig sampler_cfg = m_config;
    sampler_cfg.dist_shift.enabled = false;

    auto t_dit = Clock::now();
    auto sampled = sample_euler_cfg_inpaint_whale(
        *m_dit, noise, conditioning, sc, sampler_cfg,
        inpaint_mask_w, inpaint_input,
        nullptr, rng);
    m_timing.sampling_total_ms = elapsed_ms(t_dit);
    m_timing.sampling_step_ms.clear();
    m_timing.sampling_step_ms.push_back(m_timing.sampling_total_ms);

    auto t_bookkeep = Clock::now();
    std::vector<float> novel_latents(static_cast<size_t>(C * block_latent));
    for (int c = 0; c < C; ++c) {
        int src_t0 = W - block_latent;
        for (int t = 0; t < block_latent; ++t)
            novel_latents[static_cast<size_t>(c * block_latent + t)] =
                sampled[static_cast<size_t>(c * W + src_t0 + t)];
    }

    std::vector<float> inpaint_input_snapshot;
    if (!dump_tensor_dir.empty())
        inpaint_input_snapshot = inpaint_input;

    for (int c = 0; c < C; ++c) {
        for (int t = 0; t < block_latent; ++t) {
            int tw = W - block_latent + t;
            inpaint_input[static_cast<size_t>(c * W + tw)] =
                novel_latents[static_cast<size_t>(c * block_latent + t)];
        }
    }
    std::vector<float> slide(static_cast<size_t>(C * W), 0.0f);
    for (int c = 0; c < C; ++c) {
        for (int t = 0; t < W - block_latent; ++t)
            slide[static_cast<size_t>(c * W + t)] =
                inpaint_input[static_cast<size_t>(c * W + t + block_latent)];
    }
    inpaint_input = std::move(slide);

    if (inpaint_carry_out != nullptr)
        inpaint_carry_out->assign(inpaint_input.begin(), inpaint_input.end());
    m_timing.pipeline_block_bookkeep_ms = elapsed_ms(t_bookkeep);

    t0 = Clock::now();
    std::vector<float> audio;
    if (m_full_vae_decode) {
        auto full_audio = m_vae_decoder->decode(sampled, W);
        const int novel_audio_start = prefix_latent * ds;
        const int novel_audio_len   = block_latent  * ds;
        const int full_per_ch       = W * ds;
        audio.resize(static_cast<size_t>(2 * novel_audio_len));
        for (int ch = 0; ch < 2; ++ch) {
            for (int i = 0; i < novel_audio_len; ++i)
                audio[static_cast<size_t>(ch * novel_audio_len + i)] =
                    full_audio[static_cast<size_t>(ch * full_per_ch + novel_audio_start + i)];
        }
    } else {
        audio = m_vae_decoder->decode(novel_latents, block_latent);
    }
    m_timing.vae_decode_ms = elapsed_ms(t0);

    {
        const char* carry_label = have_carry_in ? "warm" : "cold";
        m_timing.total_ms = elapsed_ms(t_all);
        std::cerr << "[EncDecPipeline] single_block: carry=" << carry_label
                  << " ctx=" << prefix_latent << " blk=" << block_latent
                  << " t5=" << std::fixed << std::setprecision(1) << m_timing.t5_encode_ms << "ms"
                  << " dit=" << m_timing.sampling_total_ms << "ms"
                  << " vae=" << m_timing.vae_decode_ms << "ms"
                  << " total=" << m_timing.total_ms << "ms"
                  << std::endl;
    }

    if (!dump_tensor_dir.empty()) {
        try {
            fs::create_directories(dump_tensor_dir);
            std::ostringstream pfx;
            pfx << dump_tensor_dir << "/job_" << std::setw(5) << std::setfill('0') << dump_job_id;
            const std::string base = pfx.str();

            cnpy::npy_save(base + "_novel_latents.npy", novel_latents.data(),
                {static_cast<size_t>(C), static_cast<size_t>(block_latent)}, "w");
            cnpy::npy_save(base + "_sampled_full.npy", sampled.data(),
                {static_cast<size_t>(C), static_cast<size_t>(W)}, "w");
            cnpy::npy_save(base + "_rms_block.npy", rms_for_cond.data(),
                {static_cast<size_t>(W)}, "w");
            cnpy::npy_save(base + "_cqt_block.npy", cqt_for_cond.data(),
                {128, static_cast<size_t>(W)}, "w");
            if (!inpaint_input_snapshot.empty())
                cnpy::npy_save(base + "_inpaint_input.npy", inpaint_input_snapshot.data(),
                    {static_cast<size_t>(C), static_cast<size_t>(W)}, "w");

            const size_t half = audio.size() / 2;
            cnpy::npy_save(base + "_audio_output.npy", audio.data(),
                {2, half}, "w");
        } catch (const std::exception& e) {
            std::cerr << "[EncDecPipeline] tensor dump failed: " << e.what() << std::endl;
        }
    }

    return audio;
}

} // namespace sao
