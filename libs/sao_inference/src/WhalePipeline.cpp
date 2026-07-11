#include "sao_inference/WhalePipeline.h"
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

/// `generate_diffusion_cond_blockar_test` defaults (whale_inference.py).
constexpr int kBlockSizeAudio = 96256;
constexpr int kArGenerationLatent = 255;
/// Live `generate_single_block`: VAE decodes this many trailing latent frames from the
/// DiT output (not only the 47 novel frames), then we slice audio for the novel block.
/// Gives more temporal context than 47-only decode without full-window cost.
constexpr int kWhaleSingleBlockVaeDecodeTailLatents = 100;

static void slice_control_window(
    const float* full,
    int channels,
    int T_full,
    int W,
    int block_latent,
    int total_generated,
    float pad_value,
    float* out /* (channels * W) row-major c*T */)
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

static void save_whale_block_controls_np(const std::string& dir, int block_idx, const InpaintConditioning& cond, int w)
{
    if (dir.empty())
        return;
    fs::create_directories(dir);
    std::ostringstream stem;
    stem << dir << "/block_" << std::setw(4) << std::setfill('0') << block_idx;
    const std::string base = stem.str();
    for (const auto& add : cond.input_add) {
        if (add.name == "rms") {
            std::vector<size_t> sh = {1, static_cast<size_t>(w)};
            cnpy::npy_save(base + "_rms.npy", add.data.data(), sh, "w");
        } else if (add.name == "cqt") {
            std::vector<size_t> sh = {128, static_cast<size_t>(w)};
            cnpy::npy_save(base + "_cqt.npy", add.data.data(), sh, "w");
        }
    }
}

static std::string pick_onnx_path(bool fp16, const std::string& base, const std::string& fp16_alt)
{
    if (fp16 && !fp16_alt.empty())
        return fp16_alt;
    return base;
}

} // namespace

WhalePipeline::WhalePipeline(const ZenonPipelineConfig& config, bool use_fp16_models)
    : m_config(config)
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
        const char* e = std::getenv("SAO_WHALE_FULL_VAE_DECODE");
        m_full_vae_decode = (e != nullptr && e[0] == '1' && e[1] == '\0');
        if (m_full_vae_decode)
            std::cerr << "[WhalePipeline] SAO_WHALE_FULL_VAE_DECODE=1: single_block will decode full window" << std::endl;
    }
}

std::vector<float> WhalePipeline::generate(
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
    const int block_latent = kBlockSizeAudio / ds;
    const int prefix_latent = W - block_latent;
    const int cond_dim = m_config.cond_token_dim;

    if (W != prefix_latent + block_latent) {
        std::cerr << "[WhalePipeline] manifest latent_length must equal prefix+block (e.g. 208+47=255)"
                  << std::endl;
        return {};
    }

    int n_samp = sample_size_audio;
    if (static_cast<int>(ref_audio_planar.size()) < 2 * n_samp) {
        std::cerr << "[WhalePipeline] ref audio too short for sample_size" << std::endl;
        return {};
    }
    (void)init_audio_planar;

    auto t_all = Clock::now();
    m_timing = ZenonTimingReport{};
    m_timing.conditioning_number_embed_ms = 0.0;
    m_timing.conditioning_assemble_ms = 0.0;

    int latent_frames = std::min(n_samp / ds, latent_frames_cap);
    if (latent_frames < kArGenerationLatent) {
        latent_frames = kArGenerationLatent;
        n_samp = latent_frames * ds;
    }

    const int gen_latent_target = kArGenerationLatent;
    const int ar_pad = ((gen_latent_target + block_latent - 1) / block_latent) * block_latent;
    const int T_full = std::max(latent_frames, ar_pad);

    std::vector<float> rms_full(static_cast<size_t>(T_full), m_config.rms_pass_through_min);
    std::vector<float> cqt_full(static_cast<size_t>(128 * T_full), m_config.cqt_pass_through_min);

    const auto t_control_prep = Clock::now();
    auto t_rms_build = Clock::now();
    if (rms_controls_override != nullptr) {
        if (rms_controls_override->size() >= static_cast<size_t>(T_full))
            std::memcpy(rms_full.data(), rms_controls_override->data(), sizeof(float) * static_cast<size_t>(T_full));
        else if (m_verbose)
            std::cerr << "[WhalePipeline] live RMS controls too short; padding with pass-through minimum\n";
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
            std::cerr << "[WhalePipeline] Wrote full-length RMS (" << T_full
                      << " latent frames, dBFS pass-through domain) to " << dump_full_rms_npy << std::endl;
        } catch (const std::exception& e) {
            std::cerr << "[WhalePipeline] Failed to save --dump-full-rms-npy: " << e.what() << std::endl;
        }
    }

    auto t_cqt_build = Clock::now();
    if (cqt_controls_override != nullptr) {
        if (cqt_controls_override->size() >= static_cast<size_t>(128 * T_full))
            std::memcpy(cqt_full.data(), cqt_controls_override->data(), sizeof(float) * static_cast<size_t>(128 * T_full));
        else if (m_verbose)
            std::cerr << "[WhalePipeline] live CQT controls too short; padding with pass-through minimum\n";
    } else if (!cqt_npy_path.empty()) {
        auto v = whale_load_cqt_npy(cqt_npy_path, T_full);
        if (v.size() == static_cast<size_t>(128 * T_full))
            cqt_full = std::move(v);
        else
            std::cerr << "[WhalePipeline] CQT npy missing or wrong shape; using zeros" << std::endl;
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
            std::cerr << "[WhalePipeline] native librosa CQT failed; using flat pass-through min\n";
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
            std::cerr << "[WhalePipeline] librosa CQT subprocess failed; using flat pass-through min\n";
    } else {
        std::cerr << "[WhalePipeline] No --cqt-npy; CQT controls are flat (cqt_pass_through_min). "
                     "Use --cqt-npy, place whale_librosa_cqt_bases.npz next to the manifest and --compute-cqt, "
                     "or pass --librosa-cqt-script.\n";
    }
    m_timing.pipeline_whale_cqt_build_ms = elapsed_ms(t_cqt_build);

    if (!dump_full_cqt_npy.empty()) {
        try {
            fs::path out_path(dump_full_cqt_npy);
            if (out_path.has_parent_path())
                fs::create_directories(out_path.parent_path());
            std::vector<size_t> sh = {128, static_cast<size_t>(T_full)};
            cnpy::npy_save(dump_full_cqt_npy, cqt_full.data(), sh, "w");
            std::cerr << "[WhalePipeline] Wrote full CQT (" << T_full
                      << " latent frames × 128 bins, pass-through domain) to " << dump_full_cqt_npy
                      << std::endl;
        } catch (const std::exception& e) {
            std::cerr << "[WhalePipeline] Failed to save --dump-full-cqt-npy: " << e.what() << std::endl;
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
        if (m_verbose)
            std::cerr << "[WhalePipeline] Initialized inpaint_input from carry buffer (" << C << "×" << W << ")"
                      << std::endl;
    } else if (inpaint_carry_in != nullptr && !inpaint_carry_in->empty()) {
        std::cerr << "[WhalePipeline] inpaint_carry_in size " << inpaint_carry_in->size() << " != C*W=" << carry_elems
                  << "; ignoring carry" << std::endl;
    }

    if (!have_carry_in) {
        if (!m_config.silence_mean_bin_path.empty() && !m_config.silence_scale_bin_path.empty()
            && fs::exists(m_config.silence_mean_bin_path) && fs::exists(m_config.silence_scale_bin_path)) {
            try {
                auto mean_arr = cnpy::npy_load(m_config.silence_mean_bin_path);
                auto scale_arr = cnpy::npy_load(m_config.silence_scale_bin_path);
                if (mean_arr.word_size == 4 && scale_arr.word_size == 4) {
                    const float* mean_d = mean_arr.data<float>();
                    const float* scale_d = scale_arr.data<float>();
                    size_t mean_total = 1;
                    for (auto d : mean_arr.shape) mean_total *= d;
                    size_t scale_total = 1;
                    for (auto d : scale_arr.shape) scale_total *= d;
                    int T_silence = static_cast<int>(mean_total) / C;
                    if (static_cast<int>(mean_total) == C * T_silence
                        && static_cast<int>(scale_total) == C * T_silence
                        && T_silence > 0) {
                        std::normal_distribution<float> nd(0.0f, 1.0f);
                        for (int c = 0; c < C; ++c) {
                            for (int t = 0; t < W; ++t) {
                                int src_t = t % T_silence;
                                size_t si = static_cast<size_t>(c * T_silence + src_t);
                                float m = mean_d[si];
                                float s = scale_d[si];
                                inpaint_input[static_cast<size_t>(c * W + t)] = m + nd(rng) * s;
                            }
                        }
                        std::cerr << "[WhalePipeline] Initialized inpaint_input from silence stats ("
                                  << C << "×" << T_silence << ", trimmed/tiled to W=" << W << ")"
                                  << std::endl;
                    } else {
                        std::cerr << "[WhalePipeline] Silence npy shape mismatch (mean_total="
                                  << mean_total << " scale_total=" << scale_total
                                  << " C=" << C << "); falling back to zeros" << std::endl;
                    }
                } else {
                    std::cerr << "[WhalePipeline] Silence npy not float32; falling back to zeros"
                              << std::endl;
                }
            } catch (const std::exception& e) {
                std::cerr << "[WhalePipeline] Failed to load silence stats: " << e.what()
                          << "; falling back to zeros" << std::endl;
            }
        } else {
            std::cerr << "[WhalePipeline] No silence_mean/silence_scale in manifest; "
                         "inpaint_input starts as zeros (may degrade first-block quality)"
                      << std::endl;
        }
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
            rms_full.data(),
            1,
            T_full,
            W,
            block_latent,
            total_generated,
            m_config.rms_pass_through_min,
            rms_win.data());
        slice_control_window(
            cqt_full.data(),
            128,
            T_full,
            W,
            block_latent,
            total_generated,
            m_config.cqt_pass_through_min,
            cqt_win.data());
        m_timing.pipeline_block_bookkeep_ms += elapsed_ms(t_block_misc);

        t0 = Clock::now();
        auto conditioning = assemble_inpaint_conditioning_whale(
            masked_t5,
            kT5SeqLen,
            seconds_embed,
            cond_dim,
            inpaint_mask_w,
            inpaint_input,
            rms_win,
            cqt_win,
            m_config.input_add_keys,
            C,
            W);
        m_timing.conditioning_assemble_ms += elapsed_ms(t0);

        if (!dump_controls_dir.empty())
            save_whale_block_controls_np(dump_controls_dir, block_idx, conditioning, W);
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
            *m_dit,
            noise,
            conditioning,
            sc,
            sampler_cfg,
            inpaint_mask_w,
            inpaint_input,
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

    int T_cat = 0;
    for (const auto& b : blocks_out)
        T_cat += block_latent;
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

std::vector<float> WhalePipeline::generate_single_block(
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
    const int block_latent = kBlockSizeAudio / ds;
    const int prefix_latent = W - block_latent;
    const int cond_dim = m_config.cond_token_dim;

    if (W != prefix_latent + block_latent) {
        std::cerr << "[WhalePipeline] single_block: latent_length must equal prefix+block" << std::endl;
        return {};
    }
    if (static_cast<int>(rms_block.size()) != W) {
        std::cerr << "[WhalePipeline] single_block: rms_block size " << rms_block.size()
                  << " != W=" << W << std::endl;
        return {};
    }
    if (static_cast<int>(cqt_block.size()) != 128 * W) {
        std::cerr << "[WhalePipeline] single_block: cqt_block size " << cqt_block.size()
                  << " != 128*W=" << (128 * W) << std::endl;
        return {};
    }

    auto t_all = Clock::now();
    m_timing = ZenonTimingReport{};

    // --- T5 encode ---
    auto t0 = Clock::now();
    std::vector<float> masked_t5 = m_t5->encode(input_ids, attention_mask);
    for (int i = 0; i < kT5SeqLen; ++i) {
        float mv = static_cast<float>(attention_mask[static_cast<size_t>(i)]);
        for (int j = 0; j < cond_dim; ++j)
            masked_t5[static_cast<size_t>(i * cond_dim + j)] *= mv;
    }
    m_timing.t5_encode_ms = elapsed_ms(t0);

    // --- seconds_total embedding (use full window duration to match training) ---
    float seconds_total =
        static_cast<float>(W) * static_cast<float>(ds) / static_cast<float>(m_config.sample_rate);
    t0 = Clock::now();
    auto seconds_embed = m_number_embedder->embed(seconds_total);
    m_timing.conditioning_number_embed_ms = elapsed_ms(t0);

    // --- inpaint mask: 208 ones (prefix=known), 47 zeros (novel=generate) ---
    std::vector<float> inpaint_mask_w(static_cast<size_t>(W), 0.0f);
    for (int i = 0; i < prefix_latent; ++i)
        inpaint_mask_w[static_cast<size_t>(i)] = 1.0f;

    // --- inpaint_input: carry or silence cold-start ---
    std::vector<float> inpaint_input(static_cast<size_t>(C * W), 0.0f);
    std::mt19937 rng(seed);

    const size_t carry_elems = static_cast<size_t>(C * W);
    const bool have_carry_in = inpaint_carry_in != nullptr && inpaint_carry_in->size() == carry_elems;

    if (have_carry_in) {
        std::memcpy(inpaint_input.data(), inpaint_carry_in->data(), carry_elems * sizeof(float));
    } else {
        if (!m_config.silence_mean_bin_path.empty() && !m_config.silence_scale_bin_path.empty()
            && fs::exists(m_config.silence_mean_bin_path) && fs::exists(m_config.silence_scale_bin_path)) {
            try {
                auto mean_arr = cnpy::npy_load(m_config.silence_mean_bin_path);
                auto scale_arr = cnpy::npy_load(m_config.silence_scale_bin_path);
                if (mean_arr.word_size == 4 && scale_arr.word_size == 4) {
                    const float* mean_d = mean_arr.data<float>();
                    const float* scale_d = scale_arr.data<float>();
                    size_t mean_total = 1;
                    for (auto d : mean_arr.shape) mean_total *= d;
                    int T_silence = static_cast<int>(mean_total) / C;
                    size_t scale_total = 1;
                    for (auto d : scale_arr.shape) scale_total *= d;
                    if (static_cast<int>(mean_total) == C * T_silence
                        && static_cast<int>(scale_total) == C * T_silence
                        && T_silence > 0) {
                        std::normal_distribution<float> nd(0.0f, 1.0f);
                        for (int c = 0; c < C; ++c) {
                            for (int t = 0; t < W; ++t) {
                                int src_t = t % T_silence;
                                size_t si = static_cast<size_t>(c * T_silence + src_t);
                                inpaint_input[static_cast<size_t>(c * W + t)] = mean_d[si] + nd(rng) * scale_d[si];
                            }
                        }
                        if (m_verbose)
                            std::cerr << "[WhalePipeline] single_block cold start: silence stats ("
                                      << C << "x" << T_silence << " tiled to W=" << W << ")" << std::endl;
                    }
                }
            } catch (const std::exception& e) {
                std::cerr << "[WhalePipeline] single_block: silence stats load failed: " << e.what() << std::endl;
            }
        }
    }

    m_timing.pipeline_inpaint_bootstrap_ms = elapsed_ms(t_all) - m_timing.t5_encode_ms - m_timing.conditioning_number_embed_ms;

    // --- Cold carry: zero prefix controls to match slice_control_window block-0 behavior ---
    // When carry is cold the prefix inpaint_input latents encode silence, so the
    // RMS/CQT controls for those 208 frames must also be silence (pass-through min).
    // With warm carry the prefix latents already represent real audio so real controls
    // are appropriate.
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
        if (m_verbose)
            std::cerr << "[WhalePipeline] single_block: cold carry — padded prefix "
                      << prefix_latent << " control frames with pass-through min" << std::endl;
    }
    const std::vector<float>& rms_for_cond = have_carry_in ? rms_block : rms_conditioned;
    const std::vector<float>& cqt_for_cond = have_carry_in ? cqt_block : cqt_conditioned;

    // --- assemble conditioning ---
    t0 = Clock::now();
    auto conditioning = assemble_inpaint_conditioning_whale(
        masked_t5,
        kT5SeqLen,
        seconds_embed,
        cond_dim,
        inpaint_mask_w,
        inpaint_input,
        rms_for_cond,
        cqt_for_cond,
        m_config.input_add_keys,
        C,
        W);
    m_timing.conditioning_assemble_ms = elapsed_ms(t0);
    m_timing.conditioning_ms = m_timing.conditioning_number_embed_ms + m_timing.conditioning_assemble_ms;

    // --- noise ---
    auto t_noise = Clock::now();
    std::vector<float> noise(static_cast<size_t>(C * W));
    {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& x : noise)
            x = nd(rng);
    }
    m_timing.pipeline_zenon_noise_ms = elapsed_ms(t_noise);

    // --- single DiT sampling pass ---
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
        *m_dit,
        noise,
        conditioning,
        sc,
        sampler_cfg,
        inpaint_mask_w,
        inpaint_input,
        nullptr,
        rng);
    m_timing.sampling_total_ms = elapsed_ms(t_dit);
    m_timing.sampling_step_ms.clear();
    m_timing.sampling_step_ms.push_back(m_timing.sampling_total_ms);

    // --- extract novel tail latents (block_latent = 47) ---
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

    // --- slide inpaint_input left by block_latent, write generated tail, then carry out ---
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

    // --- VAE decode ---
    // SAO_WHALE_FULL_VAE_DECODE=1 : decode the entire W-frame sampled window, then slice
    // the novel-tail audio (~5x slower than tail decode; maximum context).
    // Default: decode the last kWhaleSingleBlockVaeDecodeTailLatents frames of `sampled`,
    // then slice the audio segment aligned to the novel block (same length as 47*ds).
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
        const int decode_span = std::min(std::max(kWhaleSingleBlockVaeDecodeTailLatents, block_latent), W);
        const int decode_start_t = W - decode_span;
        const int novel_start_in_chunk = prefix_latent - decode_start_t;
        if (novel_start_in_chunk < 0 || novel_start_in_chunk + block_latent > decode_span) {
            std::cerr << "[WhalePipeline] single_block: tail decode span " << decode_span
                      << " cannot cover novel block — falling back to " << block_latent
                      << "-latent decode" << std::endl;
            audio = m_vae_decoder->decode(novel_latents, block_latent);
        } else {
            std::vector<float> lat_tail(static_cast<size_t>(C * decode_span));
            for (int c = 0; c < C; ++c) {
                for (int t = 0; t < decode_span; ++t) {
                    lat_tail[static_cast<size_t>(c * decode_span + t)] =
                        sampled[static_cast<size_t>(c * W + decode_start_t + t)];
                }
            }
            auto tail_audio = m_vae_decoder->decode(lat_tail, decode_span);
            const int novel_audio_len = block_latent * ds;
            const int chunk_per_ch = decode_span * ds;
            audio.resize(static_cast<size_t>(2 * novel_audio_len));
            const int slice_start = novel_start_in_chunk * ds;
            for (int ch = 0; ch < 2; ++ch) {
                for (int i = 0; i < novel_audio_len; ++i) {
                    audio[static_cast<size_t>(ch * novel_audio_len + i)] =
                        tail_audio[static_cast<size_t>(ch * chunk_per_ch + slice_start + i)];
                }
            }
        }
    }
    m_timing.vae_decode_ms = elapsed_ms(t0);

    // --- diagnostic logging ---
    {
        const char* carry_label = have_carry_in ? "warm" : "cold";

        double carry_norm = 0.0;
        if (have_carry_in) {
            for (size_t i = 0; i < carry_elems; ++i) {
                float v = (*inpaint_carry_in)[i];
                carry_norm += static_cast<double>(v) * static_cast<double>(v);
            }
            carry_norm = std::sqrt(carry_norm);
        }

        auto minmax = [](const float* d, size_t n) -> std::pair<float, float> {
            float lo = d[0], hi = d[0];
            for (size_t i = 1; i < n; ++i) { lo = std::min(lo, d[i]); hi = std::max(hi, d[i]); }
            return {lo, hi};
        };

        auto [rms_lo, rms_hi] = minmax(rms_for_cond.data(), static_cast<size_t>(W));
        auto [cqt_lo, cqt_hi] = minmax(cqt_for_cond.data(), static_cast<size_t>(128 * W));
        auto [lat_lo, lat_hi] = minmax(novel_latents.data(), static_cast<size_t>(C * block_latent));

        float audio_lo = 0.0f, audio_hi = 0.0f;
        double audio_sq_sum = 0.0;
        const size_t audio_n = audio.size();
        if (audio_n > 0) {
            audio_lo = audio[0];
            audio_hi = audio[0];
            for (size_t i = 0; i < audio_n; ++i) {
                float v = audio[i];
                audio_lo = std::min(audio_lo, v);
                audio_hi = std::max(audio_hi, v);
                audio_sq_sum += static_cast<double>(v) * static_cast<double>(v);
            }
        }
        double audio_rms = audio_n > 0 ? std::sqrt(audio_sq_sum / static_cast<double>(audio_n)) : 0.0;
        double audio_rms_db = audio_rms > 1e-10 ? 20.0 * std::log10(audio_rms) : -100.0;

        m_timing.total_ms = elapsed_ms(t_all);

        std::cerr << "[WhalePipeline] single_block: carry=" << carry_label
                  << " carry_norm=" << std::fixed << std::setprecision(2) << carry_norm
                  << " rms_ctrl=[" << rms_lo << "," << rms_hi << "]"
                  << " cqt_ctrl=[" << std::setprecision(3) << cqt_lo << "," << cqt_hi << "]"
                  << " novel_lat=[" << std::setprecision(2) << lat_lo << "," << lat_hi << "]"
                  << " novel_audio=[" << audio_lo << "," << audio_hi
                  << " rms=" << std::setprecision(1) << audio_rms_db << "dB]"
                  << " t5=" << std::setprecision(1) << m_timing.t5_encode_ms << "ms"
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

            std::cerr << "[WhalePipeline] Dumped tensors to " << base << "_*.npy" << std::endl;
        } catch (const std::exception& e) {
            std::cerr << "[WhalePipeline] tensor dump failed: " << e.what() << std::endl;
        }
    }

    return audio;
}

} // namespace sao
