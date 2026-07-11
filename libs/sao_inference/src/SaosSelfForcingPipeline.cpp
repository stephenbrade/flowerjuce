#include "sao_inference/SaosSelfForcingPipeline.h"
#include "sao_inference/OnnxVaeDecoder.h"

#include <cnpy.h>

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <stdexcept>

namespace sao {

namespace {

using Clock = std::chrono::steady_clock;
auto elapsed_ms(Clock::time_point t0) -> double
{
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

/// Save a flat float buffer as a .npy under `dir/<name>.npy` using the given shape.
/// Silently no-ops when `dir` is empty (i.e. no SAOS_DUMP_DIR env var was set).
static void dump_npy(const std::string& dir,
                     const std::string& name,
                     const float* data,
                     const std::vector<size_t>& shape)
{
    if (dir.empty()) return;
    namespace fs = std::filesystem;
    fs::create_directories(dir);
    cnpy::npy_save(dir + "/" + name + ".npy", data, shape, "w");
}

static std::string dump_dir_env()
{
    const char* p = std::getenv("SAOS_DUMP_DIR");
    return (p == nullptr) ? std::string{} : std::string{p};
}

/// Sigmoid-of-logsnr schedule, matching `sample_rf` in `stable_audio_tools.inference.sampling`:
///   logsnr_max = log((1-sigma_max)/sigma_max + 1e-6) if sigma_max < 1 else -6
///   logsnr     = linspace(logsnr_max, 2, steps+1)
///   t          = sigmoid(-logsnr)
///   t[0]       = sigma_max
///   t[-1]      = 0
/// (linear is wrong for distilled rectified-flow models — they're trained against this schedule.)
static std::vector<float> make_sigmas(float sigma_max, int steps)
{
    const float logsnr_max = (sigma_max < 1.0f)
        ? std::log(((1.0f - sigma_max) / sigma_max) + 1e-6f)
        : -6.0f;
    const float logsnr_end = 2.0f;
    std::vector<float> s(steps + 1);
    for (int i = 0; i <= steps; ++i) {
        const float frac = static_cast<float>(i) / static_cast<float>(steps);
        const float logsnr = logsnr_max + frac * (logsnr_end - logsnr_max);
        s[i] = 1.0f / (1.0f + std::exp(logsnr));
    }
    s.front() = sigma_max;
    s.back()  = 0.0f;
    return s;
}

} // namespace

SaosSelfForcingPipeline::SaosSelfForcingPipeline(const ZenonPipelineConfig& config)
    : m_config(config)
{
    const bool cuda = config.use_cuda;

    if (config.t5_onnx_path.empty())
        throw std::runtime_error("SaosSelfForcingPipeline: t5_onnx_path not set in config");
    if (config.dit_prefill_onnx_path.empty())
        throw std::runtime_error("SaosSelfForcingPipeline: dit_prefill_onnx_path not set in config");
    if (config.dit_decode_onnx_path.empty())
        throw std::runtime_error("SaosSelfForcingPipeline: dit_decode_onnx_path not set in config");
    if (config.vae_decoder_onnx_path.empty())
        throw std::runtime_error("SaosSelfForcingPipeline: vae_decoder_onnx_path not set in config");

    m_t5 = std::make_unique<T5Encoder>(config.t5_onnx_path, cuda, config.use_coreml);
    // SAOS: embed_dim=1024, num_heads=8 → head_dim=128 (model-specific constants from config)
    const int kv_heads = 8;
    const int head_dim = config.embed_dim / kv_heads;  // 128

    m_dit = std::make_unique<DitSelfForcingModel>(
        config.dit_prefill_onnx_path,
        config.dit_decode_onnx_path,
        /*depth=*/16,
        config.context_size,
        /*t5_len=*/kT5SeqLen + 1,  // 64 T5 tokens + 1 seconds_total
        kv_heads,
        head_dim,
        cuda
    );
    m_vae_decoder = std::make_unique<OnnxVaeDecoder>(
        config.vae_decoder_onnx_path, config.vae_scale, cuda, config.use_coreml);
    m_number_embedder = std::make_unique<NumberEmbedder>(
        config.number_embedder_weights_dir, /*fp16=*/false);

    std::cout << "[SaosSelfForcingPipeline] Initialized"
              << " context_size="      << config.context_size
              << " block_size="        << config.block_size
              << " pingpong_steps="    << config.num_pingpong_steps
              << " cfg_scale="         << config.cfg_scale
              << " input_add_cfg_scale=" << config.input_add_cfg_scale
              << std::endl;
}

// ---------------------------------------------------------------------------
// generate_single_block
// ---------------------------------------------------------------------------
std::vector<float> SaosSelfForcingPipeline::generate_single_block(
    const std::vector<int64_t>& input_ids,
    const std::vector<int64_t>& attention_mask,
    const std::vector<float>& rms_block,
    const std::vector<float>& cqt_block,
    uint32_t seed,
    float cfg_scale,
    float input_add_cfg_scale,
    const std::vector<float>* inpaint_carry_in,
    std::vector<float>* inpaint_carry_out,
    const std::vector<float>* precomputed_t5_masked)
{
    const int C            = m_config.latent_dim;
    const int T            = m_config.latent_length;         // context_size + block_size
    const int ctx          = m_config.context_size;
    const int blk          = m_config.block_size;
    const int ds           = m_config.downsampling_ratio;
    const int steps        = m_config.num_pingpong_steps;
    const float s_T        = cfg_scale;
    const float s_I        = input_add_cfg_scale;
    const int cond_dim     = m_config.cond_token_dim;
    const int seq_len      = kT5SeqLen + 1;   // T5 tokens + seconds_total embed

    assert(T == ctx + blk);
    assert(static_cast<int>(rms_block.size()) == T);
    assert(static_cast<int>(cqt_block.size()) == 128 * T);

    auto t_all = Clock::now();

    // -----------------------------------------------------------------------
    // 1. T5 encode (or reuse precomputed masked embeddings)
    // -----------------------------------------------------------------------
    auto t0 = Clock::now();
    std::vector<float> t5_embeds;
    if (precomputed_t5_masked != nullptr
        && static_cast<int>(precomputed_t5_masked->size()) == kT5SeqLen * cond_dim)
    {
        t5_embeds = *precomputed_t5_masked;
        if (m_verbose)
            std::cerr << "[SaosSelfForcingPipeline] T5 cache hit (skipped ONNX) ms=" << elapsed_ms(t0) << std::endl;
    }
    else
    {
        t5_embeds = m_t5->encode(input_ids, attention_mask);
        for (int i = 0; i < kT5SeqLen; ++i) {
            const float mv = static_cast<float>(attention_mask[static_cast<size_t>(i)]);
            for (int j = 0; j < cond_dim; ++j)
                t5_embeds[static_cast<size_t>(i * cond_dim + j)] *= mv;
        }
        if (m_verbose)
            std::cerr << "[SaosSelfForcingPipeline] T5 encode ms=" << elapsed_ms(t0) << std::endl;
    }
    m_last_t5_masked = t5_embeds;
    const double t5_ms_val = elapsed_ms(t0);

    // -----------------------------------------------------------------------
    // 2. seconds_total embedding
    // -----------------------------------------------------------------------
    auto t_cond = Clock::now();
    const float seconds_total = static_cast<float>(T) * static_cast<float>(ds)
                                 / static_cast<float>(m_config.sample_rate);
    auto seconds_embed = m_number_embedder->embed(seconds_total);

    // cross_attn_cond = [t5_embeds (64 × cond_dim) | seconds_embed (1 × cond_dim)]
    // Shape: (seq_len, cond_dim) = (65, 768), flat row-major
    std::vector<float> cross_attn_cond(static_cast<size_t>(seq_len * cond_dim), 0.0f);
    std::memcpy(cross_attn_cond.data(), t5_embeds.data(),
                static_cast<size_t>(kT5SeqLen * cond_dim) * sizeof(float));
    std::memcpy(cross_attn_cond.data() + kT5SeqLen * cond_dim,
                seconds_embed.data(),
                static_cast<size_t>(cond_dim) * sizeof(float));

    // global_embed = seconds_embed  (same embedding, used as prepend/postpend)
    const std::vector<float>& global_embed = seconds_embed;

    // -----------------------------------------------------------------------
    // 3. enc_enc_mask: 0 for encoder frames, 1 for decoder frames (flat (T,))
    // -----------------------------------------------------------------------
    std::vector<float> enc_enc_mask(static_cast<size_t>(T), 0.0f);
    for (int i = ctx; i < T; ++i)
        enc_enc_mask[static_cast<size_t>(i)] = 1.0f;

    // -----------------------------------------------------------------------
    // 4. inpaint context (carry buffer or cold-start zeros)
    // -----------------------------------------------------------------------
    const size_t CT = static_cast<size_t>(C) * T;
    std::vector<float> inpaint_input(CT, 0.0f);

    const size_t carry_elems = CT;
    const bool   have_carry  =
        inpaint_carry_in != nullptr &&
        inpaint_carry_in->size() == carry_elems;

    if (have_carry) {
        std::memcpy(inpaint_input.data(), inpaint_carry_in->data(),
                    carry_elems * sizeof(float));
    }
    // else: zero-initialized (cold start)

    // inpaint_mask: 1 for context (0..ctx-1), 0 for decoder (ctx..T-1)
    std::vector<float> inpaint_mask(static_cast<size_t>(T), 0.0f);
    for (int i = 0; i < ctx; ++i)
        inpaint_mask[static_cast<size_t>(i)] = 1.0f;

    // -----------------------------------------------------------------------
    // 5. input_add tensors (rms, cqt — inpaint_mask/masked_input handled below)
    //
    // The Python pipeline runs every pass_through control through
    // PassThroughConditioner.forward() which clamps to [min_val, max_val] and
    // divides by (max_val - min_val) so values reach the DiT in [0, 1].
    // The conditioner is NOT in the ONNX graph, so we replicate it here.
    // -----------------------------------------------------------------------
    auto pass_through_norm = [](const std::vector<float>& src,
                                float min_val, float max_val) {
        const float denom = std::max(max_val - min_val, 1e-8f);
        std::vector<float> out;
        out.reserve(src.size());
        for (float v : src) {
            const float clamped = std::min(std::max(v, min_val), max_val);
            out.push_back((clamped - min_val) / denom);
        }
        return out;
    };

    InputAddTensor rms_add;
    rms_add.name     = "rms";
    rms_add.channels = 1;
    rms_add.data     = pass_through_norm(rms_block,
                                         m_config.rms_pass_through_min,
                                         m_config.rms_pass_through_max);

    InputAddTensor cqt_add;
    cqt_add.name     = "cqt";
    cqt_add.channels = 128;
    cqt_add.data     = pass_through_norm(cqt_block,
                                         m_config.cqt_pass_through_min,
                                         m_config.cqt_pass_through_max);

    // -----------------------------------------------------------------------
    // 6. Pingpong sampling loop
    // -----------------------------------------------------------------------
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const auto sigmas = make_sigmas(1.0f, steps);

    // Start from pure noise in the decoder region; context region is handled by inpaint
    std::vector<float> x(CT, 0.0f);
    for (size_t i = 0; i < CT; ++i)
        x[i] = nd(rng);

    // Clear KV cache before each block
    m_dit->clear_cache();
    const double cond_ms_val = elapsed_ms(t_cond);

    auto t_dit = Clock::now();
    // Phase B parity dump: SAOS_DUMP_DIR env var enables dumping cold-start step-0 tensors.
    const std::string dump_dir = (!have_carry) ? dump_dir_env() : std::string{};
    if (!dump_dir.empty()) {
        std::cerr << "[SaosSelfForcingPipeline] parity dump → " << dump_dir << std::endl;
    }

    for (int step = 0; step < steps; ++step) {
        const float t_cur  = sigmas[step];
        const float t_next = sigmas[step + 1];

        // 6a. Apply inpaint conditioning: noise the context region to sigma t_cur
        {
            for (int ch = 0; ch < C; ++ch) {
                for (int fr = 0; fr < ctx; ++fr) {
                    const size_t idx = static_cast<size_t>(ch * T + fr);
                    const float  ci  = inpaint_input[idx];
                    // mask=1 here: x = ci*(1-t) + randn*t
                    x[idx] = ci * (1.0f - t_cur) + nd(rng) * t_cur;
                }
                // Decoder region (fr=ctx..T-1): keep x as-is (mask=0, not overridden)
            }
        }

        // 6b. Build B=3 double-CFG batch
        // Assemble inpaint_mask/masked_input as InputAddTensors
        InputAddTensor im_add;
        im_add.name     = "inpaint_mask";
        im_add.channels = 1;
        im_add.data     = inpaint_mask;

        InputAddTensor ii_add;
        ii_add.name     = "inpaint_masked_input";
        ii_add.channels = C;
        ii_add.data     = inpaint_input;

        // Full input_add in manifest order: inpaint_mask, inpaint_masked_input, rms, cqt
        std::vector<InputAddTensor> full_input_add = {im_add, ii_add, rms_add, cqt_add};

        // Parity dump (step 0 of cold-start block): the B=1 inputs we'd hand to the DiT,
        // plus the sigma schedule. Names must match scripts/dump_saos_python_step0.py.
        if (!dump_dir.empty() && step == 0) {
            const size_t T_sz = static_cast<size_t>(T);
            const size_t Csz  = static_cast<size_t>(C);
            const size_t cdsz = static_cast<size_t>(cond_dim);
            const size_t slsz = static_cast<size_t>(seq_len);

            dump_npy(dump_dir, "x_b1",                x.data(),                {1, Csz, T_sz});
            const float t_scalar = t_cur;
            dump_npy(dump_dir, "t_b1",                &t_scalar,               {1});
            dump_npy(dump_dir, "cross_attn_cond_b1",  cross_attn_cond.data(),  {1, slsz, cdsz});
            dump_npy(dump_dir, "global_embed_b1",     global_embed.data(),     {1, cdsz});
            dump_npy(dump_dir, "enc_enc_mask_b1",     enc_enc_mask.data(),     {1, 1, T_sz});
            dump_npy(dump_dir, "inpaint_mask_b1",     inpaint_mask.data(),     {1, 1, T_sz});
            dump_npy(dump_dir, "inpaint_masked_input_b1",
                     inpaint_input.data(),                                     {1, Csz, T_sz});
            dump_npy(dump_dir, "rms_b1",              rms_add.data.data(),     {1, 1, T_sz});
            dump_npy(dump_dir, "cqt_b1",              cqt_add.data.data(),     {1, 128, T_sz});

            // Concatenated input_add channel order [inpaint_mask | inpaint_masked_input | rms | cqt]
            // = 1 + 64 + 1 + 128 = 194.
            const int total_ch = 1 + C + 1 + 128;
            std::vector<float> input_add_cat(static_cast<size_t>(total_ch) * T_sz, 0.0f);
            int off = 0;
            auto write_ch = [&](const std::vector<float>& src, int ch_n) {
                std::memcpy(input_add_cat.data() + off * T_sz,
                            src.data(),
                            static_cast<size_t>(ch_n) * T_sz * sizeof(float));
                off += ch_n;
            };
            write_ch(inpaint_mask,  1);
            write_ch(inpaint_input, C);
            write_ch(rms_add.data,  1);
            write_ch(cqt_add.data,  128);
            dump_npy(dump_dir, "input_add_cond_b1", input_add_cat.data(),
                     {1, static_cast<size_t>(total_ch), T_sz});

            dump_npy(dump_dir, "sigmas", sigmas.data(),
                     {static_cast<size_t>(sigmas.size())});
        }

        std::vector<float> x3, t3, cross3, glob3, enc3;
        std::vector<InputAddTensor> input_add3;
        SaosCfgBatch::build_b3_batch(
            x, {t_cur},
            cross_attn_cond, global_embed, enc_enc_mask,
            full_input_add,
            C, T, seq_len, cond_dim,
            x3, t3, cross3, glob3, enc3, input_add3);

        // 6c. Run DiT (prefill on step 0, decode on steps 1+)
        std::vector<float> v3;
        if (step == 0) {
            // Prefill: full forward, populates KV cache
            v3 = m_dit->prefill(x3, t3, cross3, glob3, enc3, input_add3,
                                /*B=*/3, seq_len, C, T, cond_dim);
        } else {
            // Decode: decoder-only, reuses KV cache
            // Returns (3, C, blk) — only the novel decoder frames
            auto v_decode = m_dit->decode(x3, t3, cross3, glob3, enc3, input_add3,
                                          /*B=*/3, seq_len, C, T, cond_dim);
            // Expand to (3, C, T) by zero-padding the encoder region
            // (context frames' v doesn't affect x since inpaint_mask=1 there)
            v3.assign(static_cast<size_t>(3 * C * T), 0.0f);
            const size_t blk_n = static_cast<size_t>(3 * C * blk);
            assert(v_decode.size() == blk_n);
            // Source layout: (3, C, blk); destination: (3, C, T) with offset ctx in dim T
            for (int b = 0; b < 3; ++b) {
                for (int ch = 0; ch < C; ++ch) {
                    const float* src = v_decode.data() + (b * C + ch) * blk;
                    float*       dst = v3.data()        + (b * C + ch) * T + ctx;
                    std::memcpy(dst, src, static_cast<size_t>(blk) * sizeof(float));
                }
            }
        }

        // 6d. Combine double-CFG
        auto v = SaosCfgBatch::combine_double_cfg(v3, C, T, s_T, s_I);

        if (!dump_dir.empty() && step == 0) {
            const size_t T_sz = static_cast<size_t>(T);
            const size_t Csz  = static_cast<size_t>(C);
            const size_t per_branch = Csz * T_sz;

            dump_npy(dump_dir, "v3",          v3.data(), {3, Csz, T_sz});
            dump_npy(dump_dir, "v_cond",      v3.data() + 0 * per_branch, {1, Csz, T_sz});
            dump_npy(dump_dir, "v_partial",   v3.data() + 1 * per_branch, {1, Csz, T_sz});
            dump_npy(dump_dir, "v_uncond",    v3.data() + 2 * per_branch, {1, Csz, T_sz});
            dump_npy(dump_dir, "v_combined",  v.data(),  {1, Csz, T_sz});
        }

        // 6e. Euler step on decoder region; context region handled by inpaint in next iteration
        for (int ch = 0; ch < C; ++ch) {
            for (int fr = ctx; fr < T; ++fr) {
                const size_t idx    = static_cast<size_t>(ch * T + fr);
                const float  den    = x[idx] - t_cur * v[idx];
                const float  noise  = nd(rng);
                x[idx] = (1.0f - t_next) * den + t_next * noise;
            }
        }

        if (m_verbose)
            std::cerr << "[SaosSelfForcingPipeline] step " << step + 1 << "/" << steps
                      << " t=" << t_cur << "→" << t_next << std::endl;
    }

    // Final: restore context from inpaint_masked_input
    for (int ch = 0; ch < C; ++ch)
        std::memcpy(x.data() + ch * T, inpaint_input.data() + ch * T,
                    static_cast<size_t>(ctx) * sizeof(float));

    const double dit_ms_val = elapsed_ms(t_dit);
    if (m_verbose)
        std::cerr << "[SaosSelfForcingPipeline] pingpong done, dit_ms=" << dit_ms_val << std::endl;

    // -----------------------------------------------------------------------
    // 7. VAE-decode the last 48 latents of x and keep only the last blk*ds
    //    samples as the novel output. 48 latents gives the VAE enough
    //    temporal context (~1s) to avoid boundary artefacts while keeping
    //    decode time manageable for real-time streaming.
    // -----------------------------------------------------------------------
    std::vector<float> novel_latents(static_cast<size_t>(C * blk));
    for (int ch = 0; ch < C; ++ch) {
        std::memcpy(novel_latents.data() + ch * blk,
                    x.data() + ch * T + ctx,
                    static_cast<size_t>(blk) * sizeof(float));
    }

    constexpr int kVaeWindow = 48;
    const int vae_latents = std::min(kVaeWindow, T);
    const int vae_start = T - vae_latents;

    std::vector<float> vae_input(static_cast<size_t>(C * vae_latents));
    for (int ch = 0; ch < C; ++ch) {
        std::memcpy(vae_input.data() + ch * vae_latents,
                    x.data() + ch * T + vae_start,
                    static_cast<size_t>(vae_latents) * sizeof(float));
    }

    auto t_vae = Clock::now();
    auto audio_full = m_vae_decoder->decode(vae_input, vae_latents);
    const double vae_ms_val = elapsed_ms(t_vae);

    const int64_t n_vae_samples = static_cast<int64_t>(vae_latents) * static_cast<int64_t>(m_config.downsampling_ratio);
    const int64_t n_novel = static_cast<int64_t>(blk) * static_cast<int64_t>(m_config.downsampling_ratio);
    const size_t expected_out = static_cast<size_t>(2 * n_vae_samples);
    if (audio_full.size() != expected_out) {
        std::cerr << "[SaosSelfForcingPipeline] unexpected VAE output size "
                  << audio_full.size() << " expected " << expected_out << std::endl;
    }
    std::vector<float> audio(static_cast<size_t>(2 * n_novel));
    for (int ch = 0; ch < 2; ++ch) {
        const float* src = audio_full.data()
            + static_cast<size_t>(ch) * static_cast<size_t>(n_vae_samples)
            + static_cast<size_t>(n_vae_samples - n_novel);
        std::memcpy(audio.data() + static_cast<size_t>(ch) * static_cast<size_t>(n_novel),
                    src,
                    static_cast<size_t>(n_novel) * sizeof(float));
    }
    if (m_verbose)
        std::cerr << "[SaosSelfForcingPipeline] vae decode ms=" << vae_ms_val
                  << " decoded_latents=" << vae_latents
                  << " decoded_samples_per_ch=" << n_vae_samples
                  << " novel_samples_per_ch=" << n_novel << std::endl;

    // -----------------------------------------------------------------------
    // 8. Update carry buffer (slide inpaint_input left by blk, write novel latents)
    // -----------------------------------------------------------------------
    auto t_carry = Clock::now();
    // Write generated frames into the end of the context window
    for (int ch = 0; ch < C; ++ch) {
        std::memcpy(inpaint_input.data() + ch * T + ctx,
                    novel_latents.data() + ch * blk,
                    static_cast<size_t>(blk) * sizeof(float));
    }
    // Slide left: inpaint_input[0..T-blk-1] = inpaint_input[blk..T-1]
    std::vector<float> carry(CT, 0.0f);
    for (int ch = 0; ch < C; ++ch) {
        std::memcpy(carry.data() + ch * T,
                    inpaint_input.data() + ch * T + blk,
                    static_cast<size_t>(T - blk) * sizeof(float));
    }

    if (inpaint_carry_out != nullptr)
        *inpaint_carry_out = carry;
    const double carry_ms_val = elapsed_ms(t_carry);

    m_last_timings = { t5_ms_val, cond_ms_val, dit_ms_val, vae_ms_val, carry_ms_val, elapsed_ms(t_all) };

    if (m_verbose) {
        std::cerr << "[SaosSelfForcingPipeline] block done total_ms=" << elapsed_ms(t_all)
                  << " carry=" << (have_carry ? "warm" : "cold") << std::endl;
    }

    return audio;
}

} // namespace sao
