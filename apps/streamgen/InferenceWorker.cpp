#include "InferenceWorker.h"
#include "PreVaeDebugDump.h"
#include "StreamGenDebugLog.h"
#include "GenerationTimelineStore.h"

#include <sao_inference/DebugWhaleEnv.h>
#include <sao_inference/MedianFilter.h>
#include <sao_inference/MidiCqtAugment.h>

#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_core/juce_core.h>

#include <cnpy.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

namespace streamgen {

namespace {

constexpr size_t kMaxWorkerErrorChars = 400;

/// Must match ``WhalePipeline`` block-AR audio block (``kBlockSizeAudio``).
constexpr int kWhaleBlockAudioSamples = 96256;

double steady_delta_ms(
    std::chrono::steady_clock::time_point a,
    std::chrono::steady_clock::time_point b)
{
    return std::chrono::duration<double, std::milli>(b - a).count();
}

/// Same clamp + linear map as pass-through conditioning in ``SaosSelfForcingPipeline`` and
/// ``assemble_inpaint_conditioning_whale`` (DiT / inpaint sees values in [0, 1]).
std::vector<float> pass_through_normalize_copy(
    const std::vector<float>& src,
    float min_val,
    float max_val)
{
    const float denom = std::max(max_val - min_val, 1e-8f);
    std::vector<float> out;
    out.reserve(src.size());
    for (float v : src)
    {
        const float clamped = std::min(std::max(v, min_val), max_val);
        out.push_back((clamped - min_val) / denom);
    }
    return out;
}

double pipeline_bucket_residual(const sao::ZenonTimingReport& wt)
{
    const double sum = wt.vae_encode_ms + wt.t5_encode_ms + wt.conditioning_ms + wt.sampling_total_ms
        + wt.vae_decode_ms + wt.pipeline_control_prep_ms + wt.pipeline_inpaint_bootstrap_ms
        + wt.pipeline_block_bookkeep_ms + wt.pipeline_latent_pack_ms + wt.pipeline_zenon_noise_ms;
    const double r = wt.total_ms - sum;
    return r > 0.0 ? r : 0.0;
}

/// One line per job; matches the TIMING panel fields (see ``StageTiming`` / ``StageTimingComponent``).
void log_full_stage_timing(const char* mode, int64_t job_id, const StageTiming& t)
{
    streamgen_log(
        juce::String("TIMING_STATS mode=") + juceStringFromUtf8CharPtr(mode)
        + " job_id=" + juce::String(static_cast<juce::int64>(job_id))
        + " queue_age_ms=" + juce::String(t.queue_age_ms, 2)
        + " vae_enc_ms=" + juce::String(t.vae_encode_ms, 2)
        + " t5_ms=" + juce::String(t.t5_encode_ms, 2)
        + " cond_ms=" + juce::String(t.conditioning_ms, 2)
        + " cond_emb_ms=" + juce::String(t.conditioning_number_embed_ms, 2)
        + " cond_asm_ms=" + juce::String(t.conditioning_assemble_ms, 2)
        + " dit_ms=" + juce::String(t.sampling_total_ms, 2)
        + " vae_dec_ms=" + juce::String(t.vae_decode_ms, 2)
        + " p_ctrl_ms=" + juce::String(t.pipeline_control_prep_ms, 2)
        + " pw_rms_ms=" + juce::String(t.pipeline_whale_rms_build_ms, 2)
        + " pw_cqt_ms=" + juce::String(t.pipeline_whale_cqt_build_ms, 2)
        + " p_init_ms=" + juce::String(t.pipeline_inpaint_bootstrap_ms, 2)
        + " p_blk_ms=" + juce::String(t.pipeline_block_bookkeep_ms, 2)
        + " p_pack_ms=" + juce::String(t.pipeline_latent_pack_ms, 2)
        + " p_nz_ms=" + juce::String(t.pipeline_zenon_noise_ms, 2)
        + " pipe_rpt_ms=" + juce::String(t.pipeline_report_total_ms, 2)
        + " prep_ms=" + juce::String(t.prep_ms, 2)
        + " pr_tok_ms=" + juce::String(t.prep_tokenize_ms, 2)
        + " pr_snap_ms=" + juce::String(t.prep_snapshot_ms, 2)
        + " pr_lctrl_ms=" + juce::String(t.prep_live_controls_ms, 2)
        + " pr_rms_ms=" + juce::String(t.prep_whale_rms_ms, 2)
        + " pr_cqt_ms=" + juce::String(t.prep_whale_cqt_ms, 2)
        + " post_ms=" + juce::String(t.post_ms, 2)
        + " wr_out_ms=" + juce::String(t.write_output_ms, 2)
        + " gap_ms=" + juce::String(t.pipeline_bucket_residual_ms, 2)
        + " wall_ms=" + juce::String(t.total_ms, 2)
        + " steps=" + juce::String(t.steps));
}

std::string truncate_exception_message(const char* what)
{
    if (what == nullptr)
        return {};
    std::string s(what);
    if (s.size() > kMaxWorkerErrorChars)
        s.resize(kMaxWorkerErrorChars);
    return s;
}

// ---------------------------------------------------------------------------
// Per-job whale WAV dumps: STREAMGEN_DUMP_JOB_WAV_DIR, STREAMGEN_AUTO_DUMP_WHALE_WAV=1
// ---------------------------------------------------------------------------
#if 1
/// Monotonic file index for whale job WAV dumps.
std::atomic<int> g_whale_job_wav_dump_seq{0};

std::atomic<bool> g_whale_dump_dir_hint_emitted{false};

/// Resolves output directory: `STREAMGEN_DUMP_JOB_WAV_DIR`, else if `STREAMGEN_AUTO_DUMP_WHALE_WAV=1`
/// then `<cwd>/streamgen_whales_out`. Returns an empty `juce::File` when unset.
static juce::File resolve_whale_wav_dump_dir()
{
    const char* dir_env = std::getenv("STREAMGEN_DUMP_JOB_WAV_DIR");
    if (dir_env != nullptr && dir_env[0] != '\0')
        return juce::File(juce::String::fromUTF8(dir_env));

    const char* auto_env = std::getenv("STREAMGEN_AUTO_DUMP_WHALE_WAV");
    if (auto_env != nullptr && std::strcmp(auto_env, "1") == 0)
        return juce::File::getCurrentWorkingDirectory().getChildFile("streamgen_whales_out");

    return {};
}

/// Writes one stereo WAV per completed whale job when a dump directory is resolved (see `resolve_whale_wav_dump_dir`).
/// `planar_lr` matches `StreamGenProcessor::write_output`: [L0..L{n-1}][R0..R{n-1}] (not interleaved).
static void dump_whale_job_wav_if_env(
    const std::vector<float>& planar_lr,
    int64_t job_id,
    int sample_rate_hz)
{
    if (planar_lr.size() < 2 || (planar_lr.size() % 2) != 0)
    {
        std::cerr << "[InferenceWorker] whale WAV dump skipped: invalid stereo buffer size "
                  << planar_lr.size() << std::endl;
        return;
    }
    const int nframes = static_cast<int>(planar_lr.size() / 2);
    if (nframes <= 0 || sample_rate_hz <= 0)
    {
        std::cerr << "[InferenceWorker] whale WAV dump skipped: nframes=" << nframes
                  << " sample_rate_hz=" << sample_rate_hz << std::endl;
        return;
    }

    juce::File dir = resolve_whale_wav_dump_dir();
    if (dir.getFullPathName().isEmpty())
    {
        bool expected = false;
        if (g_whale_dump_dir_hint_emitted.compare_exchange_strong(expected, true))
        {
            std::cerr
                << "[InferenceWorker] whale job produced audio but no WAV was written. Set "
                   "STREAMGEN_AUTO_DUMP_WHALE_WAV=1 (writes ./streamgen_whales_out/) or "
                   "STREAMGEN_DUMP_JOB_WAV_DIR=/path/to/dir\n";
        }
        return;
    }

    (void)dir.createDirectory();
    if (!dir.isDirectory())
    {
        std::cerr << "[InferenceWorker] whale WAV dump dir is not a directory: "
                  << dir.getFullPathName().toStdString() << std::endl;
        return;
    }

    const int seq = g_whale_job_wav_dump_seq.fetch_add(1, std::memory_order_relaxed);
    const juce::String fname = juce::String::formatted(
        "whale_dump_%05d_job_%lld.wav", seq, static_cast<long long>(job_id));
    juce::File out = dir.getChildFile(fname);

    juce::AudioBuffer<float> ab(2, nframes);
    for (int i = 0; i < nframes; ++i)
    {
        ab.setSample(0, i, planar_lr[static_cast<size_t>(i)]);
        ab.setSample(1, i, planar_lr[static_cast<size_t>(nframes) + static_cast<size_t>(i)]);
    }

    juce::WavAudioFormat wav;
    std::unique_ptr<juce::FileOutputStream> fos = std::make_unique<juce::FileOutputStream>(out);
    if (fos == nullptr || !fos->openedOk())
    {
        std::cerr << "[InferenceWorker] cannot open for write: " << out.getFullPathName().toStdString()
                  << std::endl;
        return;
    }

    std::unique_ptr<juce::AudioFormatWriter> writer(wav.createWriterFor(
        fos.release(),
        static_cast<double>(sample_rate_hz),
        static_cast<unsigned int>(ab.getNumChannels()),
        16,
        {},
        0));
    if (writer == nullptr)
    {
        std::cerr << "[InferenceWorker] WAV writer creation failed: " << out.getFullPathName().toStdString()
                  << std::endl;
        return;
    }
    writer->writeFromAudioSampleBuffer(ab, 0, ab.getNumSamples());
    writer.reset();
    streamgen_log("InferenceWorker: whale WAV wrote " + out.getFullPathName());
}
#endif

// (no-op stub removed — real implementation above is now active)

/// Load mono float PCM at ``model_sr`` Hz from a WAV/FLAC file (first channel, or L+R mean if stereo).
static std::vector<float> load_wav_mono_model_sr_juce(const char* path_utf8, int model_sr)
{
    std::vector<float> out;
    if (path_utf8 == nullptr || path_utf8[0] == '\0' || model_sr <= 0)
        return out;
    juce::File f(juce::String::fromUTF8(path_utf8));
    if (!f.existsAsFile())
        return out;
    juce::AudioFormatManager fm;
    fm.registerBasicFormats();
    std::unique_ptr<juce::AudioFormatReader> reader(fm.createReaderFor(f));
    if (reader == nullptr)
        return out;
    const int n = static_cast<int>(reader->lengthInSamples);
    if (n <= 0)
        return out;
    juce::AudioBuffer<float> buf(static_cast<int>(reader->numChannels), n);
    reader->read(&buf, 0, n, 0, true, true);
    const double native_hz = reader->sampleRate > 0.0 ? reader->sampleRate : 44100.0;
    std::vector<float> mono(static_cast<size_t>(n));
    if (reader->numChannels == 1)
    {
        std::memcpy(mono.data(), buf.getReadPointer(0), static_cast<size_t>(n) * sizeof(float));
    }
    else
    {
        const float* L = buf.getReadPointer(0);
        const float* R = buf.getReadPointer(1);
        for (int i = 0; i < n; ++i)
            mono[static_cast<size_t>(i)] = 0.5f * (L[i] + R[i]);
    }
    if (std::abs(native_hz - static_cast<double>(model_sr)) < 1.0e-3)
        return mono;
    const double ratio = native_hz / static_cast<double>(model_sr);
    const auto out_len = static_cast<size_t>(juce::jmax(
        1.0,
        std::ceil(static_cast<double>(n) / ratio)));
    out.resize(out_len);
    const size_t last_in = static_cast<size_t>(n > 0 ? n - 1 : 0);
    for (size_t j = 0; j < out_len; ++j)
    {
        const double src_f = static_cast<double>(j) * ratio;
        const auto i0 = static_cast<size_t>(std::floor(src_f));
        const float frac = static_cast<float>(src_f - std::floor(src_f));
        if (i0 >= last_in)
            out[j] = mono[last_in];
        else
            out[j] = mono[i0] * (1.0f - frac) + mono[i0 + 1u] * frac;
    }
    return out;
}

static bool write_stereo_planar_wav_file(
    const juce::File& out,
    const std::vector<float>& planar_lr,
    int sample_rate_hz)
{
    if (planar_lr.size() < 2 || (planar_lr.size() % 2) != 0)
        return false;
    const int nframes = static_cast<int>(planar_lr.size() / 2);
    if (nframes <= 0 || sample_rate_hz <= 0)
        return false;
    juce::AudioBuffer<float> ab(2, nframes);
    for (int i = 0; i < nframes; ++i)
    {
        ab.setSample(0, i, planar_lr[static_cast<size_t>(i)]);
        ab.setSample(1, i, planar_lr[static_cast<size_t>(nframes) + static_cast<size_t>(i)]);
    }
    juce::WavAudioFormat wav;
    std::unique_ptr<juce::FileOutputStream> fos = std::make_unique<juce::FileOutputStream>(out);
    if (fos == nullptr || !fos->openedOk())
        return false;
    std::unique_ptr<juce::AudioFormatWriter> writer(wav.createWriterFor(
        fos.release(),
        static_cast<double>(sample_rate_hz),
        static_cast<unsigned int>(ab.getNumChannels()),
        16,
        {},
        0));
    if (writer == nullptr)
        return false;
    writer->writeFromAudioSampleBuffer(ab, 0, ab.getNumSamples());
    writer.reset();
    return true;
}

} // namespace

void InferenceWorker::set_parity_novel_wav_output(juce::File out_wav)
{
    m_parity_novel_concat_stereo.clear();
    m_parity_novel_wav_out = std::move(out_wav);
}

void InferenceWorker::flush_parity_novel_wav(int sample_rate_hz)
{
    if (m_parity_novel_wav_out.getFullPathName().isEmpty() || m_parity_novel_concat_stereo.empty())
        return;
    (void)m_parity_novel_wav_out.getParentDirectory().createDirectory();
    if (write_stereo_planar_wav_file(m_parity_novel_wav_out, m_parity_novel_concat_stereo, sample_rate_hz))
        streamgen_log("InferenceWorker: parity novel WAV wrote " + m_parity_novel_wav_out.getFullPathName());
    else
        streamgen_log("InferenceWorker: parity novel WAV write failed " + m_parity_novel_wav_out.getFullPathName());
    m_parity_novel_concat_stereo.clear();
}

InferenceWorker::InferenceWorker(StreamGenProcessor& processor)
    : juce::Thread("StreamGen Inference Worker"),
      m_processor(processor),
      m_timeline(processor.timeline_store())
{
}

InferenceWorker::~InferenceWorker()
{
    stopThread(5000);
}

bool InferenceWorker::load_pipeline(
    const std::string& manifest_path,
    bool use_cuda,
    bool use_coreml,
    bool use_mlx_vae,
    const std::string& whale_ref_audio_path)
{
    DBG("InferenceWorker: loading pipeline from " + juceStringFromUtf8View(manifest_path));
    streamgen_log("InferenceWorker::load_pipeline begin: " + juceStringFromUtf8View(manifest_path));

    juce::File mf(juceStringFromUtf8View(manifest_path));
    const juce::String mf_name = mf.getFileName();
    const bool whale_like_manifest = (mf_name == juce::String("whale_pipeline_manifest.json")
                                        || mf_name == juce::String("fsd50k_pipeline_manifest.json"));
    if (whale_like_manifest)
    {
        m_whale_pipeline.reset();
        m_whale_live_controls.reset();
        m_pipeline.reset();
        m_whale_mode = false;
        m_whale_inpaint_carry.clear();
        m_processor.clear_whale_parity_control_mono_timeline();
        m_whale_parity_silent_ref = false;

        m_config = sao::ZenonPipelineConfig::load(manifest_path);
        m_config.use_cuda = use_cuda;
        m_config.use_coreml = use_coreml;
        m_config.use_mlx_vae = use_mlx_vae;

        if (m_config.silence_mean_bin_path.empty() || m_config.silence_scale_bin_path.empty())
        {
            streamgen_log(
                "Whale StreamGen: silence stats paths missing in manifest; WhalePipeline will fallback to zeros.");
        }
        else
        {
            juce::File mean_j_pre(m_config.silence_mean_bin_path);
            juce::File scale_j_pre(m_config.silence_scale_bin_path);
            juce::File stats_j_pre(m_config.silence_stats_json_path);
            if (!mean_j_pre.existsAsFile() || !scale_j_pre.existsAsFile() || !stats_j_pre.existsAsFile())
            {
                streamgen_log(
                    "Whale StreamGen: silence stats files missing; WhalePipeline will fallback to zeros.");
            }
        }

        const bool whale_fp16_models = []()
        {
            const char* e = std::getenv("SAO_WHALE_FP16_MODELS");
            return e != nullptr && e[0] == '1' && e[1] == '\0';
        }();
        m_whale_pipeline = std::make_unique<sao::WhalePipeline>(m_config, whale_fp16_models);
        m_whale_pipeline->set_verbose(m_pipeline_verbose);
        m_whale_mode = true;

        std::string native_cqt_bases;
        {
            juce::File manifest_file(juceStringFromUtf8View(manifest_path));
            juce::File bases_file = manifest_file.getParentDirectory().getChildFile("whale_librosa_cqt_bases.npz");
            if (bases_file.existsAsFile())
                native_cqt_bases = bases_file.getFullPathName().toStdString();
        }
        m_whale_live_controls = std::make_unique<sao::WhaleLiveControls>(
            sao::WhaleControlsOnnxModels(
                m_config.whale_rms_control_onnx_path,
                m_config.whale_cqt_control_onnx_path,
                use_cuda),
            native_cqt_bases);
        streamgen_log(
            "Whale StreamGen: live controls enabled (source priority: ONNX controls -> native CQT -> CPU fallback).");
        if (!whale_ref_audio_path.empty())
            streamgen_log("Whale StreamGen: --whale-audio ignored in live-only mode.");

        std::string t5_dir = m_config.t5_onnx_path;
        auto last_slash = t5_dir.rfind('/');
        std::string tokenizer_dir = (last_slash != std::string::npos) ? t5_dir.substr(0, last_slash) : ".";
        std::string sp_path = tokenizer_dir + "/t5_tokenizer.model";
        m_tokenizer = std::make_unique<sao::Tokenizer>(sp_path, 64);

        ModelConstants constants;
        constants.sample_rate = m_config.sample_rate;
        constants.sample_size = m_config.sample_size;
        constants.latent_dim = m_config.latent_dim;
        constants.latent_length = m_config.latent_length;
        constants.downsampling_ratio = m_config.downsampling_ratio;
        m_processor.configure(constants);
        m_processor.apply_whale_live_scheduler_defaults();

        m_have_t5_cache = false;
        m_cached_t5_masked.clear();
        m_t5_cache_ids.clear();
        m_t5_cache_mask.clear();

        DBG("InferenceWorker: whale pipeline loaded (live controls)");
        streamgen_log("InferenceWorker::load_pipeline OK whale sample_size=" + juce::String(m_config.sample_size)
            + " fp16_models=" + juce::String(whale_fp16_models ? "1" : "0"));
        if (whale_fp16_models)
            streamgen_log("Whale StreamGen: SAO_WHALE_FP16_MODELS=1 (manifest *_fp16 ONNX paths when set)");

        {
            const char* sf = std::getenv("STREAMGEN_WHALE_PARITY_SILENT_REF");
            m_whale_parity_silent_ref = (sf != nullptr && std::strcmp(sf, "1") == 0);
            if (m_whale_parity_silent_ref)
                streamgen_log("Whale parity: STREAMGEN_WHALE_PARITY_SILENT_REF=1 (ref_audio forced to zeros)");
        }
        if (const char* pc = std::getenv("STREAMGEN_WHALE_CONTROL_REF_WAV"))
        {
            if (pc[0] != '\0')
            {
                auto mono = load_wav_mono_model_sr_juce(pc, m_config.sample_rate);
                if (!mono.empty())
                {
                    const int nmono = static_cast<int>(mono.size());
                    m_processor.set_whale_parity_control_mono_timeline(std::move(mono));
                    streamgen_log("Whale parity: STREAMGEN_WHALE_CONTROL_REF_WAV loaded samples="
                        + juce::String(nmono));
                }
                else
                {
                    streamgen_log(
                        "Whale parity: STREAMGEN_WHALE_CONTROL_REF_WAV empty or failed to load: "
                        + juce::String::fromUTF8(pc));
                }
            }
        }
        return true;
    }

    m_whale_pipeline.reset();
    m_whale_live_controls.reset();
    m_saos_pipeline.reset();
    m_enc_dec_pipeline.reset();
    m_whale_mode = false;
    m_saos_mode = false;
    m_enc_dec_mode = false;
    m_whale_inpaint_carry.clear();
    m_saos_blocks_generated = 0;

    m_config = sao::ZenonPipelineConfig::load(manifest_path);
    m_config.use_cuda = use_cuda;
    m_config.use_coreml = use_coreml;
    m_config.use_mlx_vae = use_mlx_vae;

    // Detect enc-dec block-AR by presence of enc_dec_context_latents (set from "enc_dec" JSON key)
    const bool is_enc_dec = m_config.enc_dec_context_latents > 0;

    // Detect SAOS self-forcing by presence of block_size in config (set from "self_forcing" JSON key)
    const bool is_saos = m_config.block_size > 0;

    if (is_saos)
    {
        m_saos_pipeline = std::make_unique<sao::SaosSelfForcingPipeline>(m_config);
        m_saos_pipeline->set_verbose(m_pipeline_verbose);
        m_saos_mode = true;

        std::string native_cqt_bases;
        {
            juce::File manifest_file(juceStringFromUtf8View(manifest_path));
            juce::File manifest_dir = manifest_file.getParentDirectory();
            juce::File bases_file = manifest_dir.getChildFile("whale_librosa_cqt_bases.npz");
            if (!bases_file.existsAsFile())
            {
                juce::File whale_sibling = manifest_dir.getParentDirectory().getChildFile("whale")
                    .getChildFile("whale_librosa_cqt_bases.npz");
                if (whale_sibling.existsAsFile())
                    bases_file = whale_sibling;
            }
            if (bases_file.existsAsFile())
                native_cqt_bases = bases_file.getFullPathName().toStdString();
            else
                streamgen_log("SAOS StreamGen: whale_librosa_cqt_bases.npz not found next to manifest or in sibling whale/ dir; CQT will use Kiss CPU fallback");
        }
        m_whale_live_controls = std::make_unique<sao::WhaleLiveControls>(
            sao::WhaleControlsOnnxModels(
                m_config.whale_rms_control_onnx_path,
                m_config.whale_cqt_control_onnx_path,
                use_cuda),
            native_cqt_bases);
        streamgen_log("SAOS StreamGen: live controls enabled (reusing WhaleLiveControls).");

        std::string t5_dir = m_config.t5_onnx_path;
        auto last_slash = t5_dir.rfind('/');
        std::string tokenizer_dir = (last_slash != std::string::npos) ? t5_dir.substr(0, last_slash) : ".";
        std::string sp_path = tokenizer_dir + "/t5_tokenizer.model";
        m_tokenizer = std::make_unique<sao::Tokenizer>(sp_path, 64);

        ModelConstants constants;
        constants.sample_rate = m_config.sample_rate;
        constants.sample_size = m_config.sample_size;
        constants.latent_dim = m_config.latent_dim;
        constants.latent_length = m_config.latent_length;
        constants.downsampling_ratio = m_config.downsampling_ratio;
        constants.saos_block_size = m_config.block_size;
        m_processor.configure(constants);
        m_processor.apply_saos_live_scheduler_defaults();

        m_have_t5_cache = false;
        m_cached_t5_masked.clear();
        m_t5_cache_ids.clear();
        m_t5_cache_mask.clear();

        DBG("InferenceWorker: SAOS self-forcing pipeline loaded"
            " (block_size=" + juce::String(m_config.block_size)
            + ", context_size=" + juce::String(m_config.context_size)
            + ", cuda=" + juce::String(use_cuda ? "yes" : "no") + ")");
        streamgen_log("InferenceWorker::load_pipeline OK SAOS self-forcing"
            " block=" + juce::String(m_config.block_size)
            + " ctx=" + juce::String(m_config.context_size)
            + " latent_length=" + juce::String(m_config.latent_length)
            + " steps=" + juce::String(m_config.num_pingpong_steps));
        return true;
    }

    if (is_enc_dec)
    {
        const bool enc_dec_fp16 = []() {
            const char* e = std::getenv("SAO_ENC_DEC_FP16_MODELS");
            return e != nullptr && e[0] == '1' && e[1] == '\0';
        }();
        m_enc_dec_pipeline = std::make_unique<sao::EncDecPipeline>(m_config, enc_dec_fp16);
        m_enc_dec_pipeline->set_verbose(m_pipeline_verbose);
        m_enc_dec_mode = true;

        std::string native_cqt_bases;
        {
            juce::File manifest_file(juceStringFromUtf8View(manifest_path));
            juce::File manifest_dir = manifest_file.getParentDirectory();
            juce::File bases_file = manifest_dir.getChildFile("whale_librosa_cqt_bases.npz");
            if (!bases_file.existsAsFile())
            {
                juce::File whale_sibling = manifest_dir.getParentDirectory().getChildFile("whale")
                    .getChildFile("whale_librosa_cqt_bases.npz");
                if (whale_sibling.existsAsFile())
                    bases_file = whale_sibling;
            }
            if (bases_file.existsAsFile())
                native_cqt_bases = bases_file.getFullPathName().toStdString();
        }
        m_whale_live_controls = std::make_unique<sao::WhaleLiveControls>(
            sao::WhaleControlsOnnxModels(
                m_config.whale_rms_control_onnx_path,
                m_config.whale_cqt_control_onnx_path,
                use_cuda),
            native_cqt_bases);

        std::string t5_dir = m_config.t5_onnx_path;
        auto last_slash = t5_dir.rfind('/');
        std::string tokenizer_dir = (last_slash != std::string::npos) ? t5_dir.substr(0, last_slash) : ".";
        std::string sp_path = tokenizer_dir + "/t5_tokenizer.model";
        m_tokenizer = std::make_unique<sao::Tokenizer>(sp_path, 64);

        const int block_latent = m_enc_dec_pipeline->block_latents();
        ModelConstants constants;
        constants.sample_rate = m_config.sample_rate;
        constants.sample_size = m_config.sample_size;
        constants.latent_dim = m_config.latent_dim;
        constants.latent_length = m_config.latent_length;
        constants.downsampling_ratio = m_config.downsampling_ratio;
        constants.saos_block_size = block_latent;
        m_processor.configure(constants);

        m_have_t5_cache = false;
        m_cached_t5_masked.clear();
        m_t5_cache_ids.clear();
        m_t5_cache_mask.clear();

        streamgen_log("InferenceWorker::load_pipeline OK enc-dec"
            " block=" + juce::String(block_latent)
            + " ctx=" + juce::String(m_enc_dec_pipeline->context_latents())
            + " latent_length=" + juce::String(m_config.latent_length));
        return true;
    }

    m_pipeline = std::make_unique<sao::ZenonPipeline>(m_config);

    // Load tokenizer from same directory as t5 onnx
    std::string t5_dir = m_config.t5_onnx_path;
    auto last_slash = t5_dir.rfind('/');
    std::string tokenizer_dir = (last_slash != std::string::npos) ? t5_dir.substr(0, last_slash) : ".";
    std::string sp_path = tokenizer_dir + "/t5_tokenizer.model";

    m_tokenizer = std::make_unique<sao::Tokenizer>(sp_path, 64);

    ModelConstants constants;
    constants.sample_rate = m_config.sample_rate;
    constants.sample_size = m_config.sample_size;
    constants.latent_dim = m_config.latent_dim;
    constants.latent_length = m_config.latent_length;
    constants.downsampling_ratio = m_config.downsampling_ratio;
    m_processor.configure(constants);
    m_processor.clear_whale_parity_control_mono_timeline();
    m_whale_parity_silent_ref = false;
    m_processor.scheduler().clear_whale_fixed_keep_ratio();

    m_pipeline->set_verbose(m_pipeline_verbose);

    m_have_t5_cache = false;
    m_cached_t5_masked.clear();
    m_t5_cache_ids.clear();
    m_t5_cache_mask.clear();

    DBG("InferenceWorker: pipeline loaded successfully"
        " (sample_size=" + juce::String(m_config.sample_size)
        + ", latent_dim=" + juce::String(m_config.latent_dim)
        + ", cuda=" + juce::String(use_cuda ? "yes" : "no") + ")");
    streamgen_log("InferenceWorker::load_pipeline OK sample_size=" + juce::String(m_config.sample_size)
        + " model_sr=" + juce::String(m_config.sample_rate)
        + " processor_abs_pos=" + juce::String(m_processor.scheduler().absolute_sample_pos()));

    return true;
}

void InferenceWorker::set_prompt(const std::string& prompt)
{
    std::lock_guard<std::mutex> lock(m_prompt_mutex);
    if (m_prompt != prompt)
    {
        m_prompt = prompt;
        m_prompt_dirty = true;
        DBG("InferenceWorker: prompt changed to '" + juceStringFromUtf8View(prompt) + "'");
    }
}

StageTiming InferenceWorker::last_timing() const
{
    std::lock_guard<std::mutex> lock(m_worker_state_mutex);
    return m_last_timing;
}

InferenceSnapshot InferenceWorker::last_snapshot() const
{
    std::lock_guard<std::mutex> lock(m_worker_state_mutex);
    return m_last_snapshot;
}

WhaleControlsPreview InferenceWorker::last_whale_controls_preview() const
{
    std::lock_guard<std::mutex> lock(m_worker_state_mutex);
    return m_last_whale_controls;
}

juce::String InferenceWorker::inference_phase_display() const
{
    const int k = m_inference_phase_kind.load(std::memory_order_relaxed);
    if (k == 0)
        return "[idle]";
    if (k == 1)
        return "[enc]";
    if (k == 2)
    {
        const int s = m_inference_dit_step.load(std::memory_order_relaxed);
        return "[dit-" + juce::String(s) + "]";
    }
    if (k == 3)
        return "[dec]";
    return "[idle]";
}

void InferenceWorker::set_pipeline_verbose(bool verbose)
{
    m_pipeline_verbose = verbose;
    if (m_pipeline != nullptr)
        m_pipeline->set_verbose(verbose);
    if (m_whale_pipeline != nullptr)
        m_whale_pipeline->set_verbose(verbose);
    if (m_saos_pipeline != nullptr)
        m_saos_pipeline->set_verbose(verbose);
    if (m_enc_dec_pipeline != nullptr)
        m_enc_dec_pipeline->set_verbose(verbose);
}

void InferenceWorker::clear_whale_block_ar_carry_state()
{
    m_whale_inpaint_carry.clear();
    m_saos_blocks_generated = 0;
}

namespace {

bool env_whale_warmup_enabled()
{
    const char* e = std::getenv("SAO_WHALE_WARMUP");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
}

int whale_warmup_steps_from_env_or_scheduler(int scheduler_steps)
{
    if (const char* es = std::getenv("SAO_WHALE_WARMUP_STEPS");
        es != nullptr && es[0] != '\0')
    {
        const int parsed = std::atoi(es);
        if (parsed > 0)
            return juce::jlimit(1, 512, parsed);
    }
    return juce::jlimit(1, 512, scheduler_steps);
}

int whale_warmup_iters_from_env()
{
    // Default 6 matches the CLI's autoregressive block count (gen_latent_target / block_latent
    // = 255/47 ~= 6), so carry stabilises into music-like latents before the user hears
    // anything.
    constexpr int kDefaultIters = 6;
    if (const char* ei = std::getenv("SAO_WHALE_WARMUP_ITERS");
        ei != nullptr && ei[0] != '\0')
    {
        const int parsed = std::atoi(ei);
        if (parsed > 0)
            return juce::jlimit(1, 32, parsed);
    }
    return kDefaultIters;
}

} // namespace

void InferenceWorker::whale_ort_warmup_if_enabled()
{
    if (m_whale_pipeline == nullptr || !m_whale_mode)
        return;
    if (!env_whale_warmup_enabled())
    {
        streamgen_log("InferenceWorker: whale ORT warm-up skipped (default off; set SAO_WHALE_WARMUP=1 to enable)");
        return;
    }

    const int W = m_config.latent_length;
    const int ds = m_config.downsampling_ratio;
    if (W <= 0 || ds <= 0)
        return;

    const int warmup_steps = whale_warmup_steps_from_env_or_scheduler(
        m_processor.scheduler().steps.load(std::memory_order_relaxed));
    const int warmup_iters = whale_warmup_iters_from_env();
    const uint32_t seed = m_processor.scheduler().whale_inference_seed.load(std::memory_order_relaxed);

    streamgen_log("InferenceWorker: whale ORT warm-up begin steps=" + juce::String(warmup_steps)
        + " iters=" + juce::String(warmup_iters)
        + " seed=" + juce::String(static_cast<juce::int64>(seed)));

    m_processor.scheduler().status.worker_busy.store(true, std::memory_order_relaxed);

    // E3 experiment: populate m_whale_inpaint_carry with real block-AR carry before any user
    // jobs run. Previously the warm-up used a discard buffer, which primed ORT but left the
    // first audible job on the cold-start silence-bootstrap branch in generate_single_block
    // (see WhalePipeline.cpp ~607-676). We now start from an empty carry and feed the output
    // of each warm-up iteration back in, so by the time the user clicks Enable the carry
    // already reflects music-like latents, matching the CLI's autoregressive flow.
    m_whale_inpaint_carry.clear();

    const auto t0 = std::chrono::steady_clock::now();
    try
    {
        update_tokenization();

        std::vector<float> rms_block(static_cast<size_t>(W), m_config.rms_pass_through_min);
        std::vector<float> cqt_block(static_cast<size_t>(128 * W), m_config.cqt_pass_through_min);

        const int block_latent = kWhaleBlockAudioSamples / ds;
        const int64_t novel_samples = static_cast<int64_t>(block_latent) * static_cast<int64_t>(ds);
        constexpr float kWhaleCfgScale = 1.0f;

        bool all_ok = true;
        for (int iter = 0; iter < warmup_iters; ++iter)
        {
            const std::vector<float>* carry_in =
                m_whale_inpaint_carry.empty() ? nullptr : &m_whale_inpaint_carry;

            const auto ti = std::chrono::steady_clock::now();
            auto output = m_whale_pipeline->generate_single_block(
                m_input_ids,
                m_attention_mask,
                rms_block,
                cqt_block,
                seed,
                warmup_steps,
                kWhaleCfgScale,
                carry_in,
                &m_whale_inpaint_carry,
                {},
                -1);

            const int64_t num_out = static_cast<int64_t>(output.size() / 2);
            const double iter_ms = steady_delta_ms(ti, std::chrono::steady_clock::now());

            if (output.empty() || num_out < novel_samples)
            {
                all_ok = false;
                streamgen_log(
                    "InferenceWorker: whale warm-up iter=" + juce::String(iter)
                        + " short/empty output n=" + juce::String(static_cast<int>(num_out))
                        + " expected>=" + juce::String(static_cast<juce::int64>(novel_samples))
                        + " iter_ms=" + juce::String(iter_ms, 1));
                m_whale_inpaint_carry.clear();
                break;
            }

            streamgen_log(
                "InferenceWorker: whale warm-up iter=" + juce::String(iter)
                    + " OK iter_ms=" + juce::String(iter_ms, 1)
                    + " carry_n=" + juce::String(static_cast<juce::int64>(m_whale_inpaint_carry.size())));
        }

        const double wall_ms = steady_delta_ms(t0, std::chrono::steady_clock::now());
        streamgen_log(
            juce::String(all_ok
                ? "InferenceWorker: whale warm-up OK (carry populated) wall_ms="
                : "InferenceWorker: whale warm-up finished with issues wall_ms=")
                + juce::String(wall_ms, 1)
                + " vae_dec_ms=" + juce::String(m_whale_pipeline->timing().vae_decode_ms, 1)
                + " dit_ms=" + juce::String(m_whale_pipeline->timing().sampling_total_ms, 1)
                + " carry_n=" + juce::String(static_cast<juce::int64>(m_whale_inpaint_carry.size())));
    }
    catch (const std::exception& e)
    {
        streamgen_log(
            "InferenceWorker: whale ORT warm-up exception: " + juceStringFromUtf8CharPtr(e.what()));
    }
    catch (...)
    {
        streamgen_log("InferenceWorker: whale ORT warm-up unknown exception");
    }

    m_processor.scheduler().status.worker_busy.store(false, std::memory_order_relaxed);
}

void InferenceWorker::run()
{
    DBG("InferenceWorker: thread started");
    streamgen_log("InferenceWorker::run thread started");

    whale_ort_warmup_if_enabled();

    int idle_spins = 0;
    while (!threadShouldExit())
    {
        GenerationJob job;
        bool have_job = m_processor.scheduler().pop_job(job);

        if (!have_job)
        {
            ++idle_spins;
            if (idle_spins <= 10 || idle_spins % 500 == 0)
                streamgen_log("InferenceWorker: idle (no job) spin=" + juce::String(idle_spins)
                    + " abs_pos=" + juce::String(m_processor.scheduler().absolute_sample_pos()));
            sleep(10);
            continue;
        }

        idle_spins = 0;
        m_processor.scheduler().status.worker_busy.store(true, std::memory_order_relaxed);
        m_processor.scheduler().status.last_job_id.store(job.job_id, std::memory_order_relaxed);

        try
        {
            process_job(job);
            m_processor.scheduler().status.generation_count.fetch_add(1, std::memory_order_relaxed);
        }
        catch (const std::exception& e)
        {
            streamgen_log("InferenceWorker::process_job std::exception: " + juceStringFromUtf8CharPtr(e.what()));
            {
                std::lock_guard<std::mutex> lock(m_worker_state_mutex);
                m_last_snapshot.last_worker_error = truncate_exception_message(e.what());
            }
        }
        catch (...)
        {
            streamgen_log("InferenceWorker::process_job unknown exception");
            {
                std::lock_guard<std::mutex> lock(m_worker_state_mutex);
                m_last_snapshot.last_worker_error = "unknown exception";
            }
        }

        m_processor.scheduler().status.worker_busy.store(false, std::memory_order_relaxed);
    }

    DBG("InferenceWorker: thread exiting");
    streamgen_log("InferenceWorker::run thread exiting");
}

void InferenceWorker::process_whale_job(const GenerationJob& job)
{
    DBG("InferenceWorker: whale job #" + juce::String(job.job_id));
    streamgen_log("InferenceWorker::process_whale_job START id=" + juce::String(job.job_id));
    if (sao::debug_whale_env_enabled())
    {
        streamgen_log(
            "InferenceWorker: TIMING panel stays at 0 until generate() finishes; CPU DiT can take minutes per job");
    }

    const auto t_start = std::chrono::steady_clock::now();

    const double queue_age_ms = (job.enqueue_time.time_since_epoch().count() != 0)
        ? steady_delta_ms(job.enqueue_time, t_start)
        : 0.0;

    const auto t_tok = std::chrono::steady_clock::now();
    update_tokenization();
    const double prep_tokenize_ms = steady_delta_ms(t_tok, std::chrono::steady_clock::now());

    m_inference_phase_kind.store(2, std::memory_order_relaxed);
    m_inference_dit_step.store(0, std::memory_order_relaxed);

    const auto t_snap = std::chrono::steady_clock::now();
    std::vector<float> live_mono_window;
    m_processor.snapshot_streamgen_mono_whale_window(job.keep_end_sample, live_mono_window);
    const double prep_snapshot_ms = steady_delta_ms(t_snap, std::chrono::steady_clock::now());

    if (live_mono_window.empty())
    {
        streamgen_log("InferenceWorker::process_whale_job live mono snapshot empty");
        m_inference_phase_kind.store(0, std::memory_order_relaxed);
        m_inference_dit_step.store(0, std::memory_order_relaxed);
        return;
    }

    const auto t_lc = std::chrono::steady_clock::now();
    std::vector<float> live_rms;
    std::vector<float> live_cqt;
    sao::WhaleLiveControls::Diagnostics controls_diag{};
    if (m_whale_live_controls != nullptr)
    {
        sao::ZenonPipelineConfig live_cfg = m_config;
        live_cfg.cqt_top_k = job.midi_cqt_augment ? 2 : job.cqt_top_k;
        m_whale_live_controls->compute(live_mono_window, live_cfg, live_rms, live_cqt, &controls_diag);
    }
    else
    {
        streamgen_log("InferenceWorker::process_whale_job missing WhaleLiveControls instance");
    }
    const double prep_live_controls_ms = steady_delta_ms(t_lc, std::chrono::steady_clock::now());
    if (static_cast<int>(live_rms.size()) != m_config.latent_length
        || static_cast<int>(live_cqt.size()) != 128 * m_config.latent_length)
    {
        streamgen_log(
            "InferenceWorker::process_whale_job live controls shape mismatch "
            "rms=" + juce::String(static_cast<int>(live_rms.size()))
            + " cqt=" + juce::String(static_cast<int>(live_cqt.size()))
            + " expected_rms=" + juce::String(m_config.latent_length)
            + " expected_cqt=" + juce::String(128 * m_config.latent_length));
        m_inference_phase_kind.store(0, std::memory_order_relaxed);
        m_inference_dit_step.store(0, std::memory_order_relaxed);
        return;
    }
    {
        const char* cqt_src = controls_diag.used_cqt_onnx ? "onnx"
            : controls_diag.used_cqt_native ? "native_librosa" : "cpu_kiss";
        streamgen_log(
            "Whale live controls job=" + juce::String(job.job_id)
            + " rms_src=" + juce::String(controls_diag.used_rms_onnx ? "onnx" : "cpu")
            + " cqt_src=" + juce::String(cqt_src)
            + " rms_ms=" + juce::String(controls_diag.rms_compute_ms, 2)
            + " cqt_ms=" + juce::String(controls_diag.cqt_compute_ms, 2)
            + " samples=" + juce::String(controls_diag.input_samples)
            + " midi_cqt=" + juce::String(job.midi_cqt_augment ? "on" : "off"));
    }

    if (job.midi_cqt_augment)
    {
        std::array<bool, 128> held{};
        m_processor.midi_note_state().snapshot(held);
        sao::augment_cqt_with_midi(live_cqt, held, m_config.latent_length, 8);
    }

    const int ds = m_config.downsampling_ratio;
    const int block_latent = kWhaleBlockAudioSamples / ds;
    const int Wlat = m_config.latent_length;
    if (Wlat <= block_latent || kWhaleBlockAudioSamples != block_latent * ds)
    {
        streamgen_log("InferenceWorker::process_whale_job invalid latent layout for hop slice");
        m_inference_phase_kind.store(0, std::memory_order_relaxed);
        m_inference_dit_step.store(0, std::memory_order_relaxed);
        return;
    }
    const int64_t novel_samples = static_cast<int64_t>(block_latent) * static_cast<int64_t>(ds);
    const std::vector<float>* carry_in = m_whale_inpaint_carry.empty() ? nullptr : &m_whale_inpaint_carry;

    std::string tensor_dump_dir;
    {
        const char* td = std::getenv("STREAMGEN_DUMP_TENSOR_DIR");
        if (td != nullptr && td[0] != '\0')
            tensor_dump_dir = td;
    }

    if (!tensor_dump_dir.empty() && !live_mono_window.empty())
    {
        try {
            std::filesystem::create_directories(tensor_dump_dir);
            std::ostringstream pf;
            pf << tensor_dump_dir << "/job_" << std::setw(5) << std::setfill('0')
               << static_cast<int>(job.job_id);
            const std::string base = pf.str();
            cnpy::npy_save(base + "_live_mono_window.npy", live_mono_window.data(),
                {static_cast<size_t>(live_mono_window.size())}, "w");
            streamgen_log("Tensor dump: wrote " + juce::String::fromUTF8(base.c_str()) + "_live_mono_window.npy");
        } catch (const std::exception& e) {
            streamgen_log("Tensor dump: live_mono_window save failed: " + juceStringFromUtf8CharPtr(e.what()));
        }
    }

    // --- Apply median filter to RMS/CQT controls (matches Python eval PassThroughConditioner) ---
    sao::median_filter_1d(live_rms, m_config.latent_length, 1, job.median_filter_size);
    sao::median_filter_1d(live_cqt, m_config.latent_length, 128, job.median_filter_size);

    // --- Detect RMS clipping (frames that would normalize to 0.0 or 1.0) ---
    {
        constexpr float eps = 1e-6f;
        int clip_count = 0;
        for (int t = 0; t < m_config.latent_length; ++t)
        {
            const float v = live_rms[static_cast<size_t>(t)];
            if (v <= m_config.rms_pass_through_min + eps ||
                v >= m_config.rms_pass_through_max - eps)
                ++clip_count;
        }
        rms_clipping_frame_count.store(clip_count, std::memory_order_relaxed);
    }

    const auto t_gen_begin = std::chrono::steady_clock::now();
    const double prep_ms = steady_delta_ms(t_start, t_gen_begin);

    constexpr float kWhaleCfgScale = 1.0f;
    auto output = m_whale_pipeline->generate_single_block(
        m_input_ids,
        m_attention_mask,
        live_rms,
        live_cqt,
        static_cast<uint32_t>(job.job_id),
        job.steps,
        kWhaleCfgScale,
        carry_in,
        &m_whale_inpaint_carry,
        tensor_dump_dir,
        static_cast<int>(job.job_id));

    const auto t_gen_end = std::chrono::steady_clock::now();

    const int64_t num_out = static_cast<int64_t>(output.size() / 2);
    if (output.empty() || num_out < novel_samples)
    {
        streamgen_log(
            "InferenceWorker::process_whale_job empty or short output; clearing whale carry n=" + juce::String(static_cast<int>(num_out)));
        m_whale_inpaint_carry.clear();
        m_inference_phase_kind.store(0, std::memory_order_relaxed);
        m_inference_dit_step.store(0, std::memory_order_relaxed);
        return;
    }

    dump_whale_job_wav_if_env(output, job.job_id, m_config.sample_rate);

    if (!m_parity_novel_wav_out.getFullPathName().isEmpty())
        m_parity_novel_concat_stereo.insert(
            m_parity_novel_concat_stereo.end(), output.begin(), output.end());

    constexpr int kWhaleXfade = 0;
    const auto t_write = std::chrono::steady_clock::now();
    m_processor.write_output(output, job.output_start_sample(), novel_samples, kWhaleXfade);
    const double write_output_ms = steady_delta_ms(t_write, std::chrono::steady_clock::now());

    const auto t_wall_end = std::chrono::steady_clock::now();
    const double post_ms = steady_delta_ms(t_gen_end, t_wall_end);
    const double total_ms = steady_delta_ms(t_start, t_wall_end);

    if (m_timeline != nullptr)
        m_timeline->record_completed(job.job_id, job, total_ms, novel_samples);

    const auto& wt = m_whale_pipeline->timing();
    StageTiming timing_snapshot{};
    {
        std::lock_guard<std::mutex> lock(m_worker_state_mutex);
        m_last_timing.vae_encode_ms = 0.0;
        m_last_timing.t5_encode_ms = wt.t5_encode_ms;
        m_last_timing.conditioning_ms = wt.conditioning_ms;
        m_last_timing.conditioning_number_embed_ms = wt.conditioning_number_embed_ms;
        m_last_timing.conditioning_assemble_ms = wt.conditioning_assemble_ms;
        m_last_timing.sampling_total_ms = wt.sampling_total_ms;
        m_last_timing.vae_decode_ms = wt.vae_decode_ms;
        m_last_timing.pipeline_control_prep_ms = wt.pipeline_control_prep_ms;
        m_last_timing.pipeline_whale_rms_build_ms = wt.pipeline_whale_rms_build_ms;
        m_last_timing.pipeline_whale_cqt_build_ms = wt.pipeline_whale_cqt_build_ms;
        m_last_timing.pipeline_inpaint_bootstrap_ms = wt.pipeline_inpaint_bootstrap_ms;
        m_last_timing.pipeline_block_bookkeep_ms = wt.pipeline_block_bookkeep_ms;
        m_last_timing.pipeline_latent_pack_ms = wt.pipeline_latent_pack_ms;
        m_last_timing.pipeline_zenon_noise_ms = wt.pipeline_zenon_noise_ms;
        m_last_timing.pipeline_report_total_ms = wt.total_ms;
        m_last_timing.prep_ms = prep_ms;
        m_last_timing.prep_whale_rms_ms = controls_diag.rms_compute_ms;
        m_last_timing.prep_whale_cqt_ms = controls_diag.cqt_compute_ms;
        m_last_timing.prep_tokenize_ms = prep_tokenize_ms;
        m_last_timing.prep_snapshot_ms = prep_snapshot_ms;
        m_last_timing.prep_live_controls_ms = prep_live_controls_ms;
        m_last_timing.post_ms = post_ms;
        m_last_timing.write_output_ms = write_output_ms;
        m_last_timing.pipeline_bucket_residual_ms = pipeline_bucket_residual(wt);
        m_last_timing.queue_age_ms = queue_age_ms;
        m_last_timing.total_ms = total_ms;
        m_last_timing.steps = job.steps;

        m_last_snapshot.timing = {};
        m_last_snapshot.diagnostics = {};
        m_last_snapshot.job = job;
        m_last_snapshot.t5_sequence_length = m_input_ids.size();
        m_last_snapshot.t5_attention_nonzero_positions = 0;
        for (int64_t m : m_attention_mask)
        {
            if (m != 0)
                ++m_last_snapshot.t5_attention_nonzero_positions;
        }
        m_last_snapshot.wall_clock_ms = total_ms;
        m_last_snapshot.last_worker_error.clear();
        if (m_controls_inspect_enabled.load(std::memory_order_relaxed))
        {
            m_last_whale_controls.job_id = job.job_id;
            m_last_whale_controls.rms = pass_through_normalize_copy(
                live_rms, m_config.rms_pass_through_min, m_config.rms_pass_through_max);
            m_last_whale_controls.cqt = pass_through_normalize_copy(
                live_cqt, m_config.cqt_pass_through_min, m_config.cqt_pass_through_max);
            m_last_whale_controls.used_rms_onnx = controls_diag.used_rms_onnx;
            m_last_whale_controls.used_cqt_onnx = controls_diag.used_cqt_onnx;
            m_last_whale_controls.rms_compute_ms = controls_diag.rms_compute_ms;
            m_last_whale_controls.cqt_compute_ms = controls_diag.cqt_compute_ms;
            m_last_whale_controls.midi_cqt_augment = job.midi_cqt_augment;
            if (job.midi_cqt_augment)
                m_processor.midi_note_state().snapshot(m_last_whale_controls.midi_held_notes);
            else
                m_last_whale_controls.midi_held_notes = {};
        }
        timing_snapshot = m_last_timing;
    }

    log_full_stage_timing("whale", job.job_id, timing_snapshot);

    {
        double mono_rms_db = -100.0;
        if (!live_mono_window.empty())
        {
            double sq = 0.0;
            for (float v : live_mono_window) sq += static_cast<double>(v) * static_cast<double>(v);
            double rms = std::sqrt(sq / static_cast<double>(live_mono_window.size()));
            mono_rms_db = rms > 1e-10 ? 20.0 * std::log10(rms) : -100.0;
        }
        streamgen_log(juce::String::formatted(
            "WHALE_JOB_SUMMARY id=%lld keep_end=%lld mono_rms=%.1fdB ctrl_src=%s out_start=%lld delay=%lld carry=%s(%d elems) wall=%.1fms",
            static_cast<long long>(job.job_id),
            static_cast<long long>(job.keep_end_sample),
            mono_rms_db,
            controls_diag.used_cqt_native ? "native" : (controls_diag.used_cqt_onnx ? "onnx" : "cpu"),
            static_cast<long long>(job.output_start_sample()),
            static_cast<long long>(job.output_delay_samples),
            m_whale_inpaint_carry.empty() ? "none" : "warm",
            static_cast<int>(m_whale_inpaint_carry.size()),
            total_ms));
    }

    m_processor.scheduler().status.last_latency_ms.store(total_ms, std::memory_order_relaxed);
    m_inference_phase_kind.store(0, std::memory_order_relaxed);
    m_inference_dit_step.store(0, std::memory_order_relaxed);

    DBG("InferenceWorker: whale job #" + juce::String(job.job_id)
        + " wall=" + juce::String(total_ms, 1) + "ms"
        + " prep=" + juce::String(prep_ms, 1)
        + " post=" + juce::String(post_ms, 1)
        + " t5=" + juce::String(wt.t5_encode_ms, 1)
        + " cond=" + juce::String(wt.conditioning_ms, 1)
        + " dit=" + juce::String(wt.sampling_total_ms, 1)
        + " vae_dec=" + juce::String(wt.vae_decode_ms, 1)
        + " pipe_rpt=" + juce::String(wt.total_ms, 1)
        + " gap=" + juce::String(pipeline_bucket_residual(wt), 1));
}

void InferenceWorker::process_enc_dec_job(const GenerationJob& job)
{
    DBG("InferenceWorker: enc-dec job #" + juce::String(job.job_id));
    streamgen_log("InferenceWorker::process_enc_dec_job START id=" + juce::String(job.job_id));

    const auto t_start = std::chrono::steady_clock::now();

    const double queue_age_ms = (job.enqueue_time.time_since_epoch().count() != 0)
        ? steady_delta_ms(job.enqueue_time, t_start)
        : 0.0;

    const auto t_tok = std::chrono::steady_clock::now();
    update_tokenization();
    const double prep_tokenize_ms = steady_delta_ms(t_tok, std::chrono::steady_clock::now());

    m_inference_phase_kind.store(2, std::memory_order_relaxed);
    m_inference_dit_step.store(0, std::memory_order_relaxed);

    const auto t_snap = std::chrono::steady_clock::now();
    std::vector<float> live_mono_window;
    m_processor.snapshot_streamgen_mono_whale_window(job.keep_end_sample, live_mono_window);
    const double prep_snapshot_ms = steady_delta_ms(t_snap, std::chrono::steady_clock::now());

    if (live_mono_window.empty())
    {
        streamgen_log("InferenceWorker::process_enc_dec_job live mono snapshot empty");
        m_inference_phase_kind.store(0, std::memory_order_relaxed);
        m_inference_dit_step.store(0, std::memory_order_relaxed);
        return;
    }

    const auto t_lc = std::chrono::steady_clock::now();
    std::vector<float> live_rms;
    std::vector<float> live_cqt;
    sao::WhaleLiveControls::Diagnostics controls_diag{};
    if (m_whale_live_controls != nullptr)
    {
        sao::ZenonPipelineConfig live_cfg = m_config;
        live_cfg.cqt_top_k = job.midi_cqt_augment ? 2 : job.cqt_top_k;
        m_whale_live_controls->compute(live_mono_window, live_cfg, live_rms, live_cqt, &controls_diag);
    }
    else
    {
        streamgen_log("InferenceWorker::process_enc_dec_job missing WhaleLiveControls instance");
    }
    const double prep_live_controls_ms = steady_delta_ms(t_lc, std::chrono::steady_clock::now());
    if (static_cast<int>(live_rms.size()) != m_config.latent_length
        || static_cast<int>(live_cqt.size()) != 128 * m_config.latent_length)
    {
        streamgen_log(
            "InferenceWorker::process_enc_dec_job live controls shape mismatch "
            "rms=" + juce::String(static_cast<int>(live_rms.size()))
            + " cqt=" + juce::String(static_cast<int>(live_cqt.size()))
            + " expected_rms=" + juce::String(m_config.latent_length)
            + " expected_cqt=" + juce::String(128 * m_config.latent_length));
        m_inference_phase_kind.store(0, std::memory_order_relaxed);
        m_inference_dit_step.store(0, std::memory_order_relaxed);
        return;
    }

    if (job.midi_cqt_augment)
    {
        std::array<bool, 128> held{};
        m_processor.midi_note_state().snapshot(held);
        sao::augment_cqt_with_midi(live_cqt, held, m_config.latent_length, 8);
    }

    const int block_latent = m_enc_dec_pipeline->block_latents();
    const int ds = m_config.downsampling_ratio;
    const int64_t novel_samples = static_cast<int64_t>(block_latent) * static_cast<int64_t>(ds);
    const std::vector<float>* carry_in = m_whale_inpaint_carry.empty() ? nullptr : &m_whale_inpaint_carry;

    std::string tensor_dump_dir;
    {
        const char* td = std::getenv("STREAMGEN_DUMP_TENSOR_DIR");
        if (td != nullptr && td[0] != '\0')
            tensor_dump_dir = td;
    }

    sao::median_filter_1d(live_rms, m_config.latent_length, 1, job.median_filter_size);
    sao::median_filter_1d(live_cqt, m_config.latent_length, 128, job.median_filter_size);

    {
        constexpr float eps = 1e-6f;
        int clip_count = 0;
        for (int t = 0; t < m_config.latent_length; ++t)
        {
            const float v = live_rms[static_cast<size_t>(t)];
            if (v <= m_config.rms_pass_through_min + eps ||
                v >= m_config.rms_pass_through_max - eps)
                ++clip_count;
        }
        rms_clipping_frame_count.store(clip_count, std::memory_order_relaxed);
    }

    const auto t_gen_begin = std::chrono::steady_clock::now();
    const double prep_ms = steady_delta_ms(t_start, t_gen_begin);

    constexpr float kEncDecCfgScale = 1.0f;
    auto output = m_enc_dec_pipeline->generate_single_block(
        m_input_ids,
        m_attention_mask,
        live_rms,
        live_cqt,
        static_cast<uint32_t>(job.job_id),
        job.steps,
        kEncDecCfgScale,
        carry_in,
        &m_whale_inpaint_carry,
        tensor_dump_dir,
        static_cast<int>(job.job_id));

    const auto t_gen_end = std::chrono::steady_clock::now();

    const int64_t num_out = static_cast<int64_t>(output.size() / 2);
    if (output.empty() || num_out < novel_samples)
    {
        streamgen_log(
            "InferenceWorker::process_enc_dec_job empty or short output; clearing carry n=" + juce::String(static_cast<int>(num_out)));
        m_whale_inpaint_carry.clear();
        m_inference_phase_kind.store(0, std::memory_order_relaxed);
        m_inference_dit_step.store(0, std::memory_order_relaxed);
        return;
    }

    dump_whale_job_wav_if_env(output, job.job_id, m_config.sample_rate);

    if (!m_parity_novel_wav_out.getFullPathName().isEmpty())
        m_parity_novel_concat_stereo.insert(
            m_parity_novel_concat_stereo.end(), output.begin(), output.end());

    constexpr int kEncDecXfade = 0;
    const auto t_write = std::chrono::steady_clock::now();
    m_processor.write_output(output, job.output_start_sample(), novel_samples, kEncDecXfade);
    const double write_output_ms = steady_delta_ms(t_write, std::chrono::steady_clock::now());

    const auto t_wall_end = std::chrono::steady_clock::now();
    const double post_ms = steady_delta_ms(t_gen_end, t_wall_end);
    const double total_ms = steady_delta_ms(t_start, t_wall_end);

    if (m_timeline != nullptr)
        m_timeline->record_completed(job.job_id, job, total_ms, novel_samples);

    const auto& wt = m_enc_dec_pipeline->timing();
    StageTiming timing_snapshot{};
    {
        std::lock_guard<std::mutex> lock(m_worker_state_mutex);
        m_last_timing.vae_encode_ms = 0.0;
        m_last_timing.t5_encode_ms = wt.t5_encode_ms;
        m_last_timing.conditioning_ms = wt.conditioning_ms;
        m_last_timing.conditioning_number_embed_ms = wt.conditioning_number_embed_ms;
        m_last_timing.conditioning_assemble_ms = wt.conditioning_assemble_ms;
        m_last_timing.sampling_total_ms = wt.sampling_total_ms;
        m_last_timing.vae_decode_ms = wt.vae_decode_ms;
        m_last_timing.pipeline_control_prep_ms = wt.pipeline_control_prep_ms;
        m_last_timing.pipeline_whale_rms_build_ms = wt.pipeline_whale_rms_build_ms;
        m_last_timing.pipeline_whale_cqt_build_ms = wt.pipeline_whale_cqt_build_ms;
        m_last_timing.pipeline_inpaint_bootstrap_ms = wt.pipeline_inpaint_bootstrap_ms;
        m_last_timing.pipeline_block_bookkeep_ms = wt.pipeline_block_bookkeep_ms;
        m_last_timing.pipeline_latent_pack_ms = wt.pipeline_latent_pack_ms;
        m_last_timing.pipeline_zenon_noise_ms = wt.pipeline_zenon_noise_ms;
        m_last_timing.pipeline_report_total_ms = wt.total_ms;
        m_last_timing.prep_ms = prep_ms;
        m_last_timing.prep_whale_rms_ms = controls_diag.rms_compute_ms;
        m_last_timing.prep_whale_cqt_ms = controls_diag.cqt_compute_ms;
        m_last_timing.prep_tokenize_ms = prep_tokenize_ms;
        m_last_timing.prep_snapshot_ms = prep_snapshot_ms;
        m_last_timing.prep_live_controls_ms = prep_live_controls_ms;
        m_last_timing.post_ms = post_ms;
        m_last_timing.write_output_ms = write_output_ms;
        m_last_timing.pipeline_bucket_residual_ms = pipeline_bucket_residual(wt);
        m_last_timing.queue_age_ms = queue_age_ms;
        m_last_timing.total_ms = total_ms;
        m_last_timing.steps = job.steps;

        m_last_snapshot.timing = {};
        m_last_snapshot.diagnostics = {};
        m_last_snapshot.job = job;
        m_last_snapshot.t5_sequence_length = m_input_ids.size();
        m_last_snapshot.t5_attention_nonzero_positions = 0;
        for (int64_t m : m_attention_mask)
        {
            if (m != 0)
                ++m_last_snapshot.t5_attention_nonzero_positions;
        }
        m_last_snapshot.wall_clock_ms = total_ms;
        m_last_snapshot.last_worker_error.clear();
        if (m_controls_inspect_enabled.load(std::memory_order_relaxed))
        {
            m_last_whale_controls.job_id = job.job_id;
            m_last_whale_controls.rms = pass_through_normalize_copy(
                live_rms, m_config.rms_pass_through_min, m_config.rms_pass_through_max);
            m_last_whale_controls.cqt = pass_through_normalize_copy(
                live_cqt, m_config.cqt_pass_through_min, m_config.cqt_pass_through_max);
            m_last_whale_controls.used_rms_onnx = controls_diag.used_rms_onnx;
            m_last_whale_controls.used_cqt_onnx = controls_diag.used_cqt_onnx;
            m_last_whale_controls.rms_compute_ms = controls_diag.rms_compute_ms;
            m_last_whale_controls.cqt_compute_ms = controls_diag.cqt_compute_ms;
            m_last_whale_controls.midi_cqt_augment = job.midi_cqt_augment;
            if (job.midi_cqt_augment)
                m_processor.midi_note_state().snapshot(m_last_whale_controls.midi_held_notes);
            else
                m_last_whale_controls.midi_held_notes = {};
        }
        timing_snapshot = m_last_timing;
    }

    log_full_stage_timing("enc_dec", job.job_id, timing_snapshot);

    m_processor.scheduler().status.last_latency_ms.store(total_ms, std::memory_order_relaxed);
    m_inference_phase_kind.store(0, std::memory_order_relaxed);
    m_inference_dit_step.store(0, std::memory_order_relaxed);

    DBG("InferenceWorker: enc-dec job #" + juce::String(job.job_id)
        + " wall=" + juce::String(total_ms, 1) + "ms"
        + " prep=" + juce::String(prep_ms, 1)
        + " post=" + juce::String(post_ms, 1)
        + " t5=" + juce::String(wt.t5_encode_ms, 1)
        + " cond=" + juce::String(wt.conditioning_ms, 1)
        + " dit=" + juce::String(wt.sampling_total_ms, 1)
        + " vae_dec=" + juce::String(wt.vae_decode_ms, 1)
        + " pipe_rpt=" + juce::String(wt.total_ms, 1)
        + " gap=" + juce::String(pipeline_bucket_residual(wt), 1));
}

void InferenceWorker::process_saos_job(const GenerationJob& job)
{
    DBG("InferenceWorker: SAOS job #" + juce::String(job.job_id));
    streamgen_log("InferenceWorker::process_saos_job START id=" + juce::String(job.job_id));

    const auto t_start = std::chrono::steady_clock::now();

    const double queue_age_ms = (job.enqueue_time.time_since_epoch().count() != 0)
        ? steady_delta_ms(job.enqueue_time, t_start) : 0.0;

    const auto t_tok = std::chrono::steady_clock::now();
    update_tokenization();
    const double prep_tokenize_ms = steady_delta_ms(t_tok, std::chrono::steady_clock::now());

    m_inference_phase_kind.store(2, std::memory_order_relaxed);
    m_inference_dit_step.store(0, std::memory_order_relaxed);

    // Snapshot live audio (mono @ model sample rate)
    const auto t_snap = std::chrono::steady_clock::now();
    std::vector<float> live_mono_window;
    m_processor.snapshot_streamgen_mono_whale_window(job.keep_end_sample, live_mono_window);
    const double prep_snapshot_ms = steady_delta_ms(t_snap, std::chrono::steady_clock::now());

    if (live_mono_window.empty())
    {
        streamgen_log("InferenceWorker::process_saos_job live mono snapshot empty");
        m_inference_phase_kind.store(0, std::memory_order_relaxed);
        m_inference_dit_step.store(0, std::memory_order_relaxed);
        return;
    }

    // Compute live RMS + CQT controls from audio
    const auto t_lc = std::chrono::steady_clock::now();
    std::vector<float> live_rms;
    std::vector<float> live_cqt;
    sao::WhaleLiveControls::Diagnostics controls_diag{};
    if (m_whale_live_controls != nullptr)
    {
        sao::ZenonPipelineConfig live_cfg = m_config;
        live_cfg.cqt_top_k = job.midi_cqt_augment ? 2 : job.cqt_top_k;
        m_whale_live_controls->compute(live_mono_window, live_cfg, live_rms, live_cqt, &controls_diag);
    }
    else
        streamgen_log("InferenceWorker::process_saos_job missing WhaleLiveControls instance");
    const double prep_live_controls_ms = steady_delta_ms(t_lc, std::chrono::steady_clock::now());

    if (static_cast<int>(live_rms.size()) != m_config.latent_length
        || static_cast<int>(live_cqt.size()) != 128 * m_config.latent_length)
    {
        streamgen_log(
            "InferenceWorker::process_saos_job controls shape mismatch"
            " rms=" + juce::String(static_cast<int>(live_rms.size()))
            + " cqt=" + juce::String(static_cast<int>(live_cqt.size()))
            + " expected_rms=" + juce::String(m_config.latent_length)
            + " expected_cqt=" + juce::String(128 * m_config.latent_length));
        m_inference_phase_kind.store(0, std::memory_order_relaxed);
        m_inference_dit_step.store(0, std::memory_order_relaxed);
        return;
    }
    {
        const char* cqt_src = controls_diag.used_cqt_onnx ? "onnx"
            : controls_diag.used_cqt_native ? "native_librosa" : "cpu_kiss";
        streamgen_log(
            "SAOS live controls job=" + juce::String(job.job_id)
            + " rms_src=" + juce::String(controls_diag.used_rms_onnx ? "onnx" : "cpu")
            + " cqt_src=" + juce::String(cqt_src)
            + " rms_ms=" + juce::String(controls_diag.rms_compute_ms, 2)
            + " cqt_ms=" + juce::String(controls_diag.cqt_compute_ms, 2)
            + " samples=" + juce::String(controls_diag.input_samples)
            + " midi_cqt=" + juce::String(job.midi_cqt_augment ? "on" : "off"));
    }

    if (job.midi_cqt_augment)
    {
        std::array<bool, 128> held{};
        m_processor.midi_note_state().snapshot(held);
        sao::augment_cqt_with_midi(live_cqt, held, m_config.latent_length, 8);
    }

    const int ds = m_config.downsampling_ratio;
    const int blk = m_config.block_size;
    const int ctx = m_config.context_size;
    const int T = m_config.latent_length;
    const int64_t novel_samples = static_cast<int64_t>(blk) * static_cast<int64_t>(ds);
    const std::vector<float>* carry_in = m_whale_inpaint_carry.empty() ? nullptr : &m_whale_inpaint_carry;

    // --- Phase 2 fix: mask zero-context positions with pass_through_min ---
    // Positions [0 : max(0, ctx - blocks_generated * blk)] have no corresponding
    // generated latents yet (carry is zeros there), so controls should be
    // pass_through_min to match the CLI / training-time silence alignment.
    {
        const int populated = m_saos_blocks_generated * blk;
        const int zero_end = std::max(0, ctx - populated);
        if (zero_end > 0)
        {
            const float rms_min = m_config.rms_pass_through_min;
            const float cqt_min = m_config.cqt_pass_through_min;
            std::fill(live_rms.begin(), live_rms.begin() + zero_end, rms_min);
            for (int c = 0; c < 128; ++c)
                std::fill(live_cqt.begin() + c * T, live_cqt.begin() + c * T + zero_end, cqt_min);
        }
    }

    // --- Diagnostic dump (SAOS_DUMP_CONTROLS env var) ---
    {
        static const std::string dump_dir = []() -> std::string {
            const char* p = std::getenv("SAOS_DUMP_CONTROLS");
            return (p == nullptr) ? std::string{} : std::string{p};
        }();
        if (!dump_dir.empty())
        {
            namespace fs = std::filesystem;
            fs::create_directories(dump_dir);
            const std::string prefix = dump_dir + "/block_" + std::to_string(m_saos_blocks_generated);
            cnpy::npy_save(prefix + "_rms_raw.npy", live_rms.data(),
                           {static_cast<size_t>(T)}, "w");
            cnpy::npy_save(prefix + "_cqt_raw.npy", live_cqt.data(),
                           {128, static_cast<size_t>(T)}, "w");
            if (m_saos_blocks_generated == 0)
                streamgen_log("SAOS_DUMP_CONTROLS: writing to " + juce::String::fromUTF8(dump_dir.c_str()));
        }
    }

    // --- Apply median filter to RMS/CQT controls (matches Python eval PassThroughConditioner) ---
    sao::median_filter_1d(live_rms, T, 1, job.median_filter_size);
    sao::median_filter_1d(live_cqt, T, 128, job.median_filter_size);

    // --- Detect RMS clipping (frames that would normalize to 0.0 or 1.0) ---
    {
        constexpr float eps = 1e-6f;
        int clip_count = 0;
        for (int t = 0; t < T; ++t)
        {
            const float v = live_rms[static_cast<size_t>(t)];
            if (v <= m_config.rms_pass_through_min + eps ||
                v >= m_config.rms_pass_through_max - eps)
                ++clip_count;
        }
        rms_clipping_frame_count.store(clip_count, std::memory_order_relaxed);
    }

    constexpr int k_t5_seq_len = 64;
    const int t5_masked_elems = k_t5_seq_len * m_config.cond_token_dim;
    const bool reuse_t5 = m_have_t5_cache
        && static_cast<int>(m_cached_t5_masked.size()) == t5_masked_elems
        && m_input_ids.size() == m_t5_cache_ids.size()
        && m_attention_mask.size() == m_t5_cache_mask.size()
        && std::equal(m_input_ids.begin(), m_input_ids.end(), m_t5_cache_ids.begin())
        && std::equal(m_attention_mask.begin(), m_attention_mask.end(), m_t5_cache_mask.begin());
    const std::vector<float>* precomputed_t5 = reuse_t5 ? &m_cached_t5_masked : nullptr;

    const auto t_gen_begin = std::chrono::steady_clock::now();
    const double prep_ms = steady_delta_ms(t_start, t_gen_begin);

    auto output = m_saos_pipeline->generate_single_block(
        m_input_ids,
        m_attention_mask,
        live_rms,
        live_cqt,
        static_cast<uint32_t>(job.job_id),
        job.cfg_scale,
        job.input_add_cfg_scale,
        carry_in,
        &m_whale_inpaint_carry,
        precomputed_t5);

    const auto t_gen_end = std::chrono::steady_clock::now();
    const double gen_ms = steady_delta_ms(t_gen_begin, t_gen_end);

    const auto t_t5_cache = std::chrono::steady_clock::now();
    if (!reuse_t5)
    {
        m_cached_t5_masked = m_saos_pipeline->last_masked_t5_embeddings();
        m_t5_cache_ids = m_input_ids;
        m_t5_cache_mask = m_attention_mask;
        m_have_t5_cache = true;
    }
    const double t5_cache_store_ms = steady_delta_ms(t_t5_cache, std::chrono::steady_clock::now());

    const int64_t num_out = static_cast<int64_t>(output.size() / 2);
    if (output.empty() || num_out < novel_samples)
    {
        streamgen_log(
            "InferenceWorker::process_saos_job empty or short output; clearing carry n="
            + juce::String(static_cast<int>(num_out)));
        m_whale_inpaint_carry.clear();
        m_saos_blocks_generated = 0;
        m_inference_phase_kind.store(0, std::memory_order_relaxed);
        m_inference_dit_step.store(0, std::memory_order_relaxed);
        return;
    }

    constexpr int kSaosXfade = 0;
    const auto t_write = std::chrono::steady_clock::now();
    m_processor.write_output(output, job.output_start_sample(), novel_samples, kSaosXfade);
    const double write_output_ms = steady_delta_ms(t_write, std::chrono::steady_clock::now());

    ++m_saos_blocks_generated;

    const auto t_state = std::chrono::steady_clock::now();
    const auto& saos_timings = m_saos_pipeline->last_block_timings();
    {
        std::lock_guard<std::mutex> lock(m_worker_state_mutex);
        m_last_timing = {};
        m_last_timing.t5_encode_ms = saos_timings.t5_ms;
        m_last_timing.conditioning_ms = saos_timings.cond_ms;
        m_last_timing.sampling_total_ms = saos_timings.dit_ms;
        m_last_timing.vae_decode_ms = saos_timings.vae_ms;
        m_last_timing.prep_ms = prep_ms;
        m_last_timing.prep_tokenize_ms = prep_tokenize_ms;
        m_last_timing.prep_snapshot_ms = prep_snapshot_ms;
        m_last_timing.prep_live_controls_ms = prep_live_controls_ms;
        m_last_timing.post_ms = 0.0;
        m_last_timing.write_output_ms = write_output_ms;
        m_last_timing.queue_age_ms = queue_age_ms;
        m_last_timing.total_ms = 0.0;
        m_last_timing.steps = job.steps;

        m_last_snapshot.timing = {};
        m_last_snapshot.diagnostics = {};
        m_last_snapshot.job = job;
        m_last_snapshot.t5_sequence_length = m_input_ids.size();
        m_last_snapshot.t5_attention_nonzero_positions = 0;
        for (int64_t m : m_attention_mask)
            if (m != 0)
                ++m_last_snapshot.t5_attention_nonzero_positions;
        m_last_snapshot.wall_clock_ms = 0.0;
        m_last_snapshot.last_worker_error.clear();

        if (m_controls_inspect_enabled.load(std::memory_order_relaxed))
        {
            m_last_whale_controls.job_id = job.job_id;
            m_last_whale_controls.rms = pass_through_normalize_copy(
                live_rms, m_config.rms_pass_through_min, m_config.rms_pass_through_max);
            m_last_whale_controls.cqt = pass_through_normalize_copy(
                live_cqt, m_config.cqt_pass_through_min, m_config.cqt_pass_through_max);
            m_last_whale_controls.used_rms_onnx = controls_diag.used_rms_onnx;
            m_last_whale_controls.used_cqt_onnx = controls_diag.used_cqt_onnx;
            m_last_whale_controls.rms_compute_ms = controls_diag.rms_compute_ms;
            m_last_whale_controls.cqt_compute_ms = controls_diag.cqt_compute_ms;
            m_last_whale_controls.midi_cqt_augment = job.midi_cqt_augment;
            if (job.midi_cqt_augment)
                m_processor.midi_note_state().snapshot(m_last_whale_controls.midi_held_notes);
            else
                m_last_whale_controls.midi_held_notes = {};
        }
    }
    const double state_lock_ms = steady_delta_ms(t_state, std::chrono::steady_clock::now());

    const auto t_wall_end = std::chrono::steady_clock::now();
    const double post_ms = steady_delta_ms(t_gen_end, t_wall_end);
    const double total_ms = steady_delta_ms(t_start, t_wall_end);

    m_last_timing.post_ms = post_ms;
    m_last_timing.total_ms = total_ms;
    m_last_snapshot.wall_clock_ms = total_ms;

    const int64_t playhead_now = m_processor.scheduler().absolute_sample_pos();
    const int64_t out_start = job.output_start_sample();
    const int64_t out_end = out_start + novel_samples;
    const int64_t headroom = out_end - playhead_now;
    const int rate = m_processor.scheduler().effective_playback_rate_hz();
    const double headroom_ms = rate > 0 ? 1000.0 * static_cast<double>(headroom) / static_cast<double>(rate) : 0.0;
    const int queue_depth = m_processor.scheduler().status.queue_depth.load(std::memory_order_relaxed);

    streamgen_log(juce::String::formatted(
        "SAOS_JOB_SUMMARY id=%lld wall=%.1fms "
        "gen[t5=%.1f cond=%.1f dit=%.1f vae=%.1f carry=%.1f]=%.1fms "
        "prep[tok=%.1f snap=%.1f ctrl=%.1f]=%.1fms "
        "post[t5c=%.1f write=%.1f state=%.1f]=%.1fms "
        "headroom=%.0fms q_age=%.0fms q_depth=%d "
        "carry=%s t5=%s",
        static_cast<long long>(job.job_id),
        total_ms,
        saos_timings.t5_ms, saos_timings.cond_ms, saos_timings.dit_ms,
        saos_timings.vae_ms, saos_timings.carry_ms, gen_ms,
        prep_tokenize_ms, prep_snapshot_ms, prep_live_controls_ms, prep_ms,
        t5_cache_store_ms, write_output_ms, state_lock_ms, post_ms,
        headroom_ms, queue_age_ms, queue_depth,
        m_whale_inpaint_carry.empty() ? "none" : "warm",
        reuse_t5 ? "cached" : "fresh"));

    m_processor.scheduler().status.landing_late.store(headroom < 0, std::memory_order_relaxed);
    if (headroom < 0)
        streamgen_log(juce::String::formatted(
            "SAOS WARNING: output landed BEHIND playhead by %lld samples (%.0fms)",
            static_cast<long long>(-headroom), -headroom_ms));

    m_processor.scheduler().status.last_latency_ms.store(total_ms, std::memory_order_relaxed);
    m_inference_phase_kind.store(0, std::memory_order_relaxed);
    m_inference_dit_step.store(0, std::memory_order_relaxed);

    DBG("InferenceWorker: SAOS job #" + juce::String(job.job_id)
        + " wall=" + juce::String(total_ms, 1) + "ms"
        + " gen=" + juce::String(gen_ms, 1)
        + " prep=" + juce::String(prep_ms, 1)
        + " post=" + juce::String(post_ms, 1)
        + " headroom=" + juce::String(headroom_ms, 0) + "ms");
}

void InferenceWorker::process_job(const GenerationJob& job)
{
    if (m_saos_mode)
    {
        process_saos_job(job);
        return;
    }
    if (m_enc_dec_mode)
    {
        process_enc_dec_job(job);
        return;
    }
    if (m_whale_mode)
    {
        process_whale_job(job);
        return;
    }

    DBG("InferenceWorker: processing job #" + juce::String(job.job_id)
        + " window=[" + juce::String(job.window_start_sample)
        + ", " + juce::String(job.window_end_sample) + "]"
        + " keep_ratio=" + juce::String(job.keep_ratio, 3));

    streamgen_log("InferenceWorker::process_job START id=" + juce::String(job.job_id)
        + " win=[" + juce::String(job.window_start_sample) + "," + juce::String(job.window_end_sample)
        + ") keep_end=" + juce::String(job.keep_end_sample)
        + " out_start=" + juce::String(job.output_start_sample())
        + " abs_pos_now=" + juce::String(m_processor.scheduler().absolute_sample_pos()));

    const auto t_start = std::chrono::steady_clock::now();

    // Ensure tokenization is up to date
    update_tokenization();

    constexpr int k_t5_seq_len = 64;
    const int t5_masked_elems = k_t5_seq_len * m_config.cond_token_dim;
    const bool reuse_t5 = m_have_t5_cache
        && static_cast<int>(m_cached_t5_masked.size()) == t5_masked_elems
        && m_input_ids.size() == m_t5_cache_ids.size()
        && m_attention_mask.size() == m_t5_cache_mask.size()
        && std::equal(m_input_ids.begin(), m_input_ids.end(), m_t5_cache_ids.begin())
        && std::equal(m_attention_mask.begin(), m_attention_mask.end(), m_t5_cache_mask.begin());
    const std::vector<float>* precomputed_t5 = reuse_t5 ? &m_cached_t5_masked : nullptr;

    if (reuse_t5)
    {
        DBG("InferenceWorker: job #" + juce::String(job.job_id) + " T5 cache hit (reusing masked embeddings)");
        streamgen_log("InferenceWorker::process_job id=" + juce::String(job.job_id) + " t5_cache=hit");
    }
    else
    {
        DBG("InferenceWorker: job #" + juce::String(job.job_id) + " T5 cache miss (will run ONNX T5)");
        streamgen_log("InferenceWorker::process_job id=" + juce::String(job.job_id) + " t5_cache=miss");
    }

    auto streamgen_audio = m_processor.snapshot_streamgen_audio_for_vae(
        job.window_start_sample, job.window_length_samples());

    auto input_audio = m_processor.snapshot_input_audio_for_vae(
        job.window_start_sample,
        job.window_length_samples(),
        job.keep_end_sample);

    dump_pre_vae_wavs_if_enabled(
        job,
        static_cast<double>(m_config.sample_rate),
        m_processor.scheduler().effective_playback_rate_hz(),
        streamgen_audio,
        input_audio);

    const auto t_gen_begin = std::chrono::steady_clock::now();
    const double prep_ms = steady_delta_ms(t_start, t_gen_begin);

    // Run the pipeline
    std::vector<float> empty_latent;
    auto output = m_pipeline->generate(
        m_input_ids,
        m_attention_mask,
        job.seconds_total,
        empty_latent,    // streamgen_latent (empty -> VAE encode streamgen_audio)
        empty_latent,    // input_latent (empty -> VAE encode input_audio)
        streamgen_audio, // Python / Zenon streamgen_audio
        input_audio,     // Python / Zenon input_audio (drum inpaint stem)
        job.keep_ratio,
        static_cast<uint32_t>(job.job_id), // use job_id as seed for variety
        job.steps,
        job.cfg_scale,
        nullptr,
        {},
        "",
        precomputed_t5,
        [this](sao::ZenonInferencePhase phase, int dit_step_1_based)
        {
            if (phase == sao::ZenonInferencePhase::Encode)
            {
                m_inference_phase_kind.store(1, std::memory_order_relaxed);
                m_inference_dit_step.store(0, std::memory_order_relaxed);
            }
            else if (phase == sao::ZenonInferencePhase::DiT)
            {
                m_inference_phase_kind.store(2, std::memory_order_relaxed);
                m_inference_dit_step.store(dit_step_1_based, std::memory_order_relaxed);
            }
            else
            {
                assert(phase == sao::ZenonInferencePhase::Decode);
                m_inference_phase_kind.store(3, std::memory_order_relaxed);
                m_inference_dit_step.store(0, std::memory_order_relaxed);
            }
        }
    );

    const auto t_gen_end = std::chrono::steady_clock::now();

    dump_zenon_pipeline_output_wav_if_enabled(
        job,
        static_cast<double>(m_config.sample_rate),
        m_config.sample_size,
        output);

    if (!reuse_t5)
    {
        m_cached_t5_masked = m_pipeline->last_masked_t5_embeddings();
        m_t5_cache_ids = m_input_ids;
        m_t5_cache_mask = m_attention_mask;
        m_have_t5_cache = true;
    }

    // Extract the generated portion (skip the kept prefix in the decoded audio)
    int64_t model_samples = m_config.sample_size;
    int64_t keep_samples = job.keep_end_sample - job.window_start_sample;
    int64_t gen_samples = model_samples - keep_samples;

    assert(static_cast<int64_t>(output.size()) >= model_samples * 2);

    // output is (2, model_samples) row-major
    // Extract [keep_samples, model_samples) for both channels
    std::vector<float> gen_audio(static_cast<size_t>(gen_samples) * 2);
    for (int64_t i = 0; i < gen_samples; ++i)
    {
        gen_audio[static_cast<size_t>(i)] = output[static_cast<size_t>(keep_samples + i)];
        gen_audio[static_cast<size_t>(gen_samples + i)] = output[static_cast<size_t>(model_samples + keep_samples + i)];
    }

    // Ring write then timeline completion so `wall_ms` includes extract + output; land intervals use the same wall clock.
    int xfade = crossfade_samples.load(std::memory_order_relaxed);
    m_processor.write_output(gen_audio, job.output_start_sample(), gen_samples, xfade);

    const auto t_wall_end = std::chrono::steady_clock::now();
    const double post_ms = steady_delta_ms(t_gen_end, t_wall_end);
    const double total_ms = steady_delta_ms(t_start, t_wall_end);

    if (m_timeline != nullptr)
        m_timeline->record_completed(job.job_id, job, total_ms, gen_samples);

    streamgen_log("InferenceWorker::write_output id=" + juce::String(job.job_id)
        + " start=" + juce::String(job.output_start_sample())
        + " gen_samples=" + juce::String(static_cast<int>(gen_samples))
        + " xfade=" + juce::String(xfade)
        + " wall_ms=" + juce::String(total_ms, 1)
        + " abs_pos_now=" + juce::String(m_processor.scheduler().absolute_sample_pos()));

    // Update timing + full snapshot for operator dashboard
    const auto& pipeline_timing = m_pipeline->timing();
    const auto& diag = m_pipeline->diagnostics();
    uint64_t attn_positions = 0;
    for (int64_t m : m_attention_mask)
    {
        if (m != 0)
            ++attn_positions;
    }

    StageTiming timing_snapshot{};
    {
        std::lock_guard<std::mutex> lock(m_worker_state_mutex);
        m_last_timing.vae_encode_ms = pipeline_timing.vae_encode_ms;
        m_last_timing.t5_encode_ms = pipeline_timing.t5_encode_ms;
        m_last_timing.conditioning_ms = pipeline_timing.conditioning_ms;
        m_last_timing.conditioning_number_embed_ms = pipeline_timing.conditioning_number_embed_ms;
        m_last_timing.conditioning_assemble_ms = pipeline_timing.conditioning_assemble_ms;
        m_last_timing.sampling_total_ms = pipeline_timing.sampling_total_ms;
        m_last_timing.vae_decode_ms = pipeline_timing.vae_decode_ms;
        m_last_timing.pipeline_control_prep_ms = pipeline_timing.pipeline_control_prep_ms;
        m_last_timing.pipeline_whale_rms_build_ms = pipeline_timing.pipeline_whale_rms_build_ms;
        m_last_timing.pipeline_whale_cqt_build_ms = pipeline_timing.pipeline_whale_cqt_build_ms;
        m_last_timing.pipeline_inpaint_bootstrap_ms = pipeline_timing.pipeline_inpaint_bootstrap_ms;
        m_last_timing.pipeline_block_bookkeep_ms = pipeline_timing.pipeline_block_bookkeep_ms;
        m_last_timing.pipeline_latent_pack_ms = pipeline_timing.pipeline_latent_pack_ms;
        m_last_timing.pipeline_zenon_noise_ms = pipeline_timing.pipeline_zenon_noise_ms;
        m_last_timing.pipeline_report_total_ms = pipeline_timing.total_ms;
        m_last_timing.prep_ms = prep_ms;
        m_last_timing.prep_whale_rms_ms = 0.0;
        m_last_timing.prep_whale_cqt_ms = 0.0;
        m_last_timing.post_ms = post_ms;
        m_last_timing.pipeline_bucket_residual_ms = pipeline_bucket_residual(pipeline_timing);
        m_last_timing.total_ms = total_ms;
        m_last_timing.steps = job.steps;

        m_last_snapshot.timing = pipeline_timing;
        m_last_snapshot.diagnostics = diag;
        m_last_snapshot.job = job;
        m_last_snapshot.t5_sequence_length = m_input_ids.size();
        m_last_snapshot.t5_attention_nonzero_positions = attn_positions;
        m_last_snapshot.wall_clock_ms = total_ms;
        m_last_snapshot.last_worker_error.clear();
        timing_snapshot = m_last_timing;
    }

    log_full_stage_timing("zenon", job.job_id, timing_snapshot);

    m_processor.scheduler().status.last_latency_ms.store(total_ms, std::memory_order_relaxed);

    DBG("InferenceWorker: job #" + juce::String(job.job_id)
        + " completed in " + juce::String(total_ms, 1) + "ms"
        + " (prep=" + juce::String(prep_ms, 1)
        + " post=" + juce::String(post_ms, 1)
        + " vae_enc=" + juce::String(pipeline_timing.vae_encode_ms, 1)
        + " t5=" + juce::String(pipeline_timing.t5_encode_ms, 1)
        + " cond=" + juce::String(pipeline_timing.conditioning_ms, 1)
        + " dit=" + juce::String(pipeline_timing.sampling_total_ms, 1)
        + " vae_dec=" + juce::String(pipeline_timing.vae_decode_ms, 1)
        + " pipe_rpt=" + juce::String(pipeline_timing.total_ms, 1)
        + " gap=" + juce::String(pipeline_bucket_residual(pipeline_timing), 1) + ")");

    m_inference_phase_kind.store(0, std::memory_order_relaxed);
    m_inference_dit_step.store(0, std::memory_order_relaxed);
}

void InferenceWorker::update_tokenization()
{
    std::lock_guard<std::mutex> lock(m_prompt_mutex);

    if (!m_prompt_dirty)
        return;

    assert(m_tokenizer != nullptr);
    auto result = m_tokenizer->tokenize(m_prompt);
    m_input_ids = result.input_ids;
    m_attention_mask = result.attention_mask;
    m_prompt_dirty = false;

    DBG("InferenceWorker: re-tokenized prompt '" + juceStringFromUtf8View(m_prompt)
        + "' -> " + juce::String(static_cast<int>(m_input_ids.size())) + " tokens");
}

} // namespace streamgen
