#pragma once

#include "InferenceSnapshot.h"
#include "TimeRuler.h"
#include "StreamGenProcessor.h"

#include <juce_core/juce_core.h>

#include <sao_inference/EncDecPipeline.h>
#include <sao_inference/WhaleLiveControls.h>
#include <sao_inference/WhalePipeline.h>
#include <sao_inference/SaosSelfForcingPipeline.h>
#include <sao_inference/ZenonPipeline.h>
#include <sao_inference/ZenonPipelineConfig.h>
#include <sao_inference/Tokenizer.h>

#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace streamgen {

class GenerationTimelineStore;

struct WhaleControlsPreview {
    int64_t job_id = -1;
    std::vector<float> rms;
    std::vector<float> cqt;
    bool used_rms_onnx = false;
    bool used_cqt_onnx = false;
    double rms_compute_ms = 0.0;
    double cqt_compute_ms = 0.0;
    std::array<bool, 128> midi_held_notes{};
    bool midi_cqt_augment = false;
};

/// Background thread that runs the ZenonPipeline inference loop.
///
/// Polls the GenerationScheduler for jobs, snapshots audio from the processor's
/// ring buffers, runs the full pipeline (VAE encode -> T5 -> DiT -> VAE decode),
/// and writes the result back with overlap-add crossfade.
///
/// Thread-safety:
///   - Reads from processor (snapshot_streamgen_audio_for_vae / snapshot_input_audio_for_vae)
///   - Writes to processor output ring buffer (write_output)
///   - Reads/writes atomics shared with UI (prompt, timing, status)
class InferenceWorker : public juce::Thread {
public:
    /// Args:
    ///     processor: The audio processor owning ring buffers and scheduler.
    explicit InferenceWorker(StreamGenProcessor& processor);
    ~InferenceWorker() override;

    /// Load the Zenon pipeline from a manifest file and the tokenizer.
    /// Must be called before starting the thread.
    ///
    /// Args:
    ///     manifest_path: Path to zenon_pipeline_manifest.json.
    ///     use_cuda: Whether to use CUDA execution provider.
    ///     use_coreml: Whether to use CoreML execution provider (macOS).
    ///
    /// Args:
    ///     use_mlx_vae: When true, load Zenon VAE from MLX Metal (requires sao_inference built with SAO_ENABLE_MLX).
    ///
    /// Returns:
    ///     true if loading succeeded. Whale loads `precomputed/rms.npy` and `precomputed/cqt.npy`
    ///     next to the manifest plus silence binaries from the manifest. If those `.npy` files are
    ///     missing, `whale_ref_audio_path` may point to a WAV/FLAC; StreamGen runs
    ///     `scripts/precompute_whale_controls.py` (Python + torchaudio + librosa) into a temp dir
    ///     and loads from there — same tensors as a manual precompute, no duplicate CQT in C++ yet.
    bool load_pipeline(
        const std::string& manifest_path,
        bool use_cuda,
        bool use_coreml = false,
        bool use_mlx_vae = false,
        const std::string& whale_ref_audio_path = {});

    /// Set the text prompt. Thread-safe — can be called from UI thread.
    ///
    /// Args:
    ///     prompt: New text prompt for T5 conditioning.
    void set_prompt(const std::string& prompt);

    /// Get the most recent stage timing snapshot. Thread-safe.
    StageTiming last_timing() const;

    /// Full timing + latent/diffusion diagnostics from the last completed job. Thread-safe.
    InferenceSnapshot last_snapshot() const;
    WhaleControlsPreview last_whale_controls_preview() const;

    /// Enable/disable expensive control preview copies for UI inspection.
    void set_controls_inspect_enabled(bool enabled)
    {
        m_controls_inspect_enabled.store(enabled, std::memory_order_relaxed);
    }

    /// When true, `generate()` prints stdout timing (default off for GUI; CLI uses verbose pipeline).
    void set_pipeline_verbose(bool verbose);

    /// Clears whale / SAOS block-AR latent carry (call on session reset / after loading a new pipeline).
    void clear_whale_block_ar_carry_state();

    /// Loaded manifest config (sample rate, latent layout, `cqt_top_k`, etc.).
    const sao::ZenonPipelineConfig& zenon_config() const { return m_config; }

    /// Prime ONNX Runtime / GPU with one discarded ``generate_single_block`` (Whale only).
    ///
    /// No-op unless ``SAO_WHALE_WARMUP=1`` (default off). Step count: ``SAO_WHALE_WARMUP_STEPS`` if set,
    /// else current ``scheduler.steps``. Call from the inference thread before the first real job
    /// (``run()`` does this automatically); call from CLI after ``load_pipeline`` when using
    /// ``process_job`` without ``run()``.
    void whale_ort_warmup_if_enabled();

    /// When non-empty, each completed Whale job appends its **novel** stereo planar samples for listening
    /// parity (same slice as written to the ring). Call `flush_parity_novel_wav()` after the session.
    void set_parity_novel_wav_output(juce::File out_wav);

    /// Writes accumulated novel audio as one stereo WAV; clears buffer. No-op if path empty or buffer empty.
    void flush_parity_novel_wav(int sample_rate_hz);

    /// Human-readable inference phase for UI: `[idle]`, `[enc]`, `[dit-K]`, `[dec]`.
    ///
    /// Reads atomics updated from the worker thread during `generate()` only.
    juce::String inference_phase_display() const;

    /// Crossfade length in samples for overlap-add writes.
    std::atomic<int> crossfade_samples{4410}; // 100ms @ 44100

    /// Whether the pipeline is loaded and ready.
    bool is_loaded() const { return m_pipeline != nullptr || m_whale_pipeline != nullptr || m_saos_pipeline != nullptr || m_enc_dec_pipeline != nullptr; }

    void run() override;

    /// Process a single generation job synchronously. Public so the CLI can
    /// call it directly instead of using the worker thread loop.
    ///
    /// Args:
    ///     job: The generation job to process.
    void process_job(const GenerationJob& job);

private:
    void process_whale_job(const GenerationJob& job);
    void process_saos_job(const GenerationJob& job);
    void process_enc_dec_job(const GenerationJob& job);
    void update_tokenization();

    StreamGenProcessor& m_processor;
    GenerationTimelineStore* m_timeline = nullptr;

    std::unique_ptr<sao::ZenonPipeline> m_pipeline;
    std::unique_ptr<sao::WhalePipeline> m_whale_pipeline;
    std::unique_ptr<sao::SaosSelfForcingPipeline> m_saos_pipeline;
    std::unique_ptr<sao::EncDecPipeline> m_enc_dec_pipeline;
    std::unique_ptr<sao::WhaleLiveControls> m_whale_live_controls;
    bool m_whale_mode = false;
    bool m_saos_mode = false;
    bool m_enc_dec_mode = false;

    /// Sliding DiT inpaint latents between whale/SAOS jobs (`latent_dim * latent_length`).
    std::vector<float> m_whale_inpaint_carry;

    /// Number of SAOS self-forcing blocks generated since last carry reset.
    /// Used to determine how much of the context region has valid generated latents
    /// (positions [max(0, ctx - m_saos_blocks_generated * blk) : ctx] are populated).
    int m_saos_blocks_generated = 0;

    /// When true, Whale `ref_audio` window is zeros (controls from parity timeline or ring).
    bool m_whale_parity_silent_ref = false;
    juce::File m_parity_novel_wav_out;
    std::vector<float> m_parity_novel_concat_stereo;

    std::unique_ptr<sao::Tokenizer> m_tokenizer;
    sao::ZenonPipelineConfig m_config;

    // Prompt state (UI writes, worker reads)
    std::mutex m_prompt_mutex;
    std::string m_prompt = "percussion";
    bool m_prompt_dirty = true;

    // Cached tokenization
    std::vector<int64_t> m_input_ids;
    std::vector<int64_t> m_attention_mask;

    /// Masked T5 embeddings (64 * cond_token_dim) when input_ids/mask match m_t5_cache_*.
    std::vector<float> m_cached_t5_masked;
    std::vector<int64_t> m_t5_cache_ids;
    std::vector<int64_t> m_t5_cache_mask;
    bool m_have_t5_cache = false;

    // Timing + snapshot (worker writes, UI reads)
    mutable std::mutex m_worker_state_mutex;
    StageTiming m_last_timing;
    InferenceSnapshot m_last_snapshot;
    WhaleControlsPreview m_last_whale_controls;
    bool m_pipeline_verbose = false;
    std::atomic<bool> m_controls_inspect_enabled{false};

    /// UI phase: 0 idle, 1 enc, 2 dit, 3 dec (matches pipeline coarse phases).
    std::atomic<int> m_inference_phase_kind{0};
    /// 1-based DiT step when `m_inference_phase_kind == 2`.
    std::atomic<int> m_inference_dit_step{0};

public:
    /// Number of RMS frames at normalized 0.0 or 1.0 (clipping) in the last job.
    std::atomic<int> rms_clipping_frame_count{0};
};

} // namespace streamgen
