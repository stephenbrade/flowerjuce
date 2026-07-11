#pragma once

#include <chrono>
#include <cstdint>
#include <atomic>
#include <string>

namespace streamgen {

/// Model window and timing constants derived from the Zenon pipeline config.
struct ModelConstants {
    int sample_rate = 44100;
    int sample_size = 524288;       // ~11.9s @ 44100 Hz
    int latent_dim = 64;
    int latent_length = 256;
    int downsampling_ratio = 2048;  // sample_size / latent_length
    int saos_block_size = 0;        // >0 when SAOS self-forcing mode (e.g. 10)

    double window_seconds() const
    {
        return static_cast<double>(sample_size) / sample_rate;
    }
};

/// Describes a single generation job with absolute timeline positions.
///
/// All sample positions are absolute (from app start, monotonically increasing).
/// The audio callback uses these to know where to place output.
///
/// Timeline layout for one job:
///   [window_start ... keep_end ... window_end]
///   |--- kept prefix ---|--- generated suffix (model) ---|
///
/// Decoded generation is written from output_start_sample() for playback; by default that is
/// keep_end_sample. output_delay_samples shifts landing later (schedule delay).
struct GenerationJob {
    int64_t job_id = -1;

    int64_t window_start_sample = 0;
    int64_t window_end_sample = 0;

    int64_t keep_end_sample = 0;

    /// Samples to place after keep_end where generation lands (from schedule delay).
    int64_t output_delay_samples = 0;

    /// Steady-clock time when enqueue_job() pushed this job (for queue-age measurement).
    std::chrono::steady_clock::time_point enqueue_time{};

    float keep_ratio = 0.5f;
    int steps = 8;
    float cfg_scale = 7.0f;
    float input_add_cfg_scale = 2.0f;
    float seconds_total = 11.888616f;
    int median_filter_size = 7;
    int cqt_top_k = 4;
    bool midi_cqt_augment = false;

    /// Absolute sample where decoded generation begins on the timeline.
    int64_t output_start_sample() const { return keep_end_sample + output_delay_samples; }

    /// Number of new audio samples this job produces (the generated suffix).
    int64_t output_length_samples() const { return window_end_sample - keep_end_sample; }

    /// Total window length in samples.
    int64_t window_length_samples() const { return window_end_sample - window_start_sample; }
};

/// Snapshot of timing results from the most recent generation, in milliseconds.
struct StageTiming {
    double vae_encode_ms = 0.0;
    double t5_encode_ms = 0.0;
    /// ``conditioning_number_embed_ms`` + ``conditioning_assemble_ms`` (matches ``ZenonTimingReport::conditioning_ms``).
    double conditioning_ms = 0.0;
    double conditioning_number_embed_ms = 0.0;
    double conditioning_assemble_ms = 0.0;
    double sampling_total_ms = 0.0;
    double vae_decode_ms = 0.0;
    double pipeline_control_prep_ms = 0.0;
    /// Inside ``WhalePipeline::generate``: RMS control tensor build (subset of ``pipeline_control_prep_ms``).
    double pipeline_whale_rms_build_ms = 0.0;
    /// Inside ``WhalePipeline::generate``: CQT control tensor build (subset of ``pipeline_control_prep_ms``).
    double pipeline_whale_cqt_build_ms = 0.0;
    double pipeline_inpaint_bootstrap_ms = 0.0;
    double pipeline_block_bookkeep_ms = 0.0;
    double pipeline_latent_pack_ms = 0.0;
    double pipeline_zenon_noise_ms = 0.0;
    /// ``ZenonTimingReport::total_ms`` from inside ``ZenonPipeline::generate`` / ``WhalePipeline::generate``.
    double pipeline_report_total_ms = 0.0;
    /// Worker thread time before ``generate()`` (snapshots, live controls, tokenization, pre-dump).
    double prep_ms = 0.0;
    /// Whale live ``WhaleLiveControls`` RMS path only (subset of ``prep_ms``).
    double prep_whale_rms_ms = 0.0;
    /// Whale live ``WhaleLiveControls`` CQT path only (subset of ``prep_ms``).
    double prep_whale_cqt_ms = 0.0;
    /// Time inside ``update_tokenization()`` (subset of ``prep_ms``).
    double prep_tokenize_ms = 0.0;
    /// Time for ``snapshot_streamgen_mono_whale_window()`` (subset of ``prep_ms``; includes mutex wait + resample).
    double prep_snapshot_ms = 0.0;
    /// Total time for ``WhaleLiveControls::compute()`` (subset of ``prep_ms``; superset of rms+cqt).
    double prep_live_controls_ms = 0.0;
    /// Worker time after ``generate()`` returns (tail extract, optional WAV dump, ring write).
    double post_ms = 0.0;
    /// Time for ``write_output()`` crossfade + ring write (subset of ``post_ms``).
    double write_output_ms = 0.0;
    /// ``pipeline_report_total_ms`` minus all attributed in-process buckets (including verbose pipeline rows).
    double pipeline_bucket_residual_ms = 0.0;
    /// Time from ``enqueue_job()`` to start of ``process_whale_job()`` (measures queue wait / worker lag).
    double queue_age_ms = 0.0;
    /// End-to-end wall time for the job handler (includes prep + pipeline + post).
    double total_ms = 0.0;
    int steps = 0;
};

/// Atomic status visible to the UI thread.
struct GenerationStatus {
    std::atomic<int> queue_depth{0};
    std::atomic<int64_t> generation_count{0};
    std::atomic<double> last_latency_ms{0.0};
    std::atomic<int64_t> last_job_id{-1};
    std::atomic<bool> worker_busy{false};
    std::atomic<bool> landing_late{false};
};

/// Converts between absolute sample position and wall-clock seconds.
inline double samples_to_seconds(int64_t samples, int sample_rate)
{
    return static_cast<double>(samples) / sample_rate;
}

inline int64_t seconds_to_samples(double seconds, int sample_rate)
{
    return static_cast<int64_t>(seconds * sample_rate);
}

/// Format a sample position as MM:SS.mmm for UI display.
inline std::string format_time(int64_t samples, int sample_rate)
{
    double secs = samples_to_seconds(samples, sample_rate);
    int minutes = static_cast<int>(secs) / 60;
    double remainder = secs - minutes * 60.0;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02d:%06.3f", minutes, remainder);
    return buf;
}

} // namespace streamgen
