#pragma once

#include <string>
#include <vector>

namespace sao {

/// A-weighted RMS (dBFS) at latent frame rate, shape flat `(1, T)` row-major: one value per latent frame.
/// Matches `stable_audio_tools.data.whale_utils._compute_rms_and_centroid` + pad/trim to `latent_frames`.
/// ``pad_tail_dbfs``: value for latent frames past the STFT coverage (PassThrough min, normalizes to 0).
std::vector<float> whale_extract_rms_controls(
    const std::vector<float>& audio_interleaved_stereo,
    int sample_rate,
    int num_samples,
    int latent_frames,
    int hop_length,
    float pad_tail_dbfs = -40.0f);

/// Load CQT control `(128, T)` from `.npy` (float32, shape `(128, T)` or `(T, 128)` — auto-detected).
/// Used when librosa CQT is precomputed in Python for parity / CLI `--cqt-npy`.
std::vector<float> whale_load_cqt_npy(const std::string& path, int latent_frames);

/// Load RMS `(1, T)` from `.npy` optional override for CLI `--rms-npy`.
/// Shorter files are padded with ``pad_value`` (default: PassThrough min dBFS, maps to 0 after norm).
std::vector<float> whale_load_rms_npy(const std::string& path, int latent_frames, float pad_value = -40.0f);

/// A-weighted RMS matching Python ``a_weighted_gpu`` from training (SAOS):
/// resample to 16 kHz, STFT(1024, 160), power→dB, A-weight in dB domain, mean.
/// Returns flat ``(latent_frames,)`` of dB values in ~[-100, -10].
std::vector<float> whale_extract_rms_a_weighted_16k(
    const std::vector<float>& mono,
    int sample_rate,
    int latent_frames,
    bool use_global_db_floor = true);

/// Run ``stable-audio-tools/scripts/whale_cqt_compute.py`` (librosa / ``compute_cqt``) in a subprocess.
/// Returns flat ``(128 * latent_frames)`` row-major **[bin][time]** (same as ``whale_load_cqt_npy``), or empty on failure.
/// This is the practical way to match Python training controls without porting librosa’s full VQT to C++.
std::vector<float> whale_compute_cqt_via_librosa_script(
    const std::vector<float>& mono,
    int sample_rate,
    int hop_length,
    int latent_frames,
    const std::string& python_exe,
    const std::string& script_path);

} // namespace sao
