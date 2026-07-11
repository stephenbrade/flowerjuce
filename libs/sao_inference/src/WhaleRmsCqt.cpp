#include "sao_inference/WhaleRmsCqt.h"
#include "sao_inference/WhaleLiveControls.h"
#include "internal/WhaleStftKiss.h"

#include <cnpy.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <vector>

extern char** environ;

namespace sao {

std::vector<float> whale_extract_rms_controls(
    const std::vector<float>& audio_planar_lr,
    int sample_rate,
    int num_samples,
    int latent_frames,
    int hop_length,
    float pad_tail_dbfs)
{
    constexpr int kChannels = 2;
    if (num_samples <= 0 || latent_frames <= 0 || hop_length <= 0)
        return {};
    if (static_cast<int>(audio_planar_lr.size()) < kChannels * num_samples) {
        std::cerr << "[whale_extract_rms_controls] audio too short" << std::endl;
        return {};
    }

    std::vector<float> mono(static_cast<size_t>(num_samples));
    for (int i = 0; i < num_samples; ++i) {
        float L = audio_planar_lr[static_cast<size_t>(i)];
        float R = audio_planar_lr[static_cast<size_t>(num_samples + i)];
        mono[static_cast<size_t>(i)] = 0.5f * (L + R);
    }

    const int n_fft = hop_length;
    if ((n_fft & (n_fft - 1)) != 0) {
        std::cerr << "[whale_extract_rms_controls] hop_length must be power of 2 for FFT" << std::endl;
        return {};
    }

    int n_frames = 0;
    if (num_samples >= n_fft)
        n_frames = 1 + (num_samples - n_fft) / hop_length;
    if (n_frames <= 0)
        return {};

    internal::WhaleStftKissRfft stft;
    if (!stft.prepare(n_fft, sample_rate))
        return {};

    const int n_bins = stft.spec_bins();
    const float* a_w = stft.a_weights();
    if (a_w == nullptr || n_bins <= 0)
        return {};

    std::vector<float> td(static_cast<size_t>(n_fft));
    std::vector<float> fc(static_cast<size_t>(n_bins) * 2u);
    std::vector<float> mag(static_cast<size_t>(n_bins));
    std::vector<float> rms_db_per_frame(static_cast<size_t>(n_frames));

    for (int fi = 0; fi < n_frames; ++fi) {
        int start = fi * hop_length;
        if (start + n_fft > num_samples)
            break;
        stft.frame_magnitudes(mono.data(), num_samples, start, mag.data(), td.data(), fc.data());
        float acc = 0.0f;
        for (int k = 0; k < n_bins; ++k) {
            const float m = mag[static_cast<size_t>(k)];
            const float w = a_w[k];
            const float v = m * w;
            acc += v * v;
        }
        acc /= static_cast<float>(n_bins);
        float rms = std::sqrt(std::max(acc, 0.0f));
        rms_db_per_frame[static_cast<size_t>(fi)] = 20.0f * std::log10(rms + 1e-8f);
    }

    std::vector<float> out(static_cast<size_t>(latent_frames));
    for (int t = 0; t < latent_frames; ++t) {
        if (t < n_frames)
            out[static_cast<size_t>(t)] = rms_db_per_frame[static_cast<size_t>(t)];
        else
            out[static_cast<size_t>(t)] = pad_tail_dbfs;
    }
    return out;
}

std::vector<float> whale_extract_rms_a_weighted_16k(
    const std::vector<float>& mono,
    int sample_rate,
    int latent_frames,
    bool use_global_db_floor)
{
    internal::WhaleStftKissRfft stft_16k;
    std::vector<float> out;
    WhaleLiveControls::compute_rms_a_weighted_16k(stft_16k, mono, sample_rate, latent_frames, out, use_global_db_floor);
    return out;
}

static std::vector<float> load_cqt_matrix_npy(const std::string& path, int want_rows, int want_cols)
{
    if (!std::filesystem::exists(path)) {
        std::cerr << "[whale_load] CQT npy not found: " << path
                  << "\n  Create it with: python stable-audio-tools/scripts/export_whale_cqt_npy.py "
                     "--manifest <whale_pipeline_manifest.json> --ref-wav <ref.wav> --out "
                  << path << std::endl;
        return {};
    }
    auto arr = cnpy::npy_load(path);
    if (arr.word_size != 4 || arr.data<float>() == nullptr) {
        std::cerr << "[whale_load] expected float32 npy: " << path << std::endl;
        return {};
    }
    if (arr.shape.size() != 2) {
        std::cerr << "[whale_load_cqt_npy] need 2d npy (128, T) or (T, 128): " << path << std::endl;
        return {};
    }
    size_t r = arr.shape[0];
    size_t c = arr.shape[1];
    const float* d = arr.data<float>();

    // cnpy exposes raw bytes as-is from the .npy file. When fortran_order is true
    // the flat data is column-major: element (i, j) of shape (r, c) lives at
    // offset i + r * j instead of i * c + j. Convert to C-order so downstream
    // code can index as row-major [bin][time].
    std::vector<float> flat(r * c);
    if (arr.fortran_order) {
        for (size_t i = 0; i < r; ++i)
            for (size_t j = 0; j < c; ++j)
                flat[i * c + j] = d[i + r * j];
    } else {
        std::memcpy(flat.data(), d, r * c * sizeof(float));
    }

    int T_file = -1;
    std::vector<float> canon;
    if (static_cast<int>(r) == want_rows) {
        T_file = static_cast<int>(c);
        canon = std::move(flat);
    } else if (static_cast<int>(c) == want_rows) {
        T_file = static_cast<int>(r);
        canon.resize(static_cast<size_t>(want_rows * T_file));
        for (int i = 0; i < want_rows; ++i) {
            for (int j = 0; j < T_file; ++j) {
                canon[static_cast<size_t>(i * T_file + j)] =
                    flat[static_cast<size_t>(j * want_rows + i)];
            }
        }
    } else {
        std::cerr << "[whale_load] CQT npy rows/cols: need one dim == " << want_rows << ", got (" << r << ","
                  << c << "): " << path << std::endl;
        return {};
    }

    std::vector<float> out(static_cast<size_t>(want_rows * want_cols), 0.0f);
    int copy_t = std::min(T_file, want_cols);
    if (T_file < want_cols) {
        std::cerr << "[whale_load] CQT time length " << T_file << " < pipeline buffer " << want_cols
                  << "; padding tail with zeros (" << path << ")\n";
    } else if (T_file > want_cols) {
        std::cerr << "[whale_load] CQT time length " << T_file << " > pipeline buffer " << want_cols
                  << "; truncating (" << path << ")\n";
    }
    for (int row = 0; row < want_rows; ++row) {
        std::memcpy(
            out.data() + static_cast<size_t>(row * want_cols),
            canon.data() + static_cast<size_t>(row * T_file),
            sizeof(float) * static_cast<size_t>(copy_t));
    }
    return out;
}

std::vector<float> whale_load_cqt_npy(const std::string& path, int latent_frames)
{
    constexpr int kBins = 128;
    auto m = load_cqt_matrix_npy(path, kBins, latent_frames);
    if (m.empty())
        return {};
    if (static_cast<int>(m.size()) != kBins * latent_frames) {
        std::cerr << "[whale_load_cqt_npy] size mismatch" << std::endl;
        return {};
    }
    return m;
}

std::vector<float> whale_load_rms_npy(const std::string& path, int latent_frames, float pad_value)
{
    if (!std::filesystem::exists(path)) {
        std::cerr << "[whale_load_rms_npy] file not found: " << path << std::endl;
        return {};
    }
    auto arr = cnpy::npy_load(path);
    if (arr.word_size != 4) {
        std::cerr << "[whale_load_rms_npy] expected float32" << std::endl;
        return {};
    }
    const float* d = arr.data<float>();
    size_t n = 1;
    for (auto dim : arr.shape) n *= dim;
    std::vector<float> v(d, d + n);
    if (static_cast<int>(v.size()) >= latent_frames) {
        v.resize(static_cast<size_t>(latent_frames));
        return v;
    }
    v.resize(static_cast<size_t>(latent_frames), pad_value);
    return v;
}

std::vector<float> whale_compute_cqt_via_librosa_script(
    const std::vector<float>& mono,
    int sample_rate,
    int hop_length,
    int latent_frames,
    const std::string& python_exe,
    const std::string& script_path)
{
    namespace fs = std::filesystem;
    if (mono.empty() || latent_frames <= 0 || hop_length <= 0 || script_path.empty())
        return {};
    if (!fs::exists(script_path)) {
        std::cerr << "[whale_compute_cqt_via_librosa_script] missing script: " << script_path << std::endl;
        return {};
    }

    fs::path tmp_root = fs::temp_directory_path();
    std::string tmpl = (tmp_root / "whale_cqt_XXXXXX").string();
    std::vector<char> dirbuf(tmpl.begin(), tmpl.end());
    dirbuf.push_back('\0');
    if (::mkdtemp(dirbuf.data()) == nullptr) {
        std::cerr << "[whale_compute_cqt_via_librosa_script] mkdtemp failed\n";
        return {};
    }
    const std::string workdir(dirbuf.data());
    const std::string mono_path = workdir + "/mono.npy";
    const std::string out_path = workdir + "/cqt_out.npy";

    try {
        std::vector<size_t> sh = {mono.size()};
        cnpy::npy_save(mono_path, mono.data(), sh, "w");
    } catch (const std::exception& e) {
        std::cerr << "[whale_compute_cqt_via_librosa_script] npy_save mono: " << e.what() << std::endl;
        fs::remove_all(workdir);
        return {};
    }

    std::vector<std::string> args_storage;
    args_storage.reserve(16);
    args_storage.push_back(python_exe);
    args_storage.push_back(script_path);
    args_storage.push_back("--mono-npy");
    args_storage.push_back(mono_path);
    args_storage.push_back("--sample-rate");
    args_storage.push_back(std::to_string(sample_rate));
    args_storage.push_back("--hop");
    args_storage.push_back(std::to_string(hop_length));
    args_storage.push_back("--latent-frames");
    args_storage.push_back(std::to_string(latent_frames));
    args_storage.push_back("--out-npy");
    args_storage.push_back(out_path);

    std::vector<char*> argv;
    argv.reserve(args_storage.size() + 1);
    for (auto& s : args_storage)
        argv.push_back(s.data());
    argv.push_back(nullptr);

    pid_t pid = 0;
    int rc = posix_spawnp(&pid, python_exe.c_str(), nullptr, nullptr, argv.data(), environ);
    if (rc != 0) {
        std::cerr << "[whale_compute_cqt_via_librosa_script] posix_spawnp failed: " << rc << std::endl;
        fs::remove_all(workdir);
        return {};
    }
    int st = 0;
    if (waitpid(pid, &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
        std::cerr << "[whale_compute_cqt_via_librosa_script] python exited with status " << st << std::endl;
        fs::remove_all(workdir);
        return {};
    }

    std::vector<float> out;
    try {
        auto arr = cnpy::npy_load(out_path);
        if (arr.word_size != 4 || arr.data<float>() == nullptr) {
            std::cerr << "[whale_compute_cqt_via_librosa_script] bad output npy\n";
            fs::remove_all(workdir);
            return {};
        }
        if (arr.shape.size() != 2 || static_cast<int>(arr.shape[0]) != 128
            || static_cast<int>(arr.shape[1]) != latent_frames) {
            std::cerr << "[whale_compute_cqt_via_librosa_script] output shape mismatch\n";
            fs::remove_all(workdir);
            return {};
        }
        const float* d = arr.data<float>();
        out.assign(d, d + static_cast<size_t>(128 * latent_frames));
    } catch (const std::exception& e) {
        std::cerr << "[whale_compute_cqt_via_librosa_script] load: " << e.what() << std::endl;
        fs::remove_all(workdir);
        return {};
    }

    fs::remove_all(workdir);
    return out;
}

} // namespace sao
