#include "sao_inference/Tokenizer.h"
#include "sao_inference/WhalePipeline.h"
#include "sao_inference/ZenonPipelineConfig.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <cstring>
#include <fstream>
#include <iostream>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <vector>

extern char** environ;

static void write_wav(
    const std::string& path,
    const std::vector<float>& audio,
    int sample_rate,
    int num_channels,
    int num_samples)
{
    // Write IEEE float32 WAV (format tag 3) with [-1,1] clamp — matches torchaudio.save behavior.
    std::vector<float> interleaved(static_cast<size_t>(num_channels * num_samples));
    for (int s = 0; s < num_samples; ++s) {
        for (int c = 0; c < num_channels; ++c) {
            float val = audio[static_cast<size_t>(c * num_samples + s)];
            val = std::max(-1.0f, std::min(1.0f, val));
            interleaved[static_cast<size_t>(s * num_channels + c)] = val;
        }
    }

    int bytes_per_sample = 4;
    int data_size = static_cast<int>(interleaved.size()) * bytes_per_sample;
    int file_size = 36 + data_size;

    std::ofstream out(path, std::ios::binary);
    auto write_str = [&](const char* s) { out.write(s, 4); };
    auto write_i32 = [&](int32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
    auto write_i16 = [&](int16_t v) { out.write(reinterpret_cast<const char*>(&v), 2); };

    write_str("RIFF");
    write_i32(file_size);
    write_str("WAVE");
    write_str("fmt ");
    write_i32(16);
    write_i16(3);  // IEEE_FLOAT
    write_i16(static_cast<int16_t>(num_channels));
    write_i32(sample_rate);
    write_i32(sample_rate * num_channels * bytes_per_sample);
    write_i16(static_cast<int16_t>(num_channels * bytes_per_sample));
    write_i16(static_cast<int16_t>(bytes_per_sample * 8));
    write_str("data");
    write_i32(data_size);
    out.write(reinterpret_cast<const char*>(interleaved.data()), static_cast<std::streamsize>(data_size));
}

static void write_timing_json(const std::string& path, const sao::ZenonTimingReport& t)
{
    std::ofstream out(path);
    out << "{\n";
    out << "  \"model_load_ms\": " << t.model_load_ms << ",\n";
    out << "  \"t5_encode_ms\": " << t.t5_encode_ms << ",\n";
    out << "  \"conditioning_ms\": " << t.conditioning_ms << ",\n";
    out << "  \"sampling_total_ms\": " << t.sampling_total_ms << ",\n";
    out << "  \"sampling_blocks_ms\": [";
    for (size_t i = 0; i < t.sampling_step_ms.size(); ++i) {
        if (i > 0) out << ", ";
        out << t.sampling_step_ms[i];
    }
    out << "],\n";
    out << "  \"vae_decode_ms\": " << t.vae_decode_ms << ",\n";
    out << "  \"total_ms\": " << t.total_ms << "\n";
    out << "}\n";
}

static std::vector<float> read_wav_planar_lr(const std::string& path, int& sample_rate_out, int& num_samples_out)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "Cannot open WAV: " << path << std::endl;
        return {};
    }
    char riff[12];
    f.read(riff, 12);
    if (std::strncmp(riff, "RIFF", 4) != 0 || std::strncmp(riff + 8, "WAVE", 4) != 0) {
        std::cerr << "Not a RIFF/WAVE file" << std::endl;
        return {};
    }
    uint16_t audio_format = 0;
    uint16_t num_channels = 0;
    uint32_t sr = 0;
    uint16_t bits = 16;
    while (f) {
        char cid[4];
        f.read(cid, 4);
        if (!f) break;
        uint32_t sz = 0;
        f.read(reinterpret_cast<char*>(&sz), 4);
        if (std::strncmp(cid, "fmt ", 4) == 0) {
            f.read(reinterpret_cast<char*>(&audio_format), 2);
            f.read(reinterpret_cast<char*>(&num_channels), 2);
            f.read(reinterpret_cast<char*>(&sr), 4);
            uint32_t _br = 0;
            f.read(reinterpret_cast<char*>(&_br), 4);
            uint16_t block_align = 0;
            f.read(reinterpret_cast<char*>(&block_align), 2);
            f.read(reinterpret_cast<char*>(&bits), 2);
            if (sz > 16)
                f.seekg(static_cast<std::streamoff>(sz - 16), std::ios::cur);
        } else if (std::strncmp(cid, "data", 4) == 0) {
            sample_rate_out = static_cast<int>(sr);
            if (num_channels != 1 && num_channels != 2) {
                std::cerr << "Need mono or stereo WAV\n";
                return {};
            }
            // 1 = PCM, 3 = IEEE float (common for DAW / torchaudio exports)
            if (audio_format == 1 && bits == 16) {
                std::vector<int16_t> pcm(sz / 2);
                f.read(reinterpret_cast<char*>(pcm.data()), sz);
                num_samples_out = static_cast<int>(pcm.size() / num_channels);
                std::vector<float> planar(static_cast<size_t>(2 * num_samples_out));
                if (num_channels == 2) {
                    for (int s = 0; s < num_samples_out; ++s) {
                        for (int c = 0; c < 2; ++c) {
                            float v = static_cast<float>(pcm[static_cast<size_t>(s * 2 + c)]) / 32768.0f;
                            planar[static_cast<size_t>(c * num_samples_out + s)] = v;
                        }
                    }
                } else {
                    for (int s = 0; s < num_samples_out; ++s) {
                        float v = static_cast<float>(pcm[static_cast<size_t>(s)]) / 32768.0f;
                        planar[static_cast<size_t>(s)] = v;
                        planar[static_cast<size_t>(num_samples_out + s)] = v;
                    }
                }
                return planar;
            }
            if (audio_format == 3 && bits == 32) {
                if (sz < static_cast<uint32_t>(num_channels * 4)) {
                    std::cerr << "WAV data chunk too small\n";
                    return {};
                }
                size_t n_samples_total = static_cast<size_t>(sz / 4);
                std::vector<float> interleaved(n_samples_total);
                f.read(reinterpret_cast<char*>(interleaved.data()), sz);
                num_samples_out = static_cast<int>(n_samples_total / static_cast<size_t>(num_channels));
                std::vector<float> planar(static_cast<size_t>(2 * num_samples_out));
                if (num_channels == 2) {
                    for (int s = 0; s < num_samples_out; ++s) {
                        planar[static_cast<size_t>(s)] = interleaved[static_cast<size_t>(s * 2)];
                        planar[static_cast<size_t>(num_samples_out + s)] =
                            interleaved[static_cast<size_t>(s * 2 + 1)];
                    }
                } else {
                    for (int s = 0; s < num_samples_out; ++s) {
                        float v = interleaved[static_cast<size_t>(s)];
                        planar[static_cast<size_t>(s)] = v;
                        planar[static_cast<size_t>(num_samples_out + s)] = v;
                    }
                }
                return planar;
            }
            std::cerr << "Unsupported WAV: format=" << audio_format << " bits=" << bits
                      << " (use PCM 16-bit or IEEE float 32-bit)\n";
            return {};
        } else {
            f.seekg(sz, std::ios::cur);
        }
    }
    return {};
}

static std::vector<float> resample_planar_stereo(
    const std::vector<float>& in,
    int n_in,
    int sr_in,
    int n_out,
    int sr_out)
{
    if (sr_in == sr_out && n_in == n_out)
        return in;
    std::vector<float> out(static_cast<size_t>(2 * n_out));
    for (int ch = 0; ch < 2; ++ch) {
        for (int j = 0; j < n_out; ++j) {
            float xf = static_cast<float>(j) * static_cast<float>(sr_in) / static_cast<float>(sr_out);
            int i0 = static_cast<int>(xf);
            float f = xf - static_cast<float>(i0);
            if (i0 >= n_in - 1) {
                i0 = n_in - 1;
                f = 0.0f;
            }
            int i1 = std::min(i0 + 1, n_in - 1);
            float s0 = in[static_cast<size_t>(ch * n_in + i0)];
            float s1 = in[static_cast<size_t>(ch * n_in + i1)];
            out[static_cast<size_t>(ch * n_out + j)] = s0 * (1.0f - f) + s1 * f;
        }
    }
    return out;
}

static std::string dirname_path(const std::string& p)
{
    if (p.empty())
        return ".";
    size_t end = p.size();
    while (end > 0 && p[end - 1] == '/')
        --end;
    if (end == 0)
        return "/";
    size_t slash = p.rfind('/', end - 1);
    if (slash == std::string::npos)
        return ".";
    if (slash == 0)
        return "/";
    return p.substr(0, slash);
}

/// Walk parents of ``manifest`` dir until ``stable-audio-tools/scripts/whale_cqt_compute.py`` exists.
static std::string find_librosa_cqt_script(const std::string& manifest_path)
{
    std::string d = dirname_path(manifest_path);
    for (int i = 0; i < 12; ++i) {
        std::string cand = d + "/stable-audio-tools/scripts/whale_cqt_compute.py";
        std::ifstream try_open(cand);
        if (try_open.good())
            return cand;
        std::string next = dirname_path(d);
        if (next == d || d.empty())
            break;
        d = next;
    }
    return {};
}

/// Walk parents of ``manifest`` dir until ``stable-audio-tools/scripts/whale_ref_controls_cli.py`` exists.
static std::string find_ref_controls_script(const std::string& manifest_path)
{
    std::string d = dirname_path(manifest_path);
    for (int i = 0; i < 12; ++i) {
        std::string cand = d + "/stable-audio-tools/scripts/whale_ref_controls_cli.py";
        std::ifstream try_open(cand);
        if (try_open.good())
            return cand;
        std::string next = dirname_path(d);
        if (next == d || d.empty())
            break;
        d = next;
    }
    return {};
}

static int run_ref_controls_plot(
    const std::string& python_exe,
    const std::string& script_path,
    const std::string& manifest_path,
    const std::string& ref_wav,
    const std::string& gen_wav,
    const std::string& out_png,
    int latent_total)
{
    std::string lt = std::to_string(latent_total);
    std::vector<std::string> storage;
    storage.push_back(python_exe);
    storage.push_back(script_path);
    storage.push_back("--manifest");
    storage.push_back(manifest_path);
    storage.push_back("--ref-wav");
    storage.push_back(ref_wav);
    storage.push_back("--gen-wav");
    storage.push_back(gen_wav);
    storage.push_back("--out-png");
    storage.push_back(out_png);
    storage.push_back("--latent-total");
    storage.push_back(lt);

    std::vector<char*> argv;
    argv.reserve(storage.size() + 1);
    for (auto& s : storage)
        argv.push_back(s.data());
    argv.push_back(nullptr);

    pid_t pid = 0;
    int rc = posix_spawnp(&pid, python_exe.c_str(), nullptr, nullptr, argv.data(), environ);
    if (rc != 0) {
        std::cerr << "posix_spawnp failed: " << rc << std::endl;
        return rc;
    }
    int st = 0;
    if (waitpid(pid, &st, 0) < 0) {
        std::cerr << "waitpid failed\n";
        return -1;
    }
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
        std::cerr << "ref-controls helper exited with status " << st << std::endl;
        return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    }
    return 0;
}

static void print_usage(const char* prog)
{
    std::cerr << "Usage: " << prog << " [options]\n"
              << "  --manifest FILE       Path to whale_pipeline_manifest.json (REQUIRED)\n"
              << "  --prompt TEXT         Text prompt (default: whale)\n"
              << "  --ref-wav FILE        Reference WAV (PCM 16-bit or IEEE float 32, mono/stereo)\n"
              << "  --rms-npy FILE        Optional RMS control (1D length T)\n"
              << "  --cqt-npy FILE        CQT (128,T) float32 .npy — use stable-audio-tools/scripts/export_whale_cqt_npy.py\n"
              << "  --latent-total N      Cap latent frames (default: 1e9 as min with gen window)\n"
              << "  --output FILE         Output WAV (default: output_whale.wav)\n"
              << "  --timing-json FILE    Optional timing JSON\n"
              << "  --seed N              RNG seed (default: 42)\n"
              << "  --steps N             Diffusion steps (default: 50)\n"
              << "  --cfg SCALE           CFG scale (default: 1)\n"
              << "  --cuda                CUDA execution provider for ORT\n"
              << "  --coreml              CoreML EP (macOS)\n"
              << "  --ref-controls-png FILE  After WAV write, run Python helper for ref vs gen RMS/CQT PNG\n"
              << "  --ref-controls-helper FILE  Path to whale_ref_controls_cli.py (optional; search from manifest)\n"
              << "  --ref-controls-python EXE   Python interpreter (default: python3)\n"
              << "  --dump-controls-dir DIR  Save per-block rms/cqt passed to DiT (block_XXXX_rms.npy, _cqt.npy)\n"
              << "  --dump-full-rms-npy FILE  Save full-length RMS (T latent frames, float32 .npy) after load/compute\n"
              << "  --dump-full-cqt-npy FILE  Save full CQT (128×T float32 .npy) after load or flat fill\n"
              << "  --compute-cqt           Native CQT (whale_librosa_cqt_bases.npz next to manifest) or fallback to whale_cqt_compute.py\n"
              << "  --librosa-cqt-script FILE  Override path to whale_cqt_compute.py if native .npz is missing\n"
              << "  --python-for-cqt EXE    Python for CQT subprocess (default: python3)\n"
              << "  --dump-block-controls-only  Slice+assemble only (no diffusion/VAE); requires --dump-controls-dir\n"
              << "  --fp16              Prefer manifest onnx_files *_fp16 paths; FP16 NumberEmbedder; ORT I/O per model\n"
              << "                      (also SAO_WHALE_FP16=1)\n";
}

int main(int argc, char* argv[])
{
    std::string manifest_path;
    std::string prompt = "whale";
    std::string ref_wav;
    std::string rms_npy;
    std::string cqt_npy;
    std::string output_file = "output_whale.wav";
    std::string timing_json;
    uint32_t seed = 42;
    int steps = 50;
    float cfg_scale = 1.0f;
    int latent_total = 1000000000;
    bool use_cuda = false;
    bool use_coreml = false;
    std::string ref_controls_png;
    std::string ref_controls_helper;
    std::string ref_controls_python = "python3";
    std::string dump_controls_dir;
    std::string dump_full_rms_npy;
    std::string dump_full_cqt_npy;
    bool compute_cqt_librosa = false;
    std::string librosa_cqt_script_arg;
    std::string python_for_cqt = "python3";
    bool dump_block_controls_only = false;
    bool use_fp16 = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--manifest" && i + 1 < argc) {
            manifest_path = argv[++i];
        } else if (arg == "--prompt" && i + 1 < argc) {
            prompt = argv[++i];
        } else if (arg == "--ref-wav" && i + 1 < argc) {
            ref_wav = argv[++i];
        } else if (arg == "--rms-npy" && i + 1 < argc) {
            rms_npy = argv[++i];
        } else if (arg == "--cqt-npy" && i + 1 < argc) {
            cqt_npy = argv[++i];
        } else if (arg == "--latent-total" && i + 1 < argc) {
            latent_total = std::stoi(argv[++i]);
        } else if (arg == "--output" && i + 1 < argc) {
            output_file = argv[++i];
        } else if (arg == "--timing-json" && i + 1 < argc) {
            timing_json = argv[++i];
        } else if (arg == "--seed" && i + 1 < argc) {
            seed = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--steps" && i + 1 < argc) {
            steps = std::stoi(argv[++i]);
        } else if (arg == "--cfg" && i + 1 < argc) {
            cfg_scale = std::stof(argv[++i]);
        } else if (arg == "--cuda") {
            use_cuda = true;
        } else if (arg == "--coreml") {
            use_coreml = true;
        } else if (arg == "--ref-controls-png" && i + 1 < argc) {
            ref_controls_png = argv[++i];
        } else if (arg == "--ref-controls-helper" && i + 1 < argc) {
            ref_controls_helper = argv[++i];
        } else if (arg == "--ref-controls-python" && i + 1 < argc) {
            ref_controls_python = argv[++i];
        } else if (arg == "--dump-controls-dir" && i + 1 < argc) {
            dump_controls_dir = argv[++i];
        } else if (arg == "--dump-full-rms-npy" && i + 1 < argc) {
            dump_full_rms_npy = argv[++i];
        } else if (arg == "--dump-full-cqt-npy" && i + 1 < argc) {
            dump_full_cqt_npy = argv[++i];
        } else if (arg == "--compute-cqt") {
            compute_cqt_librosa = true;
        } else if (arg == "--librosa-cqt-script" && i + 1 < argc) {
            librosa_cqt_script_arg = argv[++i];
        } else if (arg == "--python-for-cqt" && i + 1 < argc) {
            python_for_cqt = argv[++i];
        } else if (arg == "--dump-block-controls-only") {
            dump_block_controls_only = true;
        } else if (arg == "--fp16") {
            use_fp16 = true;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << std::endl;
            print_usage(argv[0]);
            return 1;
        }
    }

    if (manifest_path.empty() || ref_wav.empty()) {
        std::cerr << "--manifest and --ref-wav are required\n";
        print_usage(argv[0]);
        return 1;
    }
    if (dump_block_controls_only && dump_controls_dir.empty()) {
        std::cerr << "--dump-controls-dir is required with --dump-block-controls-only\n";
        return 1;
    }

    const char* env_fp16 = std::getenv("SAO_WHALE_FP16");
    if (env_fp16 != nullptr && env_fp16[0] == '1' && env_fp16[1] == '\0')
        use_fp16 = true;

    int sr = 0;
    int n = 0;
    auto audio = read_wav_planar_lr(ref_wav, sr, n);
    if (audio.empty())
        return 1;

    auto config = sao::ZenonPipelineConfig::load(manifest_path);
    if (sr != config.sample_rate) {
        int n_rs = static_cast<int>(
            std::llround(static_cast<double>(n) * static_cast<double>(config.sample_rate) / static_cast<double>(sr)));
        n_rs = std::max(1, n_rs);
        audio = resample_planar_stereo(audio, n, sr, n_rs, config.sample_rate);
        n = n_rs;
        sr = config.sample_rate;
    }
    config.use_cuda = use_cuda;
    config.use_coreml = use_coreml;

    if (!dump_block_controls_only) {
        std::string dit_check = config.dit_onnx_path;
        if (use_fp16 && !config.dit_onnx_fp16_path.empty())
            dit_check = config.dit_onnx_fp16_path;
        std::ifstream dit_probe(dit_check);
        if (!dit_probe.good()) {
            std::cerr << "Missing whale DiT ONNX (path):\n  " << dit_check
                      << "\n\nFrom repo root, create `models/whale/onnx/` and run:\n"
                      << "  cd stable-audio-tools\n"
                      << "  python scripts/export_whale_dit.py \\\n"
                      << "    --config stable_audio_tools/configs/model_configs/txt2audio/whale_saos_rms_cqt.json \\\n"
                      << "    --ckpt <path-to>/epoch=4999-step=10000.ckpt \\\n"
                      << "    --out ../models/whale/onnx/whale_dit.onnx\n";
            return 1;
        }
    }

    int need = config.sample_size;
    if (n < need) {
        audio.resize(static_cast<size_t>(2 * need), 0.0f);
        n = need;
    } else if (n > need) {
        std::vector<float> crop(static_cast<size_t>(2 * need));
        for (int c = 0; c < 2; ++c)
            for (int s = 0; s < need; ++s)
                crop[static_cast<size_t>(c * need + s)] =
                    audio[static_cast<size_t>(c * n + s)];
        audio = std::move(crop);
        n = need;
    }

    std::string t5_for_tokenizer = config.t5_onnx_path;
    if (use_fp16 && !config.t5_onnx_fp16_path.empty())
        t5_for_tokenizer = config.t5_onnx_fp16_path;
    std::string tokenizer_dir = t5_for_tokenizer;
    auto slash = tokenizer_dir.rfind('/');
    if (slash != std::string::npos)
        tokenizer_dir = tokenizer_dir.substr(0, slash);
    std::string sp_path = tokenizer_dir + "/t5_tokenizer.model";
    sao::Tokenizer tokenizer(sp_path, 64);
    auto tok = tokenizer.tokenize(prompt);

    std::string whale_native_cqt_bases;
    std::string librosa_cqt_script;
    if (!cqt_npy.empty() && compute_cqt_librosa) {
        std::cerr << "[whale_cli] --cqt-npy set; ignoring --compute-cqt\n";
    } else if (compute_cqt_librosa) {
        namespace fs = std::filesystem;
        fs::path bases_path;
        const char* env_npz = std::getenv("SAO_WHALE_NATIVE_CQT_NPZ");
        if (env_npz != nullptr && env_npz[0] != '\0')
            bases_path = fs::path(env_npz);
        else
            bases_path = fs::path(manifest_path).parent_path() / "whale_librosa_cqt_bases.npz";
        if (fs::exists(bases_path)) {
            whale_native_cqt_bases = bases_path.string();
            std::cerr << "[whale_cli] native CQT (librosa-equivalent) via " << whale_native_cqt_bases << std::endl;
        } else {
            if (!librosa_cqt_script_arg.empty()) {
                librosa_cqt_script = librosa_cqt_script_arg;
            } else {
                const char* env = std::getenv("SAO_WHALE_CQT_SCRIPT");
                if (env != nullptr && env[0] != '\0')
                    librosa_cqt_script = env;
            }
            if (librosa_cqt_script.empty())
                librosa_cqt_script = find_librosa_cqt_script(manifest_path);
            if (librosa_cqt_script.empty()) {
                std::cerr << "Missing " << bases_path.string()
                          << " (run stable-audio-tools/scripts/export_whale_librosa_cqt_bases.py) "
                             "and could not find whale_cqt_compute.py; pass --librosa-cqt-script or "
                             "SAO_WHALE_NATIVE_CQT_NPZ.\n";
                return 1;
            }
            std::cerr << "[whale_cli] librosa CQT subprocess via " << librosa_cqt_script << std::endl;
        }
    }

    sao::WhalePipeline pipeline(config, use_fp16);
    std::vector<float> init = audio;

    auto out = pipeline.generate(
        tok.input_ids,
        tok.attention_mask,
        audio,
        init,
        rms_npy,
        cqt_npy,
        latent_total,
        seed,
        steps,
        cfg_scale,
        nullptr,
        dump_controls_dir,
        dump_block_controls_only,
        dump_full_rms_npy,
        dump_full_cqt_npy,
        whale_native_cqt_bases,
        librosa_cqt_script,
        python_for_cqt);

    if (out.empty() && !(dump_block_controls_only && !dump_controls_dir.empty())) {
        std::cerr << "Generation failed (missing whale_dit.onnx or ORT error?)\n";
        return 1;
    }

    if (!out.empty()) {
        int out_samples = static_cast<int>(out.size()) / 2;
        write_wav(output_file, out, config.sample_rate, 2, out_samples);
        std::cout << "Wrote " << output_file << " (" << out_samples << " samples)" << std::endl;
    } else {
        std::cout << "dump-block-controls-only: skipped WAV (controls under " << dump_controls_dir << ")\n";
    }

    if (!timing_json.empty()) {
        write_timing_json(timing_json, pipeline.timing());
        std::cout << "Timing -> " << timing_json << std::endl;
    }

    if (!ref_controls_png.empty() && !out.empty()) {
        std::string helper = ref_controls_helper;
        if (helper.empty())
            helper = find_ref_controls_script(manifest_path);
        if (helper.empty()) {
            std::cerr << "Could not find stable-audio-tools/scripts/whale_ref_controls_cli.py "
                         "(pass --ref-controls-helper PATH)\n";
            return 1;
        }
        std::cout << "Ref vs gen RMS/CQT plot -> " << ref_controls_png << std::endl;
        int pr = run_ref_controls_plot(
            ref_controls_python,
            helper,
            manifest_path,
            ref_wav,
            output_file,
            ref_controls_png,
            latent_total);
        if (pr != 0)
            return 1;
    }

    return 0;
}
