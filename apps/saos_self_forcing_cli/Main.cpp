/// saos_self_forcing_cli — block-autoregressive SAOS inference using arc-distilled DiT.
///
/// Usage:
///   saos_self_forcing_cli --manifest models/saos_self_forcing/saos_self_forcing_manifest.json \
///       --prompt "orchestral music" --ref-wav audio.wav \
///       --rms-npy rms.npy --cqt-npy cqt.npy --output out.wav \
///       --blocks 10 --cuda

#include "sao_inference/MedianFilter.h"
#include "sao_inference/SaosSelfForcingPipeline.h"
#include "sao_inference/SoxrResample.h"
#include "sao_inference/Tokenizer.h"
#include "sao_inference/WhaleRmsCqt.h"
#include "sao_inference/ZenonPipelineConfig.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// WAV helpers (float32 PCM write)
// ---------------------------------------------------------------------------
static void write_wav(
    const std::string& path,
    const std::vector<float>& audio,
    int sample_rate,
    int num_channels,
    int num_samples)
{
    std::vector<float> interleaved(static_cast<size_t>(num_channels * num_samples));
    for (int s = 0; s < num_samples; ++s)
        for (int c = 0; c < num_channels; ++c) {
            float v = audio[static_cast<size_t>(c * num_samples + s)];
            v = std::max(-1.0f, std::min(1.0f, v));
            interleaved[static_cast<size_t>(s * num_channels + c)] = v;
        }

    const int bps = 4;
    const int data_size = static_cast<int>(interleaved.size()) * bps;

    std::ofstream out(path, std::ios::binary);
    auto ws = [&](const char* s) { out.write(s, 4); };
    auto wi32 = [&](int32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
    auto wi16 = [&](int16_t v) { out.write(reinterpret_cast<const char*>(&v), 2); };

    ws("RIFF");  wi32(36 + data_size);  ws("WAVE");
    ws("fmt ");  wi32(16);  wi16(3 /* IEEE float */);
    wi16(static_cast<int16_t>(num_channels));
    wi32(sample_rate);
    wi32(sample_rate * num_channels * bps);
    wi16(static_cast<int16_t>(num_channels * bps));
    wi16(static_cast<int16_t>(bps * 8));
    ws("data");  wi32(data_size);
    out.write(reinterpret_cast<const char*>(interleaved.data()),
              static_cast<std::streamsize>(data_size));

    std::cout << "[saos_self_forcing_cli] Wrote " << path
              << " (" << num_samples << " samples, " << num_channels << "ch)\n";
}

static std::vector<float> read_wav_planar(const std::string& path, int& sr_out, int& n_out)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "Cannot open: " << path << "\n"; return {}; }
    char riff[12];
    f.read(riff, 12);
    if (std::strncmp(riff, "RIFF", 4) || std::strncmp(riff + 8, "WAVE", 4)) {
        std::cerr << "Not a RIFF/WAVE: " << path << "\n"; return {};
    }
    uint16_t fmt = 0, ch = 0, bits = 16;
    uint32_t sr = 0;
    while (f) {
        char cid[4];
        f.read(cid, 4);
        if (!f) break;
        uint32_t sz;
        f.read(reinterpret_cast<char*>(&sz), 4);
        if (!std::strncmp(cid, "fmt ", 4)) {
            f.read(reinterpret_cast<char*>(&fmt), 2);
            f.read(reinterpret_cast<char*>(&ch), 2);
            f.read(reinterpret_cast<char*>(&sr), 4);
            uint32_t _br; uint16_t _ba;
            f.read(reinterpret_cast<char*>(&_br), 4);
            f.read(reinterpret_cast<char*>(&_ba), 2);
            f.read(reinterpret_cast<char*>(&bits), 2);
            if (sz > 16) f.seekg(sz - 16, std::ios::cur);
        } else if (!std::strncmp(cid, "data", 4)) {
            sr_out = static_cast<int>(sr);
            int total = static_cast<int>(sz) / (bits / 8 * ch);
            n_out = total;
            std::vector<float> planar(static_cast<size_t>(2 * total));
            if (fmt == 3 && bits == 32) {
                std::vector<float> interleaved(static_cast<size_t>(ch * total));
                f.read(reinterpret_cast<char*>(interleaved.data()), sz);
                for (int s = 0; s < total; ++s)
                    for (int c = 0; c < std::min((int)ch, 2); ++c)
                        planar[static_cast<size_t>(c * total + s)] =
                            interleaved[static_cast<size_t>(s * ch + c)];
                if (ch == 1)
                    for (int s = 0; s < total; ++s)
                        planar[static_cast<size_t>(total + s)] = planar[static_cast<size_t>(s)];
            } else if (fmt == 1 && bits == 16) {
                std::vector<int16_t> pcm(static_cast<size_t>(ch * total));
                f.read(reinterpret_cast<char*>(pcm.data()), sz);
                for (int s = 0; s < total; ++s)
                    for (int c = 0; c < std::min((int)ch, 2); ++c)
                        planar[static_cast<size_t>(c * total + s)] =
                            static_cast<float>(pcm[static_cast<size_t>(s * ch + c)]) / 32768.f;
                if (ch == 1)
                    for (int s = 0; s < total; ++s)
                        planar[static_cast<size_t>(total + s)] = planar[static_cast<size_t>(s)];
            } else {
                std::cerr << "Unsupported WAV fmt/bits: " << fmt << "/" << bits << "\n";
                return {};
            }
            return planar;
        } else {
            f.seekg(sz, std::ios::cur);
        }
    }
    return {};
}

static std::vector<float> resample_planar(const std::vector<float>& in,
    int n_in, int sr_in, int /*n_out*/, int sr_out)
{
    if (sr_in == sr_out) return in;
    return sao::soxr_resample_planar(in, n_in, sr_in, sr_out, 2);
}

// ---------------------------------------------------------------------------
// Usage
// ---------------------------------------------------------------------------
static void print_usage(const char* prog)
{
    std::cerr << "Usage: " << prog << " [options]\n"
              << "  --manifest FILE       Path to saos_self_forcing_manifest.json (REQUIRED)\n"
              << "  --prompt TEXT         Text prompt (default: \"orchestral music\")\n"
              << "  --ref-wav FILE        Reference audio WAV for RMS/CQT controls (REQUIRED)\n"
              << "  --rms-npy FILE        Precomputed RMS controls (.npy, shape (T,) or (1,T))\n"
              << "  --cqt-npy FILE        Precomputed CQT controls (.npy, shape (128,T))\n"
              << "  --blocks N            Number of blocks to generate (default: 10)\n"
              << "  --output FILE         Output WAV (default: output_saos_self_forcing.wav)\n"
              << "  --seed N              RNG seed (default: 42)\n"
              << "  --cuda                CUDA execution provider for ORT\n"
              << "  --verbose             Verbose logging\n"
              << "\nNote: each block produces ~"
                 "block_size * downsampling_ratio / sample_rate s of audio\n"
                 "      (default 10 * 2048 / 44100 ≈ 0.46 s per block).\n";
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, char* argv[])
{
    std::string manifest_path;
    std::string prompt = "orchestral music";
    std::string ref_wav;
    std::string rms_npy;
    std::string cqt_npy;
    std::string output_file = "output_saos_self_forcing.wav";
    int num_blocks = 10;
    uint32_t seed = 42;
    bool use_cuda = false;
    bool verbose = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--manifest" && i + 1 < argc)      manifest_path = argv[++i];
        else if (arg == "--prompt"   && i + 1 < argc) prompt       = argv[++i];
        else if (arg == "--ref-wav"  && i + 1 < argc) ref_wav      = argv[++i];
        else if (arg == "--rms-npy"  && i + 1 < argc) rms_npy      = argv[++i];
        else if (arg == "--cqt-npy"  && i + 1 < argc) cqt_npy      = argv[++i];
        else if (arg == "--blocks"   && i + 1 < argc) num_blocks   = std::stoi(argv[++i]);
        else if (arg == "--output"   && i + 1 < argc) output_file  = argv[++i];
        else if (arg == "--seed"     && i + 1 < argc) seed         = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--cuda")                      use_cuda     = true;
        else if (arg == "--verbose")                   verbose      = true;
        else if (arg == "--help" || arg == "-h") { print_usage(argv[0]); return 0; }
        else { std::cerr << "Unknown argument: " << arg << "\n"; print_usage(argv[0]); return 1; }
    }

    if (manifest_path.empty() || ref_wav.empty()) {
        std::cerr << "--manifest and --ref-wav are required\n";
        print_usage(argv[0]);
        return 1;
    }

    // --- Load config
    auto config = sao::ZenonPipelineConfig::load(manifest_path);
    config.use_cuda   = use_cuda;
    config.use_coreml = false;

    // --- Verify ONNX files
    for (const auto& [label, path] : std::initializer_list<std::pair<std::string,std::string>>{
        {"dit_prefill", config.dit_prefill_onnx_path},
        {"dit_decode",  config.dit_decode_onnx_path},
        {"t5_encoder",  config.t5_onnx_path},
        {"vae_decoder", config.vae_decoder_onnx_path}
    }) {
        if (path.empty() || !fs::exists(path)) {
            std::cerr << "Missing " << label << " ONNX: " << path << "\n"
                      << "Run: cd stable-audio-tools && python scripts/export_saos_self_forcing_dit.py \\\n"
                      << "       --config stable_audio_tools/configs/model_configs/txt2audio/"
                         "saos_enc_dec_rms_cqt_unmask230_self_forcing.json \\\n"
                      << "       --ckpt <epoch>.ckpt --out-dir ../models/saos_self_forcing\n";
            return 1;
        }
    }

    const int W   = config.latent_length;          // 240
    const int blk = config.block_size;             // 10
    const int ctx = config.context_size;           // 230
    const int ds  = config.downsampling_ratio;     // 2048
    const int sr  = config.sample_rate;            // 44100

    // --- Load and resample ref audio
    int ref_sr = 0, ref_n = 0;
    auto ref_audio = read_wav_planar(ref_wav, ref_sr, ref_n);
    if (ref_audio.empty()) return 1;
    if (ref_sr != sr) {
        int ref_n_rs = static_cast<int>(
            std::llround(static_cast<double>(ref_n) * static_cast<double>(sr) / static_cast<double>(ref_sr)));
        ref_audio = resample_planar(ref_audio, ref_n, ref_sr, ref_n_rs, sr);
        ref_n = ref_n_rs;
        ref_sr = sr;
    }

    // --- Reference timeline length:
    //   ref_T   = number of latent frames the reference covers (in time-aligned domain).
    //             At block b, the model generates ref-frame indices [b*blk .. b*blk+blk-1].
    //   ref_audio_n = number of audio samples whose RMS we need to compute (= ref_T * ds).
    // We size ref_T so that the LAST block's decoder frames are still inside the reference.
    const int ref_T       = num_blocks * blk;
    const int ref_audio_n = ref_T * ds;

    // Pad/trim ref audio to ref_audio_n (so we can extract ref_T latent frames of RMS)
    if (ref_n < ref_audio_n) {
        ref_audio.resize(static_cast<size_t>(2 * ref_audio_n), 0.0f);
        ref_n = ref_audio_n;
    }

    // --- Compute or load RMS controls
    // Use the a_weighted_gpu-style 16 kHz extraction that matches the SAOS training pipeline.
    std::vector<float> rms_full;
    if (!rms_npy.empty()) {
        rms_full = sao::whale_load_rms_npy(rms_npy, ref_T,
                                            config.rms_pass_through_min);
        std::cout << "[saos_self_forcing_cli] RMS loaded from " << rms_npy << "\n";
    } else {
        std::vector<float> ref_mono(static_cast<size_t>(ref_audio_n));
        for (int i = 0; i < ref_audio_n; ++i) {
            float L = ref_audio[static_cast<size_t>(i)];
            float R = ref_audio[static_cast<size_t>(ref_n + i)];
            ref_mono[static_cast<size_t>(i)] = 0.5f * (L + R);
        }
        rms_full = sao::whale_extract_rms_a_weighted_16k(ref_mono, sr, ref_T, config.rms_use_global_db_floor);
        std::cout << "[saos_self_forcing_cli] RMS computed (a_weighted_16k, T=" << rms_full.size() << ")\n";
    }

    // --- Load CQT controls
    std::vector<float> cqt_full;
    if (!cqt_npy.empty()) {
        cqt_full = sao::whale_load_cqt_npy(cqt_npy, ref_T);
        std::cout << "[saos_self_forcing_cli] CQT loaded from " << cqt_npy << "\n";
    } else {
        std::cerr << "[saos_self_forcing_cli] Warning: no --cqt-npy provided; using zeros for CQT\n";
        cqt_full.assign(static_cast<size_t>(128 * ref_T), 0.0f);
    }

    // Pad controls to ref_T if extraction returned shorter (e.g. silent/short ref)
    if (static_cast<int>(rms_full.size()) < ref_T)
        rms_full.resize(static_cast<size_t>(ref_T), config.rms_pass_through_min);
    if (static_cast<int>(cqt_full.size()) < 128 * ref_T)
        cqt_full.resize(static_cast<size_t>(128 * ref_T), config.cqt_pass_through_min);

    // --- Tokenize
    std::string tokenizer_dir = config.t5_onnx_path;
    {
        auto slash = tokenizer_dir.rfind('/');
        if (slash != std::string::npos) tokenizer_dir = tokenizer_dir.substr(0, slash);
    }
    sao::Tokenizer tokenizer(tokenizer_dir + "/t5_tokenizer.model", 64);
    auto tok = tokenizer.tokenize(prompt);

    // --- Build pipeline
    sao::SaosSelfForcingPipeline pipeline(config);
    pipeline.set_verbose(verbose);

    // --- Generate num_blocks blocks
    std::vector<std::vector<float>> block_audios;
    block_audios.reserve(static_cast<size_t>(num_blocks));
    std::vector<float> carry;

    for (int b = 0; b < num_blocks; ++b) {
        // Window-to-reference alignment (matches Python `generate_diffusion_cond_blockar_test`):
        //   * Block b generates reference frames [b*blk .. b*blk+blk-1].
        //   * The DiT control window is laid out as [past_ctx (length=ctx) | future_blk (length=blk)].
        //   * Window position i corresponds to reference index (b*blk + i - ctx).
        // For block 0 the past region is entirely out of range and stays at the
        // pass-through minimum (≈ silence). For later blocks the past slides in
        // earlier reference frames — exactly what the model was trained on.
        const int gen_start = b * blk;
        const int win_start = gen_start - ctx;

        std::vector<float> rms_win(W, config.rms_pass_through_min);
        std::vector<float> cqt_win(128 * W, config.cqt_pass_through_min);
        for (int i = 0; i < W; ++i) {
            const int r = win_start + i;
            if (r >= 0 && r < ref_T) {
                rms_win[static_cast<size_t>(i)] = rms_full[static_cast<size_t>(r)];
                for (int c = 0; c < 128; ++c)
                    cqt_win[static_cast<size_t>(c * W + i)] =
                        cqt_full[static_cast<size_t>(c * ref_T + r)];
            }
        }

        // Apply median filter (matches Python eval PassThroughConditioner, kernel=7)
        sao::median_filter_1d(rms_win, W, 1, 7);
        sao::median_filter_1d(cqt_win, W, 128, 7);

        std::cout << "[saos_self_forcing_cli] Block " << b + 1 << "/" << num_blocks
                  << "  gen_ref=[" << gen_start << "," << gen_start + blk << ")"
                  << "  carry=" << (carry.empty() ? "cold" : "warm") << std::endl;

        const std::vector<float>* carry_in = carry.empty() ? nullptr : &carry;
        std::vector<float> new_carry;
        auto block_audio = pipeline.generate_single_block(
            tok.input_ids, tok.attention_mask,
            rms_win, cqt_win,
            seed + static_cast<uint32_t>(b),
            config.cfg_scale, config.input_add_cfg_scale,
            carry_in, &new_carry);
        carry = std::move(new_carry);

        if (block_audio.empty()) {
            std::cerr << "[saos_self_forcing_cli] Block " << b + 1 << " failed\n";
            return 1;
        }
        block_audios.push_back(std::move(block_audio));
    }

    // Assemble planar stereo output
    const int blk_samples   = blk * ds;
    const int total_out_samples = num_blocks * blk_samples;
    std::vector<float> final_audio(static_cast<size_t>(2 * total_out_samples), 0.0f);
    for (int b = 0; b < num_blocks; ++b) {
        const auto& ba = block_audios[static_cast<size_t>(b)];
        const int n = static_cast<int>(ba.size()) / 2;
        for (int ch = 0; ch < 2; ++ch)
            std::memcpy(final_audio.data() + ch * total_out_samples + b * blk_samples,
                        ba.data() + ch * n,
                        static_cast<size_t>(std::min(n, blk_samples)) * sizeof(float));
    }

    write_wav(output_file, final_audio, sr, 2, total_out_samples);
    return 0;
}
