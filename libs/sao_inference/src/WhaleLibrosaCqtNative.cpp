#include "sao_inference/WhaleLibrosaCqtNative.h"

#include <cnpy.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

extern "C" {
#include <soxr.h>
}

namespace sao {

namespace {

constexpr double PI_D = 3.141592653589793238462643383279502884;

/// Cooley–Tukey radix-2, **double** twiddle/accumulation — closer to SciPy/NumPy FFT than float radix-2.
static void fft_radix2_inplace_d(std::vector<std::complex<double>>& a, bool inverse)
{
    const size_t n = a.size();
    if (n <= 1)
        return;
    size_t j = 0;
    for (size_t i = 1; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j)
            std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = (inverse ? 2.0 : -2.0) * PI_D / static_cast<double>(len);
        std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (size_t jj = 0; jj < len / 2; ++jj) {
                std::complex<double> u = a[i + jj];
                std::complex<double> v = a[i + jj + len / 2] * w;
                a[i + jj] = u + v;
                a[i + jj + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
    if (inverse) {
        const double inv_n = 1.0 / static_cast<double>(n);
        for (auto& z : a)
            z *= inv_n;
    }
}

/// Librosa STFT with ``center=True``, ``pad_mode=constant``, Hann window replaced by ``window`` (here all-ones).
/// Matches ``util.frame`` on ``np.pad(y,(n_fft//2,n_fft//2))`` for long signals (whale geometry).
static void stft_ones_window(
    const float* y,
    size_t n,
    int n_fft,
    int hop_length,
    std::vector<std::complex<float>>& D,
    int& n_frames_out,
    int& n_freq_out)
{
    const int half = n_fft / 2;
    const size_t padded = n + static_cast<size_t>(n_fft);
    std::vector<float> yp(padded, 0.0f);
    std::memcpy(yp.data() + half, y, n * sizeof(float));

    if (static_cast<int>(padded) < n_fft) {
        n_frames_out = 0;
        n_freq_out = 0;
        D.clear();
        return;
    }
    n_frames_out = (static_cast<int>(padded) - n_fft) / hop_length + 1;
    n_freq_out = n_fft / 2 + 1;
    D.resize(static_cast<size_t>(n_freq_out * n_frames_out));

    std::vector<std::complex<double>> buf(static_cast<size_t>(n_fft));
    for (int t = 0; t < n_frames_out; ++t) {
        size_t start = static_cast<size_t>(t * hop_length);
        for (int i = 0; i < n_fft; ++i)
            buf[static_cast<size_t>(i)] =
                std::complex<double>(static_cast<double>(yp[start + static_cast<size_t>(i)]), 0.0);
        fft_radix2_inplace_d(buf, false);
        for (int f = 0; f < n_freq_out; ++f) {
            const auto& z = buf[static_cast<size_t>(f)];
            D[static_cast<size_t>(f) + static_cast<size_t>(n_freq_out) * static_cast<size_t>(t)] =
                std::complex<float>(static_cast<float>(z.real()), static_cast<float>(z.imag()));
        }
    }
}

static std::vector<float> resample_halve_soxr_hq(const float* y, size_t n)
{
    if (n == 0)
        return {};
    const size_t olen = static_cast<size_t>(std::ceil(static_cast<double>(n) * 0.5));
    std::vector<float> out(olen);
    size_t odone = 0;
    soxr_io_spec_t io_spec;
    io_spec.itype = SOXR_FLOAT32_I;
    io_spec.otype = SOXR_FLOAT32_I;
    io_spec.scale = 1.0;
    io_spec.e = nullptr;
    io_spec.flags = 0;
    soxr_quality_spec_t q_spec = soxr_quality_spec(SOXR_HQ, 0);
    soxr_error_t err = soxr_oneshot(
        2.0,
        1.0,
        1u,
        y,
        n,
        nullptr,
        out.data(),
        olen,
        &odone,
        &io_spec,
        &q_spec,
        nullptr);
    if (err != nullptr) {
        std::cerr << "[whale_compute_cqt_native] soxr_oneshot: " << soxr_strerror(err) << std::endl;
        return {};
    }
    out.resize(odone);
    const float gain = 1.0f / std::sqrt(0.5f);
    for (float& v : out)
        v *= gain;
    return out;
}

/// ``out[i,t] = sum_k basis[i,k] * D[k,t]`` — accumulate in **double** (matches NumPy matmul
/// stability better than float) then store float32.
static void complex_basis_project(
    const float* basis_re,
    const float* basis_im,
    int n_row,
    int n_freq,
    const std::complex<float>* D,
    int n_frames,
    std::vector<std::complex<float>>& out)
{
    out.resize(static_cast<size_t>(n_row * n_frames));
    for (int i = 0; i < n_row; ++i) {
        for (int t = 0; t < n_frames; ++t) {
            double acc_re = 0.0;
            double acc_im = 0.0;
            for (int k = 0; k < n_freq; ++k) {
                const double br = static_cast<double>(basis_re[i * n_freq + k]);
                const double bi = static_cast<double>(basis_im[i * n_freq + k]);
                const std::complex<float>& dk = D[static_cast<size_t>(k) + static_cast<size_t>(n_freq) * static_cast<size_t>(t)];
                const double dr = static_cast<double>(dk.real());
                const double di = static_cast<double>(dk.imag());
                acc_re += br * dr - bi * di;
                acc_im += br * di + bi * dr;
            }
            out[static_cast<size_t>(i) * static_cast<size_t>(n_frames) + static_cast<size_t>(t)] =
                std::complex<float>(static_cast<float>(acc_re), static_cast<float>(acc_im));
        }
    }
}

struct OctaveCqtResp {
    int n_row = 0;
    int n_frames = 0;
    std::vector<std::complex<float>> flat;
};

static void trim_stack_librosa(
    const std::vector<OctaveCqtResp>& vqt_resp,
    int n_bins,
    int min_t,
    std::vector<std::complex<float>>& cqt_out)
{
    cqt_out.assign(static_cast<size_t>(n_bins * min_t), std::complex<float>(0.0f, 0.0f));
    int end = n_bins;
    for (const auto& oc : vqt_resp) {
        const int n_oct = oc.n_row;
        if (n_oct <= 0)
            continue;
        if (end < n_oct) {
            for (int r = 0; r < end; ++r) {
                const int src_row = n_oct - end + r;
                for (int t = 0; t < min_t; ++t) {
                    cqt_out[static_cast<size_t>(r) * static_cast<size_t>(min_t) + static_cast<size_t>(t)] =
                        oc.flat[static_cast<size_t>(src_row) * static_cast<size_t>(oc.n_frames)
                                + static_cast<size_t>(t)];
                }
            }
        } else {
            const int dst_lo = end - n_oct;
            for (int r = 0; r < n_oct; ++r) {
                for (int t = 0; t < min_t; ++t) {
                    cqt_out[static_cast<size_t>(dst_lo + r) * static_cast<size_t>(min_t)
                            + static_cast<size_t>(t)] =
                        oc.flat[static_cast<size_t>(r) * static_cast<size_t>(oc.n_frames)
                                + static_cast<size_t>(t)];
                }
            }
        }
        end -= n_oct;
    }
}

static void apply_topk_rows(
    float* mag,
    int n_frames,
    int n_bins,
    int top_k)
{
    std::vector<float> row(static_cast<size_t>(n_bins));
    std::vector<int> idx(static_cast<size_t>(n_bins));
    const int kk = std::max(1, std::min(top_k, n_bins));
    for (int t = 0; t < n_frames; ++t) {
        float* rowp = mag + t * n_bins;
        std::iota(idx.begin(), idx.end(), 0);
        // Strict weak ordering: larger magnitude first; tie-break lower bin index (deterministic).
        std::partial_sort(
            idx.begin(),
            idx.begin() + kk,
            idx.end(),
            [&](int a, int b) {
                const float ma = rowp[a];
                const float mb = rowp[b];
                if (ma != mb)
                    return ma > mb;
                return a < b;
            });
        std::fill(rowp, rowp + n_bins, 0.0f);
        for (int k = 0; k < kk; ++k)
            rowp[idx[static_cast<size_t>(k)]] = 1.0f;
    }
}

} // namespace

// ─── WhaleNativeCqtContext ─────────────────────────────────────────────────────

struct OctaveBasis {
    int n_row = 0;
    int n_freq = 0;
    int n_fft = 0;
    int my_hop = 0;
    std::vector<float> basis_re;
    std::vector<float> basis_im;
};

struct WhaleNativeCqtContext::Impl {
    double file_sr = 0.0;
    int hop_initial = 0;
    int n_bins = 0;
    int bins_per_octave = 0;
    int n_octaves = 0;
    bool do_scale = false;
    std::vector<double> lengths;
    std::vector<OctaveBasis> octaves;
    bool is_valid = false;
};

WhaleNativeCqtContext::WhaleNativeCqtContext(const std::string& bases_npz_path)
    : m_impl(std::make_unique<Impl>())
{
    constexpr int kBins = 128;
    constexpr int kBpo = 12;

    if (!std::ifstream(bases_npz_path).good()) {
        std::cerr << "[WhaleNativeCqtContext] missing bases npz: " << bases_npz_path << std::endl;
        return;
    }

    cnpy::npz_t npz;
    try {
        npz = cnpy::npz_load(bases_npz_path);
    } catch (const std::exception& e) {
        std::cerr << "[WhaleNativeCqtContext] npz_load: " << e.what() << std::endl;
        return;
    }

    auto get_arr = [&](const char* key) -> cnpy::NpyArray {
        auto it = npz.find(key);
        if (it == npz.end()) {
            std::cerr << "[WhaleNativeCqtContext] missing key " << key << std::endl;
            return {};
        }
        return it->second;
    };
    auto read_i64 = [](const cnpy::NpyArray& a) -> int64_t {
        if (a.word_size == 8 && a.data_holder && !a.data_holder->empty())
            return *reinterpret_cast<const int64_t*>(&(*a.data_holder)[0]);
        return int64_t{0};
    };

    auto a_sr = get_arr("sr");
    auto a_hop = get_arr("hop_initial");
    auto a_nb = get_arr("n_bins");
    auto a_bpo = get_arr("bins_per_octave");
    auto a_noct = get_arr("n_octaves");
    auto a_len = get_arr("lengths");
    auto a_scale = get_arr("scale");

    if (a_sr.word_size < 8 || a_sr.num_vals < 1 || a_hop.shape.size() != 1 || a_hop.num_vals < 1)
        return;

    m_impl->file_sr = a_sr.data<double>()[0];
    m_impl->hop_initial = static_cast<int>(read_i64(a_hop));
    m_impl->n_bins = static_cast<int>(read_i64(a_nb));
    m_impl->bins_per_octave = static_cast<int>(read_i64(a_bpo));
    m_impl->n_octaves = static_cast<int>(read_i64(a_noct));
    m_impl->do_scale = a_scale.num_vals >= 1 && a_scale.data<signed char>() != nullptr
        && a_scale.data<signed char>()[0] != 0;

    if (m_impl->n_bins != kBins || m_impl->bins_per_octave != kBpo) {
        std::cerr << "[WhaleNativeCqtContext] npz bins mismatch\n";
        return;
    }

    const double* lengths_d = a_len.data<double>();
    if (a_len.shape.size() != 1 || static_cast<int>(a_len.shape[0]) != kBins)
        return;
    m_impl->lengths.assign(lengths_d, lengths_d + kBins);

    m_impl->octaves.reserve(static_cast<size_t>(m_impl->n_octaves));
    int cur_hop = m_impl->hop_initial;
    for (int oi = 0; oi < m_impl->n_octaves; ++oi) {
        std::string pfx = "oct" + std::to_string(oi) + "_";
        auto ar = get_arr((pfx + "re").c_str());
        auto ai = get_arr((pfx + "im").c_str());
        auto a_nf = get_arr((pfx + "n_freq").c_str());
        auto a_nr = get_arr((pfx + "n_rows").c_str());
        auto a_nfft = get_arr((pfx + "n_fft").c_str());
        auto a_mhop = get_arr((pfx + "my_hop").c_str());
        if (ar.word_size != 4 || ai.word_size != 4)
            return;

        OctaveBasis ob;
        ob.n_row = static_cast<int>(read_i64(a_nr));
        ob.n_freq = static_cast<int>(read_i64(a_nf));
        ob.n_fft = static_cast<int>(read_i64(a_nfft));
        ob.my_hop = static_cast<int>(read_i64(a_mhop));

        if (ob.my_hop != cur_hop) {
            std::cerr << "[WhaleNativeCqtContext] hop mismatch at octave " << oi << std::endl;
            return;
        }

        const size_t re_sz = static_cast<size_t>(ob.n_row) * static_cast<size_t>(ob.n_freq);
        ob.basis_re.assign(ar.data<float>(), ar.data<float>() + re_sz);
        ob.basis_im.assign(ai.data<float>(), ai.data<float>() + re_sz);
        m_impl->octaves.push_back(std::move(ob));

        if (cur_hop % 2 == 0)
            cur_hop /= 2;
    }

    m_impl->is_valid = true;
    std::cout << "[WhaleNativeCqtContext] Loaded " << m_impl->n_octaves << " octaves from " << bases_npz_path << std::endl;
}

WhaleNativeCqtContext::~WhaleNativeCqtContext() = default;
WhaleNativeCqtContext::WhaleNativeCqtContext(WhaleNativeCqtContext&&) noexcept = default;
WhaleNativeCqtContext& WhaleNativeCqtContext::operator=(WhaleNativeCqtContext&&) noexcept = default;

bool WhaleNativeCqtContext::valid() const { return m_impl && m_impl->is_valid; }

std::vector<float> WhaleNativeCqtContext::compute(
    const std::vector<float>& mono,
    int sample_rate,
    int hop_length,
    int latent_frames,
    int top_k) const
{
    constexpr int kBins = 128;
    const int kTopK = std::max(1, std::min(top_k, kBins));

    if (!valid() || mono.empty() || latent_frames <= 0 || hop_length <= 0)
        return {};

    if (std::abs(m_impl->file_sr - static_cast<double>(sample_rate)) > 1.0
        || m_impl->hop_initial != hop_length) {
        std::cerr << "[WhaleNativeCqtContext::compute] sr/hop mismatch\n";
        return {};
    }

    std::vector<float> my_y = mono;
    int my_hop = hop_length;

    std::vector<OctaveCqtResp> vqt_resp;
    vqt_resp.reserve(m_impl->octaves.size());
    int min_cols = 1000000000;

    for (int oi = 0; oi < m_impl->n_octaves; ++oi) {
        const auto& ob = m_impl->octaves[static_cast<size_t>(oi)];

        std::vector<std::complex<float>> D;
        int nf = 0, nt = 0;
        stft_ones_window(my_y.data(), my_y.size(), ob.n_fft, my_hop, D, nt, nf);
        if (nf != ob.n_freq || nt <= 0) {
            std::cerr << "[WhaleNativeCqtContext::compute] STFT shape mismatch at octave " << oi << "\n";
            return {};
        }

        std::vector<std::complex<float>> resp;
        complex_basis_project(ob.basis_re.data(), ob.basis_im.data(), ob.n_row, ob.n_freq, D.data(), nt, resp);
        OctaveCqtResp oc;
        oc.n_row = ob.n_row;
        oc.n_frames = nt;
        oc.flat = std::move(resp);
        vqt_resp.push_back(std::move(oc));
        min_cols = std::min(min_cols, nt);

        if (my_hop % 2 == 0) {
            my_hop /= 2;
            my_y = resample_halve_soxr_hq(my_y.data(), my_y.size());
            if (my_y.empty())
                return {};
        }
    }

    const int max_col = min_cols;
    std::vector<std::complex<float>> V;
    trim_stack_librosa(vqt_resp, kBins, max_col, V);

    if (static_cast<int>(V.size()) != kBins * max_col)
        return {};

    if (m_impl->do_scale) {
        for (int b = 0; b < kBins; ++b) {
            const double invl = 1.0 / std::sqrt(m_impl->lengths[static_cast<size_t>(b)]);
            for (int t = 0; t < max_col; ++t) {
                auto& z = V[static_cast<size_t>(b) * static_cast<size_t>(max_col) + static_cast<size_t>(t)];
                z = std::complex<float>(
                    static_cast<float>(static_cast<double>(z.real()) * invl),
                    static_cast<float>(static_cast<double>(z.imag()) * invl));
            }
        }
    }

    std::vector<float> mag(static_cast<size_t>(max_col * kBins));
    for (int t = 0; t < max_col; ++t) {
        for (int b = 0; b < kBins; ++b) {
            const std::complex<float>& z = V[static_cast<size_t>(b) * static_cast<size_t>(max_col) + static_cast<size_t>(t)];
            const double mr = static_cast<double>(z.real());
            const double mi = static_cast<double>(z.imag());
            mag[static_cast<size_t>(t) * static_cast<size_t>(kBins) + static_cast<size_t>(b)] =
                static_cast<float>(std::hypot(mr, mi));
        }
    }

    apply_topk_rows(mag.data(), max_col, kBins, kTopK);

    std::vector<float> out(static_cast<size_t>(kBins * latent_frames), 0.0f);
    const int copy_frames = std::min(latent_frames, max_col);
    for (int t = 0; t < copy_frames; ++t) {
        for (int b = 0; b < kBins; ++b) {
            out[static_cast<size_t>(b) * static_cast<size_t>(latent_frames) + static_cast<size_t>(t)] =
                mag[static_cast<size_t>(t) * static_cast<size_t>(kBins) + static_cast<size_t>(b)];
        }
    }
    return out;
}

// ─── Legacy one-shot wrapper ───────────────────────────────────────────────────

std::vector<float> whale_compute_cqt_native(
    const std::vector<float>& mono,
    int sample_rate,
    int hop_length,
    int latent_frames,
    const std::string& bases_npz_path,
    int top_k)
{
    WhaleNativeCqtContext ctx(bases_npz_path);
    if (!ctx.valid())
        return {};
    return ctx.compute(mono, sample_rate, hop_length, latent_frames, top_k);
}

} // namespace sao
