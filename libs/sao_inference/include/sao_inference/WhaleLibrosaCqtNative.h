#pragma once

#include <complex>
#include <memory>
#include <string>
#include <vector>

namespace sao {

/// Cached loader for ``whale_librosa_cqt_bases.npz``.  Parses the npz once at construction and
/// reuses the in-memory basis matrices on every ``compute()`` call, avoiding repeated disk I/O.
class WhaleNativeCqtContext {
public:
    /// Load and validate the npz file.  Throws ``std::runtime_error`` on failure.
    explicit WhaleNativeCqtContext(const std::string& bases_npz_path);
    ~WhaleNativeCqtContext();

    WhaleNativeCqtContext(const WhaleNativeCqtContext&) = delete;
    WhaleNativeCqtContext& operator=(const WhaleNativeCqtContext&) = delete;
    WhaleNativeCqtContext(WhaleNativeCqtContext&&) noexcept;
    WhaleNativeCqtContext& operator=(WhaleNativeCqtContext&&) noexcept;

    bool valid() const;

    /// Compute librosa-compatible CQT.  Returns row-major ``(128 * latent_frames)`` with layout
    /// ``[bin][time]``, matching the existing ``whale_compute_cqt_native`` output convention.
    /// Returns empty vector on failure.
    std::vector<float> compute(
        const std::vector<float>& mono,
        int sample_rate,
        int hop_length,
        int latent_frames,
        int top_k = 4) const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

/// One-shot convenience wrapper (loads npz from disk each call — prefer ``WhaleNativeCqtContext``
/// for repeated use).
std::vector<float> whale_compute_cqt_native(
    const std::vector<float>& mono,
    int sample_rate,
    int hop_length,
    int latent_frames,
    const std::string& bases_npz_path,
    int top_k = 4);

} // namespace sao
