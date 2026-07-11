#include "sao_inference/PingpongSampler.h"
#include "sao_inference/SaosCfgBatch.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>

namespace sao {

namespace {

/// Build a linear schedule from sigma_max → 0 with (steps+1) points.
static std::vector<float> build_linear_sigmas(float sigma_max, int steps)
{
    std::vector<float> t(steps + 1);
    for (int i = 0; i <= steps; ++i) {
        t[i] = sigma_max * (1.0f - static_cast<float>(i) / steps);
    }
    return t;
}

/// Mersenne-Twister based standard normal sample (matches torch.randn semantics).
static std::vector<float> randn_like(size_t n, std::mt19937& rng)
{
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> out(n);
    for (auto& v : out) v = dist(rng);
    return out;
}

} // namespace

std::vector<float> PingpongSampler::sample(
    const ModelFn& model_fn,
    const std::vector<float>& x_init,
    const std::vector<float>& cross_attn_cond,
    const std::vector<float>& global_embed,
    const std::vector<float>& enc_enc_mask,
    const std::vector<float>& inpaint_mask,
    const std::vector<float>& inpaint_masked_input,
    const std::vector<InputAddTensor>& input_add_base,
    int steps,
    float sigma_max,
    float s_T, float s_I,
    int seq_len, int C, int T, int cond_dim)
{
    const size_t CT  = static_cast<size_t>(C) * T;
    const size_t T1  = static_cast<size_t>(T);

    assert(x_init.size()              == CT);
    assert(inpaint_mask.size()        == T1);
    assert(inpaint_masked_input.size()== CT);

    const auto sigmas = build_linear_sigmas(sigma_max, steps);

    std::mt19937 rng(std::random_device{}());
    std::vector<float> x = x_init;

    for (int step = 0; step < steps; ++step) {
        const float t_cur  = sigmas[step];
        const float t_next = sigmas[step + 1];

        // 1. Apply inpaint conditioning: noise context region to current sigma.
        //    x = x*(1-mask) + (inpaint_masked_input*(1-t_cur) + randn*t_cur)*mask
        {
            auto noise = randn_like(CT, rng);
            for (size_t ch = 0; ch < static_cast<size_t>(C); ++ch) {
                for (size_t fr = 0; fr < T1; ++fr) {
                    const size_t idx = ch * T1 + fr;
                    const float  m   = inpaint_mask[fr];  // mask is (1,T) or (T,)
                    const float  ci  = inpaint_masked_input[idx];
                    const float  noised = ci * (1.0f - t_cur) + noise[idx] * t_cur;
                    x[idx] = x[idx] * (1.0f - m) + noised * m;
                }
            }
        }

        // 2. Build double-CFG B=3 batch from single-sample inputs
        std::vector<float> x3, t3, cross3, glob3, enc3;
        std::vector<InputAddTensor> input_add3;

        // Assemble input_add for this step: inpaint_mask + inpaint_masked_input + others
        std::vector<InputAddTensor> full_input_add;
        full_input_add.reserve(2 + input_add_base.size());
        {
            InputAddTensor im;
            im.name     = "inpaint_mask";
            im.channels = 1;
            im.data.resize(T1);
            std::memcpy(im.data.data(), inpaint_mask.data(), T1 * sizeof(float));
            full_input_add.push_back(std::move(im));

            InputAddTensor ii;
            ii.name     = "inpaint_masked_input";
            ii.channels = C;
            ii.data.resize(CT);
            std::memcpy(ii.data.data(), inpaint_masked_input.data(), CT * sizeof(float));
            full_input_add.push_back(std::move(ii));
        }
        for (const auto& a : input_add_base) full_input_add.push_back(a);

        SaosCfgBatch::build_b3_batch(
            x, {t_cur}, cross_attn_cond, global_embed, enc_enc_mask,
            full_input_add,
            C, T, seq_len, cond_dim,
            x3, t3, cross3, glob3, enc3, input_add3);

        // 3. Run model with B=3 batch
        auto v3 = model_fn(x3, t3, cross3, glob3, enc3, input_add3,
                           seq_len, C, T, cond_dim);

        // 4. Combine double-CFG
        auto v = SaosCfgBatch::combine_double_cfg(v3, C, T, s_T, s_I);

        // 5. Euler step: denoised = x - t_cur * v
        //               x_next   = (1-t_next)*denoised + t_next*randn
        {
            auto noise = randn_like(CT, rng);
            for (size_t i = 0; i < CT; ++i) {
                const float denoised = x[i] - t_cur * v[i];
                x[i] = (1.0f - t_next) * denoised + t_next * noise[i];
            }
        }

        std::cout << "[PingpongSampler] step " << step + 1 << "/" << steps
                  << " t=" << t_cur << " -> t_next=" << t_next << std::endl;
    }

    // Final: restore context from inpaint_masked_input (mask=1 regions)
    for (size_t ch = 0; ch < static_cast<size_t>(C); ++ch) {
        for (size_t fr = 0; fr < T1; ++fr) {
            const size_t idx = ch * T1 + fr;
            const float  m   = inpaint_mask[fr];
            x[idx] = x[idx] * (1.0f - m) + inpaint_masked_input[idx] * m;
        }
    }

    return x;
}

} // namespace sao
