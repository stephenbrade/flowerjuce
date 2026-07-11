#include "sao_inference/DitSelfForcingModel.h"
#include <cassert>
#include <chrono>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace sao {

namespace {

/// Names of the 9 standard ONNX inputs (same for prefill and decode).
static const char* k_standard_inputs[] = {
    "x", "t", "cross_attn_cond", "global_embed", "enc_enc_mask",
    "inpaint_mask", "inpaint_masked_input", "rms", "cqt"
};

} // namespace

DitSelfForcingModel::DitSelfForcingModel(
    const std::string& prefill_onnx_path,
    const std::string& decode_onnx_path,
    int depth,
    int context_size,
    int t5_len,
    int kv_heads,
    int head_dim,
    bool use_cuda)
    : m_prefill_model(prefill_onnx_path, use_cuda)
    , m_decode_model(decode_onnx_path, use_cuda)
    , m_depth(depth)
    , m_context_size(context_size)
    , m_t5_len(t5_len)
    , m_kv_heads(kv_heads)
    , m_head_dim(head_dim)
{
    std::cout << "[DitSelfForcingModel] Loaded prefill from " << prefill_onnx_path << std::endl;
    std::cout << "[DitSelfForcingModel] Loaded decode  from " << decode_onnx_path << std::endl;
    std::cout << "[DitSelfForcingModel] depth=" << depth
              << " context_size=" << context_size
              << " t5_len=" << t5_len
              << " kv_heads=" << kv_heads
              << " head_dim=" << head_dim << std::endl;

    // Pre-build cache input name strings (reused on every decode call)
    m_sa_k_names.resize(depth);
    m_sa_v_names.resize(depth);
    m_xa_k_names.resize(depth);
    m_xa_v_names.resize(depth);
    for (int i = 0; i < depth; ++i) {
        m_sa_k_names[i] = "sa_cache_k_" + std::to_string(i);
        m_sa_v_names[i] = "sa_cache_v_" + std::to_string(i);
        m_xa_k_names[i] = "xa_cache_k_" + std::to_string(i);
        m_xa_v_names[i] = "xa_cache_v_" + std::to_string(i);
    }
}

void DitSelfForcingModel::clear_cache()
{
    m_sa_cache.clear();
    m_xa_cache.clear();
    m_sa_cache_shape.clear();
    m_xa_cache_shape.clear();
    m_encoder_output.clear();
}

// ---------------------------------------------------------------------------
// Internal helper: build and run ORT inputs for either the prefill or decode ONNX.
// For decode, appends the KV-cache tensors (m_sa_cache + m_xa_cache) as inputs.
// ---------------------------------------------------------------------------
std::vector<Ort::Value> DitSelfForcingModel::m_run_forward(
    OnnxModel& model,
    const std::vector<float>& x,
    const std::vector<float>& t,
    const std::vector<float>& cross_attn_cond,
    const std::vector<float>& global_embed,
    const std::vector<float>& enc_enc_mask,
    const std::vector<InputAddTensor>& input_add,
    int B, int seq_len, int C, int T, int cond_dim,
    bool include_cache_inputs)
{
    auto fail = [&](const char* what) {
        std::ostringstream oss;
        oss << "DitSelfForcingModel: " << what
            << " (B=" << B << " C=" << C << " T=" << T
            << " seq_len=" << seq_len << " cond_dim=" << cond_dim << ")";
        throw std::runtime_error(oss.str());
    };

    if (B <= 0 || C <= 0 || T <= 0 || seq_len <= 0 || cond_dim <= 0) {
        fail("invalid dimension");
    }
    if (static_cast<int>(x.size()) != B * C * T)              fail("x size mismatch");
    if (static_cast<int>(t.size()) != B)                       fail("t size mismatch");
    if (!include_cache_inputs &&
        static_cast<int>(cross_attn_cond.size()) != B * seq_len * cond_dim)
                                                               fail("cross_attn_cond size mismatch");
    if (static_cast<int>(global_embed.size()) != B * cond_dim) fail("global_embed size mismatch");
    if (static_cast<int>(enc_enc_mask.size()) != B * 1 * T)   fail("enc_enc_mask size mismatch");

    std::vector<const char*> input_names;
    std::vector<Ort::Value>  inputs;

    const auto& mi = model.memory_info();

    // Helper: add a float32 tensor
    auto push = [&](const char* name, const float* data, size_t n_elems,
                    const int64_t* shape, size_t rank) {
        input_names.push_back(name);
        inputs.push_back(Ort::Value::CreateTensor<float>(
            mi, const_cast<float*>(data), n_elems, shape, rank));
    };

    // 1. Standard inputs
    // Prefill:  x, t, cross_attn_cond, global_embed, enc_enc_mask, + input_add
    // Decode:   x, t, global_embed, enc_enc_mask, + input_add  (no cross_attn_cond — XA uses cache)
    std::array<int64_t,3> x_shape    = {B, C, T};
    std::array<int64_t,1> t_shape    = {B};
    std::array<int64_t,3> cross_shape = {B, seq_len, cond_dim};
    std::array<int64_t,2> glob_shape  = {B, cond_dim};
    std::array<int64_t,3> enc_shape   = {B, 1, T};

    push("x", x.data(), x.size(), x_shape.data(), 3);
    push("t", t.data(), t.size(), t_shape.data(), 1);
    if (!include_cache_inputs) {
        push("cross_attn_cond", cross_attn_cond.data(), cross_attn_cond.size(), cross_shape.data(), 3);
    }
    push("global_embed",   global_embed.data(),   global_embed.size(),   glob_shape.data(),  2);
    push("enc_enc_mask",   enc_enc_mask.data(),   enc_enc_mask.size(),   enc_shape.data(),   3);

    // 2. input_add tensors (inpaint_mask, inpaint_masked_input, rms, cqt)
    std::vector<std::array<int64_t,3>> add_shapes;
    add_shapes.reserve(input_add.size());
    std::vector<std::string> add_name_storage;
    add_name_storage.reserve(input_add.size());

    for (const auto& add : input_add) {
        if (static_cast<int>(add.data.size()) != B * add.channels * T) {
            std::ostringstream oss;
            oss << "DitSelfForcingModel: input_add '" << add.name << "' size mismatch (got "
                << add.data.size() << " expected " << (B * add.channels * T) << ")";
            throw std::runtime_error(oss.str());
        }
        add_name_storage.push_back(add.name);
        input_names.push_back(add_name_storage.back().c_str());
        add_shapes.push_back({B, static_cast<int64_t>(add.channels), T});
        inputs.push_back(Ort::Value::CreateTensor<float>(
            mi, const_cast<float*>(add.data.data()), add.data.size(),
            add_shapes.back().data(), 3));
    }

    // 3. KV-cache tensors (decode only)
    // Name strings must outlive the run() call; we build them into m_cache_name_storage.
    if (include_cache_inputs) {
        assert(!m_sa_cache.empty() && "DitSelfForcingModel::decode called before prefill");

        // Self-attn caches: sa_cache_k_0, sa_cache_v_0, ..., sa_cache_k_D-1, sa_cache_v_D-1
        for (int i = 0; i < m_depth; ++i) {
            input_names.push_back(m_sa_k_names[i].c_str());
            inputs.push_back(Ort::Value::CreateTensor<float>(
                mi, m_sa_cache[2*i].data(), m_sa_cache[2*i].size(),
                m_sa_cache_shape.data(), m_sa_cache_shape.size()));
            input_names.push_back(m_sa_v_names[i].c_str());
            inputs.push_back(Ort::Value::CreateTensor<float>(
                mi, m_sa_cache[2*i+1].data(), m_sa_cache[2*i+1].size(),
                m_sa_cache_shape.data(), m_sa_cache_shape.size()));
        }
        // Cross-attn caches: xa_cache_k_0, xa_cache_v_0, ..., xa_cache_k_D-1, xa_cache_v_D-1
        for (int i = 0; i < m_depth; ++i) {
            input_names.push_back(m_xa_k_names[i].c_str());
            inputs.push_back(Ort::Value::CreateTensor<float>(
                mi, m_xa_cache[2*i].data(), m_xa_cache[2*i].size(),
                m_xa_cache_shape.data(), m_xa_cache_shape.size()));
            input_names.push_back(m_xa_v_names[i].c_str());
            inputs.push_back(Ort::Value::CreateTensor<float>(
                mi, m_xa_cache[2*i+1].data(), m_xa_cache[2*i+1].size(),
                m_xa_cache_shape.data(), m_xa_cache_shape.size()));
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto outputs = model.run(input_names, inputs);
    const double run_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();

    std::cout << "[DitSelfForcingModel] " << (include_cache_inputs ? "decode" : "prefill")
              << " ORT run_ms=" << run_ms << " outputs=" << outputs.size() << std::endl;

    return outputs;
}

// ---------------------------------------------------------------------------
// Prefill
// ---------------------------------------------------------------------------
std::vector<float> DitSelfForcingModel::prefill(
    const std::vector<float>& x,
    const std::vector<float>& t,
    const std::vector<float>& cross_attn_cond,
    const std::vector<float>& global_embed,
    const std::vector<float>& enc_enc_mask,
    const std::vector<InputAddTensor>& input_add,
    int B, int seq_len, int C, int T, int cond_dim)
{
    clear_cache();

    auto outputs = m_run_forward(
        m_prefill_model, x, t, cross_attn_cond, global_embed, enc_enc_mask, input_add,
        B, seq_len, C, T, cond_dim, /*include_cache_inputs=*/false);

    // outputs[0] = v(B, C, T)
    // outputs[1] = encoder_output(B, C, context_size)
    // outputs[2..2+2*depth-1]           = sa_cache_k/v per layer
    // outputs[2+2*depth..2+4*depth-1]   = xa_cache_k/v per layer
    const int n_sa = 2 * m_depth;
    const int n_xa = 2 * m_depth;
    const int expected_outputs = 2 + n_sa + n_xa;  // v + encoder_output + SA caches + XA caches
    if (static_cast<int>(outputs.size()) != expected_outputs) {
        std::ostringstream oss;
        oss << "DitSelfForcingModel::prefill: expected " << expected_outputs
            << " outputs, got " << outputs.size();
        throw std::runtime_error(oss.str());
    }

    // Store encoder_output (B, C, context_size) for downstream VAE decode
    {
        const float* enc_ptr = outputs[1].GetTensorData<float>();
        const size_t enc_elem = static_cast<size_t>(B) * C * m_context_size;
        m_encoder_output.assign(enc_ptr, enc_ptr + enc_elem);
    }

    // Cache self-attn KV tensors
    m_sa_cache.resize(n_sa);
    m_sa_cache_shape = {B, m_kv_heads, static_cast<int64_t>(m_context_size),
                        static_cast<int64_t>(m_head_dim)};
    const size_t sa_elem = static_cast<size_t>(B) * m_kv_heads * m_context_size * m_head_dim;
    for (int i = 0; i < n_sa; ++i) {
        const float* src = outputs[2 + i].GetTensorData<float>();
        m_sa_cache[i].assign(src, src + sa_elem);
    }

    // Cache cross-attn KV tensors
    m_xa_cache.resize(n_xa);
    m_xa_cache_shape = {B, m_kv_heads, static_cast<int64_t>(m_t5_len),
                        static_cast<int64_t>(m_head_dim)};
    const size_t xa_elem = static_cast<size_t>(B) * m_kv_heads * m_t5_len * m_head_dim;
    for (int i = 0; i < n_xa; ++i) {
        const float* src = outputs[2 + n_sa + i].GetTensorData<float>();
        m_xa_cache[i].assign(src, src + xa_elem);
    }

    // Return velocity v
    const float* v_ptr = outputs[0].GetTensorData<float>();
    const size_t v_elem = static_cast<size_t>(B) * C * T;
    return std::vector<float>(v_ptr, v_ptr + v_elem);
}

// ---------------------------------------------------------------------------
// Decode
// ---------------------------------------------------------------------------
std::vector<float> DitSelfForcingModel::decode(
    const std::vector<float>& x,
    const std::vector<float>& t,
    const std::vector<float>& cross_attn_cond,
    const std::vector<float>& global_embed,
    const std::vector<float>& enc_enc_mask,
    const std::vector<InputAddTensor>& input_add,
    int B, int seq_len, int C, int T, int cond_dim)
{
    if (m_sa_cache.empty()) {
        throw std::runtime_error("DitSelfForcingModel::decode called before prefill");
    }

    auto outputs = m_run_forward(
        m_decode_model, x, t, cross_attn_cond, global_embed, enc_enc_mask, input_add,
        B, seq_len, C, T, cond_dim, /*include_cache_inputs=*/true);

    assert(outputs.size() == 1);

    const auto info = outputs[0].GetTensorTypeAndShapeInfo();
    const auto shape = info.GetShape();
    size_t v_elem = 1;
    for (auto d : shape) v_elem *= static_cast<size_t>(d);

    const float* v_ptr = outputs[0].GetTensorData<float>();
    return std::vector<float>(v_ptr, v_ptr + v_elem);
}

} // namespace sao
