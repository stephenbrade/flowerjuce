#include "sao_inference/DiTInpaintModel.h"
#include "sao_inference/DebugWhaleEnv.h"
#include "sao_inference/Float16Onnx.h"
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace sao {

namespace {

static const char* onnx_elem_type_name(ONNXTensorElementDataType t)
{
    switch (t) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
        return "float32";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
        return "float16";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
        return "float64";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
        return "int64";
    default:
        return "other";
    }
}

static void log_ort_input_tensors_before_run(
    const char* phase,
    const std::vector<const char*>& input_names,
    const std::vector<Ort::Value>& inputs)
{
    std::cerr << "[DiTInpaintModel::forward] " << phase << " ORT inputs count=" << inputs.size()
              << std::endl;
    for (size_t i = 0; i < inputs.size(); ++i) {
        const char* nm = (i < input_names.size() && input_names[i] != nullptr) ? input_names[i] : "?";
        auto info = inputs[i].GetTensorTypeAndShapeInfo();
        auto shape = info.GetShape();
        ONNXTensorElementDataType elem = info.GetElementType();
        size_t elem_count = 1;
        for (int64_t d : shape) {
            if (d < 0) {
                std::cerr << "[DiTInpaintModel::forward]   [" << i << "] name=" << nm
                          << " shape=dynamic elem_type=" << onnx_elem_type_name(elem) << std::endl;
                elem_count = 0;
                break;
            }
            elem_count *= static_cast<size_t>(d);
        }
        if (elem_count > 0) {
            std::cerr << "[DiTInpaintModel::forward]   [" << i << "] name=" << nm << " elem_type="
                      << onnx_elem_type_name(elem) << " shape=[";
            for (size_t s = 0; s < shape.size(); ++s) {
                if (s > 0)
                    std::cerr << ",";
                std::cerr << shape[s];
            }
            std::cerr << "] elem_count=" << elem_count << std::endl;
        }
    }
}

bool env_dit_force_cpu()
{
    const char* v = std::getenv("SAO_DIT_FORCE_CPU");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

} // namespace

DiTInpaintModel::DiTInpaintModel(const std::string& onnx_path, bool use_cuda, bool use_coreml)
    : m_model(onnx_path, env_dit_force_cpu() ? false : use_cuda, use_coreml)
{
    if (env_dit_force_cpu() && use_cuda) {
        std::cout << "[DiTInpaintModel] SAO_DIT_FORCE_CPU=1: DiT uses CPU execution provider\n";
    }

    for (size_t i = 0; i < m_model.input_count(); ++i) {
        if (m_model.input_name(i) == "x") {
            m_io_fp16 = (m_model.input_element_type(i) == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
            break;
        }
    }
    if (m_model.output_count() > 0)
        m_out_fp16 = (m_model.output_element_type(0) == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);

    std::cout << "[DiTInpaintModel] Loaded from " << onnx_path << std::endl;
    std::cout << "[DiTInpaintModel] float_io=" << (m_io_fp16 ? "fp16" : "fp32")
              << " float_out=" << (m_out_fp16 ? "fp16" : "fp32") << std::endl;
    std::cout << "[DiTInpaintModel] ONNX model accepts variable input_add tensors" << std::endl;
}

std::vector<float> DiTInpaintModel::forward(
    const std::vector<float>& x,
    const std::vector<float>& t,
    const std::vector<float>& cross_attn_cond,
    const std::vector<float>& global_embed,
    const std::vector<InputAddTensor>& input_add,
    int batch_size,
    int seq_len,
    int latent_channels,
    int latent_length,
    int cond_dim,
    const std::vector<float>* enc_enc_mask)
{
    int C = latent_channels;
    int T = latent_length;

    auto fail = [&](const char* what) {
        std::ostringstream oss;
        oss << "DiTInpaintModel::forward: " << what
            << " (batch_size=" << batch_size << " C=" << C << " T=" << T
            << " seq_len=" << seq_len << " cond_dim=" << cond_dim << ")";
        throw std::runtime_error(oss.str());
    };

    if (batch_size <= 0 || C <= 0 || T <= 0 || seq_len <= 0 || cond_dim <= 0) {
        fail("invalid dimension");
    }
    if (static_cast<int>(x.size()) != batch_size * C * T) {
        fail("x size mismatch");
    }
    if (static_cast<int>(t.size()) != batch_size) {
        fail("t size mismatch");
    }
    if (static_cast<int>(cross_attn_cond.size()) != batch_size * seq_len * cond_dim) {
        fail("cross_attn_cond size mismatch");
    }
    if (static_cast<int>(global_embed.size()) != batch_size * cond_dim) {
        fail("global_embed size mismatch");
    }
    if (enc_enc_mask != nullptr) {
        if (static_cast<int>(enc_enc_mask->size()) != batch_size * 1 * T) {
            fail("enc_enc_mask size mismatch");
        }
    }

    std::vector<const char*> input_names;
    std::vector<Ort::Value> inputs;
    std::vector<std::vector<Ort::Float16_t>> f16_scratch;
    if (m_io_fp16) {
        const size_t n_in = static_cast<size_t>(4 + (enc_enc_mask != nullptr ? 1 : 0) + input_add.size());
        f16_scratch.reserve(n_in);
    }

    std::array<int64_t, 3> x_shape = {batch_size, C, T};
    std::array<int64_t, 1> t_shape = {batch_size};
    std::array<int64_t, 3> cond_shape = {batch_size, static_cast<int64_t>(seq_len), cond_dim};
    std::array<int64_t, 2> global_shape = {batch_size, cond_dim};
    std::array<int64_t, 3> enc_shape = {batch_size, 1, T};

    auto push_f32_tensor = [&](const char* name, const std::vector<float>& v, const int64_t* sh, size_t sh_len) {
        input_names.push_back(name);
        inputs.push_back(Ort::Value::CreateTensor<float>(
            m_model.memory_info(),
            const_cast<float*>(v.data()), v.size(),
            sh, sh_len));
    };

    auto push_f32_as_fp16 = [&](const char* name, const std::vector<float>& v, const int64_t* sh, size_t sh_len) {
        input_names.push_back(name);
        f16_scratch.emplace_back(v.size());
        float_buffer_to_float16(v.data(), f16_scratch.back().data(), v.size());
        inputs.push_back(Ort::Value::CreateTensor<Ort::Float16_t>(
            m_model.memory_info(),
            f16_scratch.back().data(), f16_scratch.back().size(),
            sh, sh_len));
    };

    if (!m_io_fp16) {
        push_f32_tensor("x", x, x_shape.data(), x_shape.size());
        push_f32_tensor("t", t, t_shape.data(), t_shape.size());
        push_f32_tensor("cross_attn_cond", cross_attn_cond, cond_shape.data(), cond_shape.size());
        push_f32_tensor("global_embed", global_embed, global_shape.data(), global_shape.size());
        if (enc_enc_mask != nullptr)
            push_f32_tensor("enc_enc_mask", *enc_enc_mask, enc_shape.data(), enc_shape.size());
    } else {
        push_f32_as_fp16("x", x, x_shape.data(), x_shape.size());
        push_f32_as_fp16("t", t, t_shape.data(), t_shape.size());
        push_f32_as_fp16("cross_attn_cond", cross_attn_cond, cond_shape.data(), cond_shape.size());
        push_f32_as_fp16("global_embed", global_embed, global_shape.data(), global_shape.size());
        if (enc_enc_mask != nullptr)
            push_f32_as_fp16("enc_enc_mask", *enc_enc_mask, enc_shape.data(), enc_shape.size());
    }

    // Keep shapes alive for the duration of the call
    std::vector<std::array<int64_t, 3>> add_shapes;
    add_shapes.reserve(input_add.size());

    // Stable storage for c_str pointers
    std::vector<std::string> add_name_storage;
    add_name_storage.reserve(input_add.size());

    for (const auto& add : input_add) {
        if (static_cast<int>(add.data.size()) != batch_size * add.channels * T) {
            std::ostringstream oss;
            oss << "DiTInpaintModel::forward: input_add '" << add.name << "' size mismatch (got "
                << add.data.size() << " expected " << (batch_size * add.channels * T) << ")";
            throw std::runtime_error(oss.str());
        }

        add_name_storage.push_back(add.name);
        input_names.push_back(add_name_storage.back().c_str());

        add_shapes.push_back({batch_size, static_cast<int64_t>(add.channels), T});

        if (!m_io_fp16) {
            inputs.push_back(Ort::Value::CreateTensor<float>(
                m_model.memory_info(),
                const_cast<float*>(add.data.data()), add.data.size(),
                add_shapes.back().data(), add_shapes.back().size()));
        } else {
            f16_scratch.emplace_back(add.data.size());
            float_buffer_to_float16(add.data.data(), f16_scratch.back().data(), add.data.size());
            inputs.push_back(Ort::Value::CreateTensor<Ort::Float16_t>(
                m_model.memory_info(),
                f16_scratch.back().data(), f16_scratch.back().size(),
                add_shapes.back().data(), add_shapes.back().size()));
        }
    }

    if (debug_whale_env_enabled()) {
        std::cerr << "[DiTInpaintModel::forward] batch_size=" << batch_size << " C=" << C << " T=" << T
                  << " seq_len=" << seq_len << " cond_dim=" << cond_dim
                  << " enc_enc_mask=" << (enc_enc_mask != nullptr ? "yes" : "no") << std::endl;
        if (debug_whale_verbose_tensor_dump()) {
            log_ort_input_tensors_before_run("pre-Run", input_names, inputs);
        }
        else {
            std::cerr << "[DiTInpaintModel::forward] pre-Run ORT inputs count=" << inputs.size()
                      << " (set STREAMGEN_DEBUG_WHALE_VERBOSE=1 for full tensor dump)" << std::endl;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto outputs = m_model.run(input_names, inputs);
    const double run_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
    assert(!outputs.empty());

    auto& out = outputs[0];
    size_t total = batch_size * C * T;
    std::vector<float> result(total);
    if (!m_out_fp16) {
        const float* data = out.GetTensorData<float>();
        std::memcpy(result.data(), data, total * sizeof(float));
    } else {
        const Ort::Float16_t* data = out.GetTensorData<Ort::Float16_t>();
        float16_buffer_to_float(data, result.data(), total);
    }

    if (debug_whale_env_enabled()) {
        float mx = 0.0f;
        for (size_t i = 0; i < total; ++i) {
            float a = std::fabs(result[i]);
            if (a > mx)
                mx = a;
        }
        std::cerr << "[DiTInpaintModel::forward] post-Run ok ort_run_ms=" << run_ms << " out_elems=" << total
                  << " out_max_abs=" << mx << std::endl;
    }

    return result;
}

} // namespace sao
