#include "sao_inference/VAEDecoder.h"
#include "sao_inference/Float16Onnx.h"
#include <cassert>
#include <iostream>

namespace sao {

VAEDecoder::VAEDecoder(const std::string& onnx_path, float scale, bool use_cuda, bool use_coreml)
    : m_model(onnx_path, use_cuda, use_coreml)
    , m_scale(scale)
{
    if (m_model.input_count() > 0)
        m_in_fp16 = (m_model.input_element_type(0) == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
    if (m_model.output_count() > 0)
        m_out_fp16 = (m_model.output_element_type(0) == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
}

std::vector<float> VAEDecoder::decode(const std::vector<float>& latents, int latent_length)
{
    constexpr int LATENT_DIM = 64;
    assert(static_cast<int>(latents.size()) == LATENT_DIM * latent_length);

    // Apply scale before decoding
    std::vector<float> scaled(latents.size());
    for (size_t i = 0; i < latents.size(); ++i) {
        scaled[i] = latents[i] * m_scale;
    }

    std::array<int64_t, 3> shape = {1, LATENT_DIM, static_cast<int64_t>(latent_length)};

    std::vector<const char*> input_names = {"latents"};
    std::vector<Ort::Value> inputs;
    std::vector<Ort::Float16_t> lat_f16;

    if (!m_in_fp16) {
        inputs.push_back(Ort::Value::CreateTensor<float>(
            m_model.memory_info(),
            scaled.data(), scaled.size(),
            shape.data(), shape.size()));
    } else {
        lat_f16.resize(scaled.size());
        float_buffer_to_float16(scaled.data(), lat_f16.data(), scaled.size());
        inputs.push_back(Ort::Value::CreateTensor<Ort::Float16_t>(
            m_model.memory_info(),
            lat_f16.data(), lat_f16.size(),
            shape.data(), shape.size()));
    }

    auto outputs = m_model.run(input_names, inputs);
    assert(!outputs.empty());

    auto& out = outputs[0];
    auto info = out.GetTensorTypeAndShapeInfo();
    auto out_shape = info.GetShape();
    size_t total = 1;
    for (auto d : out_shape) total *= d;

    if (!m_out_fp16) {
        const float* data = out.GetTensorData<float>();
        return std::vector<float>(data, data + total);
    }
    const Ort::Float16_t* data = out.GetTensorData<Ort::Float16_t>();
    std::vector<float> audio(total);
    float16_buffer_to_float(data, audio.data(), total);
    return audio;
}

} // namespace sao
