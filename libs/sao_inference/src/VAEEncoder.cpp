#include "sao_inference/VAEEncoder.h"
#include "sao_inference/Float16Onnx.h"
#include <cassert>
#include <iostream>

namespace sao {

VAEEncoder::VAEEncoder(const std::string& onnx_path, bool use_cuda, bool use_coreml)
    : m_model(onnx_path, use_cuda, use_coreml)
{
    if (m_model.input_count() > 0)
        m_in_fp16 = (m_model.input_element_type(0) == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
    if (m_model.output_count() > 0)
        m_out_fp16 = (m_model.output_element_type(0) == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
}

std::vector<float> VAEEncoder::encode(
    const std::vector<float>& audio,
    int num_samples,
    int latent_dim)
{
    constexpr int CHANNELS = 2;
    assert(static_cast<int>(audio.size()) == CHANNELS * num_samples);

    std::array<int64_t, 3> shape = {1, CHANNELS, static_cast<int64_t>(num_samples)};

    std::vector<const char*> input_names = {"audio"};
    std::vector<Ort::Value> inputs;
    std::vector<Ort::Float16_t> audio_f16;

    if (!m_in_fp16) {
        inputs.push_back(Ort::Value::CreateTensor<float>(
            m_model.memory_info(),
            const_cast<float*>(audio.data()), audio.size(),
            shape.data(), shape.size()));
    } else {
        audio_f16.resize(audio.size());
        float_buffer_to_float16(audio.data(), audio_f16.data(), audio.size());
        inputs.push_back(Ort::Value::CreateTensor<Ort::Float16_t>(
            m_model.memory_info(),
            audio_f16.data(), audio_f16.size(),
            shape.data(), shape.size()));
    }

    auto outputs = m_model.run(input_names, inputs);
    assert(!outputs.empty());

    auto& out = outputs[0];
    auto info = out.GetTensorTypeAndShapeInfo();
    auto out_shape = info.GetShape();

    assert(out_shape.size() == 3);
    assert(out_shape[1] == latent_dim);

    size_t total = 1;
    for (auto d : out_shape) total *= d;

    if (!m_out_fp16) {
        const float* data = out.GetTensorData<float>();
        return std::vector<float>(data, data + total);
    }
    const Ort::Float16_t* data = out.GetTensorData<Ort::Float16_t>();
    std::vector<float> latent(total);
    float16_buffer_to_float(data, latent.data(), total);
    return latent;
}

} // namespace sao
