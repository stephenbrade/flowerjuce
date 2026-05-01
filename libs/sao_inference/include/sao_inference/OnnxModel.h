#pragma once

#include <memory>
#include <string>
#include <vector>
#include <cassert>
#include <cstdint>

#include <onnxruntime_cxx_api.h>

namespace sao {

/// Lightweight wrapper around an ONNX Runtime inference session.
///
/// Loads a .onnx model file and provides a run() method that takes
/// named input tensors and returns named output tensors.
///
/// Optional tuning via environment (Whale / Zenon shared):
/// - ``SAO_ORT_INTRA_OP_THREADS`` — ORT intra-op thread count (default 0 = ORT picks).
/// - ``SAO_ORT_INTER_OP_THREADS`` — inter-op parallelism when graph has parallel nodes.
/// - ``SAO_ORT_DISABLE_MEM_PATTERN`` — if set (any value), disables ORT memory pattern optimization.
/// - ``SAO_ORT_CUDA_MAX_WORKSPACE`` — if set to ``1``, enables ``cudnn_conv_use_max_workspace`` on CUDA EP V2.
///
/// ONNX Runtime ``IoBinding`` for device-resident buffers is not wired here yet; repeated DiT steps still
/// use ``Session::Run``; profile before adding binding in ``DiTInpaintModel``.
class OnnxModel {
public:
    /// Load an ONNX model from the given file path.
    ///
    /// Args:
    ///     model_path: Path to the .onnx file.
    ///     use_cuda: If true, attempt to use the CUDA execution provider.
    ///     use_coreml: If true (macOS only), use the CoreML execution provider
    ///                 for GPU + Apple Neural Engine acceleration.
    ///
    /// Raises:
    ///     Ort::Exception if the model cannot be loaded.
    explicit OnnxModel(const std::string& model_path, bool use_cuda = false, bool use_coreml = false);

    /// Run inference with the given input tensors.
    ///
    /// Args:
    ///     input_names: Names of the input tensors (must match model inputs).
    ///     input_tensors: The input Ort::Value tensors.
    ///
    /// Returns:
    ///     Vector of output Ort::Value tensors.
    std::vector<Ort::Value> run(
        const std::vector<const char*>& input_names,
        const std::vector<Ort::Value>& input_tensors
    );

    /// Get the ONNX Runtime memory info (for creating input tensors).
    const Ort::MemoryInfo& memory_info() const { return m_memory_info; }

    size_t input_count() const;
    size_t output_count() const;
    /// Input name for ONNX Runtime session input index (for dtype / shape queries).
    std::string input_name(size_t index) const;
    ONNXTensorElementDataType input_element_type(size_t index) const;
    ONNXTensorElementDataType output_element_type(size_t index) const;

private:
    Ort::Env m_env;
    Ort::SessionOptions m_session_options;
    std::unique_ptr<Ort::Session> m_session;
    Ort::MemoryInfo m_memory_info;
    std::vector<std::string> m_output_names_owned;
    std::vector<const char*> m_output_names;
};

} // namespace sao
