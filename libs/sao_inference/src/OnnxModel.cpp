#include "sao_inference/OnnxModel.h"
#include "sao_inference/DebugWhaleEnv.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <string>
#include <unordered_map>

#ifdef __APPLE__
#include <coreml_provider_factory.h>
#endif

namespace sao {

namespace {

bool env_is_one(const char* v)
{
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

} // namespace

OnnxModel::OnnxModel(const std::string& model_path, bool use_cuda, bool use_coreml)
    : m_env(ORT_LOGGING_LEVEL_WARNING, "sao_inference")
    , m_memory_info(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
{
    int intra_threads = 0;
    if (const char* e = std::getenv("SAO_ORT_INTRA_OP_THREADS"); e != nullptr && e[0] != '\0')
        intra_threads = std::max(0, std::atoi(e));
    m_session_options.SetIntraOpNumThreads(intra_threads);

    if (const char* e = std::getenv("SAO_ORT_INTER_OP_THREADS"); e != nullptr && e[0] != '\0')
        m_session_options.SetInterOpNumThreads(std::max(1, std::atoi(e)));

    m_session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    if (std::getenv("SAO_ORT_DISABLE_MEM_PATTERN") != nullptr)
        m_session_options.DisableMemPattern();
    else
        m_session_options.EnableMemPattern();

    if (use_cuda) {
        const OrtApi& api = Ort::GetApi();
        bool cuda_ep_added = false;
        bool cuda_v2_max_workspace = false;
        OrtCUDAProviderOptionsV2* cuda_v2 = nullptr;
        OrtStatus* st = api.CreateCUDAProviderOptions(&cuda_v2);
        if (st == nullptr && cuda_v2 != nullptr) {
            cuda_v2_max_workspace = env_is_one(std::getenv("SAO_ORT_CUDA_MAX_WORKSPACE"));
            const char* keys[] = {
                "cudnn_conv_algo_search",
                "fuse_conv_bias",
                "cudnn_conv_use_max_workspace",
            };
            const char* vals[] = {
                "DEFAULT",
                "0",
                cuda_v2_max_workspace ? "1" : "0",
            };
            st = api.UpdateCUDAProviderOptions(cuda_v2, keys, vals, 3);
            if (st == nullptr)
                st = api.SessionOptionsAppendExecutionProvider_CUDA_V2(m_session_options, cuda_v2);
            if (st == nullptr)
                cuda_ep_added = true;
            api.ReleaseCUDAProviderOptions(cuda_v2);
        }
        if (st != nullptr) {
            std::string msg = api.GetErrorMessage(st);
            api.ReleaseStatus(st);
            std::cerr << "[sao::OnnxModel] CUDA EP V2 not used: " << msg << std::endl;
        }
        if (!cuda_ep_added) {
            OrtCUDAProviderOptions cuda_fallback{};
            cuda_fallback.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchDefault;
            m_session_options.AppendExecutionProvider_CUDA(cuda_fallback);
            std::cout << "[sao::OnnxModel] CUDA EP: legacy options (cudnn_conv_algo_search=DEFAULT)\n";
        } else {
            std::cout << "[sao::OnnxModel] CUDA EP: V2 DEFAULT conv, fuse_conv_bias=0, max_workspace="
                      << (cuda_v2_max_workspace ? "1 (SAO_ORT_CUDA_MAX_WORKSPACE=1)\n" : "0\n");
        }
    }

#ifdef __APPLE__
    if (use_coreml) {
        uint32_t coreml_flags = COREML_FLAG_USE_NONE;
        coreml_flags |= COREML_FLAG_ENABLE_ON_SUBGRAPH;
        coreml_flags |= COREML_FLAG_CREATE_MLPROGRAM;
        auto* status = OrtSessionOptionsAppendExecutionProvider_CoreML(m_session_options, coreml_flags);
        assert(status == nullptr && "Failed to append CoreML execution provider");
        std::cout << "[sao::OnnxModel] CoreML EP enabled (MLProgram, subgraphs, all compute units)" << std::endl;
    }
#else
    if (use_coreml) {
        std::cout << "[sao::OnnxModel] CoreML EP requested but not available on this platform" << std::endl;
    }
#endif

    m_session = std::make_unique<Ort::Session>(m_env, model_path.c_str(), m_session_options);

    // Cache output names
    Ort::AllocatorWithDefaultOptions allocator;
    size_t num_outputs = m_session->GetOutputCount();
    m_output_names_owned.reserve(num_outputs);
    m_output_names.reserve(num_outputs);
    for (size_t i = 0; i < num_outputs; ++i) {
        auto name = m_session->GetOutputNameAllocated(i, allocator);
        m_output_names_owned.push_back(name.get());
        m_output_names.push_back(m_output_names_owned.back().c_str());
    }

    std::cout << "[sao::OnnxModel] Loaded " << model_path
              << " (" << m_session->GetInputCount() << " inputs, "
              << num_outputs << " outputs)" << std::endl;

    if (debug_whale_env_enabled()) {
        std::cerr << "[sao::OnnxModel] STREAMGEN_DEBUG_WHALE: ORT version=" << Ort::GetVersionString()
                  << " model_path=" << model_path << " use_cuda=" << (use_cuda ? "1" : "0")
                  << " use_coreml=" << (use_coreml ? "1" : "0") << std::endl;
    }
}

size_t OnnxModel::input_count() const
{
    return m_session->GetInputCount();
}

size_t OnnxModel::output_count() const
{
    return m_session->GetOutputCount();
}

std::string OnnxModel::input_name(size_t index) const
{
    Ort::AllocatorWithDefaultOptions allocator;
    auto name = m_session->GetInputNameAllocated(index, allocator);
    return std::string(name.get());
}

ONNXTensorElementDataType OnnxModel::input_element_type(size_t index) const
{
    auto ti = m_session->GetInputTypeInfo(index);
    return ti.GetTensorTypeAndShapeInfo().GetElementType();
}

ONNXTensorElementDataType OnnxModel::output_element_type(size_t index) const
{
    auto ti = m_session->GetOutputTypeInfo(index);
    return ti.GetTensorTypeAndShapeInfo().GetElementType();
}

std::vector<Ort::Value> OnnxModel::run(
    const std::vector<const char*>& input_names,
    const std::vector<Ort::Value>& input_tensors)
{
    assert(input_names.size() == input_tensors.size());

    return m_session->Run(
        Ort::RunOptions{nullptr},
        input_names.data(),
        input_tensors.data(),
        input_tensors.size(),
        m_output_names.data(),
        m_output_names.size()
    );
}

} // namespace sao
