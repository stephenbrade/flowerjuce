#include "sao_inference/DiTInpaintModel.h"
#include <cnpy.h>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>

static float max_abs_error(const float* a, const float* b, size_t n)
{
    float max_err = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float err = std::abs(a[i] - b[i]);
        if (err > max_err) max_err = err;
    }
    return max_err;
}

static std::vector<float> load_npy_flat(const std::string& path)
{
    auto arr = cnpy::npy_load(path);
    size_t total = 1;
    for (auto d : arr.shape) total *= d;
    const float* data = arr.data<float>();
    return std::vector<float>(data, data + total);
}

int main()
{
    std::string onnx_path = std::string(WHALE_ONNX_DIR) + "/whale_dit.onnx";
    std::ifstream check(onnx_path);
    if (!check.good()) {
        std::cout << "SKIP: whale_dit.onnx not found at " << onnx_path << std::endl;
        return 0;
    }

    std::string parity_dir = WHALE_PARITY_DATA_DIR;
    std::string ref_out = parity_dir + "/whale_dit_ref_output.npy";
    std::ifstream ref_check(ref_out);
    if (!ref_check.good()) {
        std::cout << "SKIP: parity data missing (generate with Python dump after export)\n";
        return 0;
    }

    std::cout << "=== Whale DiT parity ===\n";
    sao::DiTInpaintModel dit(onnx_path);

    auto ref_x = load_npy_flat(parity_dir + "/whale_dit_x.npy");
    auto ref_t = load_npy_flat(parity_dir + "/whale_dit_t.npy");
    auto ref_cross = load_npy_flat(parity_dir + "/whale_dit_cross.npy");
    auto ref_global = load_npy_flat(parity_dir + "/whale_dit_global.npy");
    auto ref_enc = load_npy_flat(parity_dir + "/whale_dit_enc_enc_mask.npy");
    auto ref_output = load_npy_flat(ref_out);

    int batch_size = 1;
    int latent_channels = 64;
    int latent_length = 255;
    int cond_dim = 768;
    int seq_len = static_cast<int>(ref_cross.size()) / (batch_size * cond_dim);

    std::vector<sao::InputAddTensor> input_add;
    auto load_add = [&](const std::string& name) {
        std::string path = parity_dir + "/whale_dit_add_" + name + ".npy";
        auto arr = cnpy::npy_load(path);
        sao::InputAddTensor add;
        add.name = name;
        add.channels = static_cast<int>(arr.shape[1]);
        size_t total = 1;
        for (auto d : arr.shape) total *= d;
        add.data = std::vector<float>(arr.data<float>(), arr.data<float>() + total);
        return add;
    };
    input_add.push_back(load_add("inpaint_mask"));
    input_add.push_back(load_add("inpaint_masked_input"));
    input_add.push_back(load_add("rms"));
    input_add.push_back(load_add("cqt"));

    auto result = dit.forward(
        ref_x, ref_t, ref_cross, ref_global,
        input_add, batch_size, seq_len, latent_channels, latent_length, cond_dim,
        &ref_enc);

    if (result.size() != ref_output.size()) {
        std::cerr << "size mismatch " << result.size() << " vs " << ref_output.size() << std::endl;
        return 1;
    }
    float err = max_abs_error(result.data(), ref_output.data(), result.size());
    std::cout << "max_abs_error " << err << std::endl;
    constexpr float THRESH = 2e-3f;
    if (err < THRESH) {
        std::cout << "PASS\n";
        return 0;
    }
    std::cerr << "FAIL threshold " << THRESH << std::endl;
    return 1;
}
