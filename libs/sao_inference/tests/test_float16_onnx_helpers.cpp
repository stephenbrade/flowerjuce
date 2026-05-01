#include "sao_inference/Float16Onnx.h"
#include <cmath>
#include <iostream>

int main()
{
    float x[] = {0.0f, 1.0f, -2.5f, 0.125f};
    Ort::Float16_t h[4];
    sao::float_buffer_to_float16(x, h, 4);
    float y[4];
    sao::float16_buffer_to_float(h, y, 4);
    for (int i = 0; i < 4; ++i) {
        if (std::fabs(static_cast<double>(y[i] - x[i])) > 1e-2) {
            std::cerr << "float16 roundtrip mismatch at " << i << std::endl;
            return 1;
        }
    }
    return 0;
}
