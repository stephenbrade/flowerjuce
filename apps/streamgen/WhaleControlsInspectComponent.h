#pragma once

#include <juce_gui_basics/juce_gui_basics.h>

#include <cstdint>
#include <vector>

namespace streamgen {

class WhaleControlsInspectComponent : public juce::Component {
public:
    void update(
        int64_t job_id,
        const std::vector<float>& rms,
        const std::vector<float>& cqt,
        bool used_rms_onnx,
        bool used_cqt_onnx,
        double rms_compute_ms,
        double cqt_compute_ms);

    void paint(juce::Graphics& g) override;

private:
    int64_t m_job_id = -1;
    std::vector<float> m_rms;
    std::vector<float> m_cqt;
    bool m_used_rms_onnx = false;
    bool m_used_cqt_onnx = false;
    double m_rms_compute_ms = 0.0;
    double m_cqt_compute_ms = 0.0;
};

} // namespace streamgen
