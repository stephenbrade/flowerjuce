#pragma once

#include "TimeRuler.h"

#include <juce_gui_basics/juce_gui_basics.h>

namespace streamgen {

/// Shows generation queue status, generation count, measured latency,
/// and current job info. Updates via polling from the UI timer.
class GenerationStatusComponent : public juce::Component {
public:
    GenerationStatusComponent();

    void update(int queue_depth, int64_t generation_count, double last_latency_ms,
                int64_t last_job_id, bool worker_busy, bool landing_late,
                const juce::String& source_label,
                const juce::String& last_land_timeline, bool drums_hold,
                const juce::String& inference_phase, const juce::String& last_worker_error,
                int rms_clipping_frames = 0);

    void paint(juce::Graphics& g) override;

private:
    int m_queue_depth = 0;
    int64_t m_generation_count = 0;
    double m_last_latency_ms = 0.0;
    int64_t m_last_job_id = -1;
    bool m_worker_busy = false;
    bool m_landing_late = false;
    juce::String m_source_label = "Not started";
    juce::String m_last_land_timeline;
    bool m_drums_hold = false;
    juce::String m_inference_phase = "[idle]";
    juce::String m_last_worker_error;
    int m_rms_clipping_frames = 0;
    int m_flash_counter = 0;
};

} // namespace streamgen
