#pragma once

#include "TimeRuler.h"

#include <juce_gui_basics/juce_gui_basics.h>

namespace streamgen {

/// Displays per-stage inference timing as horizontal bars.
///
/// Shows prep, VAE encode, T5, conditioning, DiT, VAE decode, pipeline report, gap, post, and wall time.
/// Intended to live inside a ``juce::Viewport``; height should be at least ``preferred_content_height()``.
class StageTimingComponent : public juce::Component {
public:
    static constexpr int kBarRowHeight = 22;
    static constexpr int kBarRowGap = 3;
    static constexpr int kTitleBottomY = 32;
    static constexpr int kNumStageRows = 25;

    static constexpr int preferred_content_height()
    {
        return kTitleBottomY + kNumStageRows * (kBarRowHeight + kBarRowGap);
    }

    StageTimingComponent();

    /// Update the displayed timing values.
    ///
    /// Args:
    ///     timing: Stage timing from the most recent generation.
    void update(const StageTiming& timing);

    void paint(juce::Graphics& g) override;

private:
    StageTiming m_timing;
};

} // namespace streamgen
