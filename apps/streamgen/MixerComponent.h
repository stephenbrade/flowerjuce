#pragma once

#include <juce_gui_basics/juce_gui_basics.h>
#include <functional>

namespace streamgen {

/// Simple two-fader mixer for streamgen_audio passthrough and drums output volumes.
class MixerComponent : public juce::Component {
public:
    MixerComponent();

    void resized() override;
    void paint(juce::Graphics& g) override;

    std::function<void(float)> on_streamgen_audio_gain_changed;
    std::function<void(float)> on_drums_gain_changed;
    std::function<void(float)> on_loop_input_gain_changed;

    void set_drums_gain(float value);

private:
    juce::Slider m_streamgen_audio_slider;
    juce::Slider m_drums_slider;
    juce::Slider m_loop_input_slider;
    juce::Label m_streamgen_audio_label;
    juce::Label m_drums_label;
    juce::Label m_loop_input_label;
};

} // namespace streamgen
