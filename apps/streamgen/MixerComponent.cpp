#include "MixerComponent.h"

namespace streamgen {

MixerComponent::MixerComponent()
{
    m_streamgen_audio_label.setText("Streamgen", juce::dontSendNotification);
    m_streamgen_audio_label.setJustificationType(juce::Justification::centred);
    addAndMakeVisible(m_streamgen_audio_label);

    m_streamgen_audio_slider.setSliderStyle(juce::Slider::LinearVertical);
    m_streamgen_audio_slider.setRange(0.0, 2.0, 0.01);
    m_streamgen_audio_slider.setValue(0.0);
    m_streamgen_audio_slider.setTextBoxStyle(juce::Slider::TextBoxBelow, false, 80, 32);
    m_streamgen_audio_slider.onValueChange = [this]()
    {
        if (on_streamgen_audio_gain_changed)
            on_streamgen_audio_gain_changed(static_cast<float>(m_streamgen_audio_slider.getValue()));
    };
    addAndMakeVisible(m_streamgen_audio_slider);

    m_drums_label.setText("Drums", juce::dontSendNotification);
    m_drums_label.setJustificationType(juce::Justification::centred);
    addAndMakeVisible(m_drums_label);

    m_drums_slider.setSliderStyle(juce::Slider::LinearVertical);
    m_drums_slider.setRange(0.0, 2.0, 0.01);
    m_drums_slider.setValue(1.0);
    m_drums_slider.setTextBoxStyle(juce::Slider::TextBoxBelow, false, 80, 32);
    m_drums_slider.onValueChange = [this]()
    {
        if (on_drums_gain_changed)
            on_drums_gain_changed(static_cast<float>(m_drums_slider.getValue()));
    };
    addAndMakeVisible(m_drums_slider);

    m_loop_input_label.setText("Loop", juce::dontSendNotification);
    m_loop_input_label.setJustificationType(juce::Justification::centred);
    addAndMakeVisible(m_loop_input_label);

    m_loop_input_slider.setSliderStyle(juce::Slider::LinearVertical);
    m_loop_input_slider.setRange(0.0, 2.0, 0.01);
    m_loop_input_slider.setValue(1.0);
    m_loop_input_slider.setTextBoxStyle(juce::Slider::TextBoxBelow, false, 80, 32);
    m_loop_input_slider.onValueChange = [this]()
    {
        if (on_loop_input_gain_changed)
            on_loop_input_gain_changed(static_cast<float>(m_loop_input_slider.getValue()));
    };
    addAndMakeVisible(m_loop_input_slider);
}

void MixerComponent::paint(juce::Graphics& g)
{
    auto& lf = getLookAndFeel();
    g.fillAll(lf.findColour(juce::ComboBox::backgroundColourId));
    g.setColour(lf.findColour(juce::Label::textColourId));
    g.setFont(juce::Font(juce::FontOptions(juce::Font::getDefaultMonospacedFontName(), 22.0f, juce::Font::plain)));
    g.drawText("MIXER", getLocalBounds().removeFromTop(32), juce::Justification::centred);
}

void MixerComponent::resized()
{
    auto bounds = getLocalBounds().reduced(2);
    bounds.removeFromTop(36);

    const int num_faders = 3;
    const int fader_width = bounds.getWidth() / num_faders;
    const int label_height = 32;

    auto col_streamgen = bounds.removeFromLeft(fader_width);
    auto col_drums = bounds.removeFromLeft(fader_width);
    auto col_loop = bounds;

    m_streamgen_audio_label.setBounds(col_streamgen.removeFromTop(label_height));
    m_streamgen_audio_slider.setBounds(col_streamgen);

    m_drums_label.setBounds(col_drums.removeFromTop(label_height));
    m_drums_slider.setBounds(col_drums);

    m_loop_input_label.setBounds(col_loop.removeFromTop(label_height));
    m_loop_input_slider.setBounds(col_loop);
}

void MixerComponent::set_drums_gain(float value)
{
    m_drums_slider.setValue(static_cast<double>(value), juce::sendNotificationSync);
}

} // namespace streamgen
