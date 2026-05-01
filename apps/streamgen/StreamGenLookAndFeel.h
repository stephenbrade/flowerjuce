#pragma once

#include "LayerCakeLookAndFeel.h"

/// StreamGen UI: doubles monospaced font metrics from LayerCakeLookAndFeel. Combo arrow reserve matches.
class StreamGenLookAndFeel : public LayerCakeLookAndFeel
{
public:
    StreamGenLookAndFeel();

    juce::Font getTextButtonFont(juce::TextButton&, int buttonHeight) override;
    juce::Font getLabelFont(juce::Label&) override;
    juce::Font getComboBoxFont(juce::ComboBox&) override;
    juce::Font getPopupMenuFont() override;

    juce::Font getAlertWindowTitleFont() override;
    juce::Font getAlertWindowMessageFont() override;
    juce::Font getAlertWindowFont() override;

    void drawComboBox(juce::Graphics& g,
                      int width,
                      int height,
                      bool isButtonDown,
                      int buttonX,
                      int buttonY,
                      int buttonW,
                      int buttonH,
                      juce::ComboBox& box) override;

    void positionComboBoxText(juce::ComboBox& box, juce::Label& label) override;

private:
    static juce::Font make_mono_font(float size, juce::Font::FontStyleFlags style = juce::Font::plain);
};
