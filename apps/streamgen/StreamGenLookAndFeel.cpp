#include "StreamGenLookAndFeel.h"

namespace
{
constexpr float k_text_button_min = 20.0f;
constexpr float k_text_button_max = 40.0f;
constexpr int k_combo_arrow_reserve_px = 56;
constexpr float k_combo_arrow_button_w = 40.0f;
} // namespace

StreamGenLookAndFeel::StreamGenLookAndFeel() = default;

juce::Font StreamGenLookAndFeel::make_mono_font(float size, juce::Font::FontStyleFlags style)
{
    juce::FontOptions options(juce::Font::getDefaultMonospacedFontName(), size, static_cast<int>(style));
    return juce::Font(options);
}

juce::Font StreamGenLookAndFeel::getTextButtonFont(juce::TextButton&, int buttonHeight)
{
    const float size = juce::jlimit(k_text_button_min, k_text_button_max, static_cast<float>(buttonHeight) * 0.65f);
    return make_mono_font(size, juce::Font::bold);
}

juce::Font StreamGenLookAndFeel::getLabelFont(juce::Label&)
{
    return make_mono_font(28.0f);
}

juce::Font StreamGenLookAndFeel::getComboBoxFont(juce::ComboBox&)
{
    return make_mono_font(28.0f);
}

juce::Font StreamGenLookAndFeel::getPopupMenuFont()
{
    return make_mono_font(26.0f);
}

juce::Font StreamGenLookAndFeel::getAlertWindowTitleFont()
{
    return make_mono_font(36.0f, juce::Font::bold);
}

juce::Font StreamGenLookAndFeel::getAlertWindowMessageFont()
{
    return make_mono_font(32.0f);
}

juce::Font StreamGenLookAndFeel::getAlertWindowFont()
{
    return make_mono_font(28.0f);
}

void StreamGenLookAndFeel::drawComboBox(juce::Graphics& g,
                                        int width,
                                        int height,
                                        bool isButtonDown,
                                        int buttonX,
                                        int buttonY,
                                        int buttonW,
                                        int buttonH,
                                        juce::ComboBox& box)
{
    juce::ignoreUnused(buttonX, buttonY, buttonW, buttonH);
    auto bounds = juce::Rectangle<int>(0, 0, width, height).toFloat().reduced(0.5f);
    const float radius = juce::jmin(6.0f, bounds.getHeight() * 0.45f);
    juce::Colour fill = box.findColour(juce::ComboBox::backgroundColourId);
    if (isButtonDown)
        fill = fill.brighter(0.08f);
    g.setColour(fill);
    g.fillRoundedRectangle(bounds, radius);
    g.setColour(box.findColour(juce::ComboBox::outlineColourId));
    g.drawRoundedRectangle(bounds, radius, 1.6f);
    g.setColour(box.findColour(juce::ComboBox::arrowColourId).withAlpha(0.75f));
    g.drawRoundedRectangle(bounds.reduced(1.5f), juce::jmax(2.0f, radius - 2.0f), 0.9f);

    juce::Rectangle<int> arrowZone(width - k_combo_arrow_reserve_px, 0,
                                   static_cast<int>(k_combo_arrow_button_w), height);
    juce::Path path;
    path.startNewSubPath(static_cast<float>(arrowZone.getX()) + 3.0f, static_cast<float>(arrowZone.getCentreY()) - 2.0f);
    path.lineTo(static_cast<float>(arrowZone.getCentreX()), static_cast<float>(arrowZone.getCentreY()) + 3.0f);
    path.lineTo(static_cast<float>(arrowZone.getRight()) - 3.0f, static_cast<float>(arrowZone.getCentreY()) - 2.0f);
    g.setColour(box.findColour(juce::ComboBox::arrowColourId).withAlpha(box.isEnabled() ? 0.95f : 0.25f));
    g.strokePath(path, juce::PathStrokeType(2.0f));
}

void StreamGenLookAndFeel::positionComboBoxText(juce::ComboBox& box, juce::Label& label)
{
    label.setBounds(1, 1, box.getWidth() - k_combo_arrow_reserve_px, box.getHeight() - 2);
    label.setFont(getComboBoxFont(box));
    label.setColour(juce::Label::textColourId, box.findColour(juce::ComboBox::textColourId));
}
