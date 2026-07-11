#include "WhaleControlsInspectComponent.h"

#include <algorithm>

namespace streamgen {

void WhaleControlsInspectComponent::update(
    int64_t job_id,
    const std::vector<float>& rms,
    const std::vector<float>& cqt,
    bool used_rms_onnx,
    bool used_cqt_onnx,
    double rms_compute_ms,
    double cqt_compute_ms,
    const std::array<bool, 128>& midi_held_notes,
    bool midi_cqt_augment)
{
    m_job_id = job_id;
    m_rms = rms;
    m_cqt = cqt;
    m_used_rms_onnx = used_rms_onnx;
    m_used_cqt_onnx = used_cqt_onnx;
    m_rms_compute_ms = rms_compute_ms;
    m_cqt_compute_ms = cqt_compute_ms;
    m_midi_held_notes = midi_held_notes;
    m_midi_cqt_augment = midi_cqt_augment;
    repaint();
}

void WhaleControlsInspectComponent::paint(juce::Graphics& g)
{
    auto bounds = getLocalBounds().reduced(8);
    g.fillAll(getLookAndFeel().findColour(juce::ResizableWindow::backgroundColourId).darker(0.15f));
    g.setColour(getLookAndFeel().findColour(juce::ComboBox::outlineColourId).withAlpha(0.5f));
    g.drawRect(getLocalBounds(), 1);
    if (bounds.getWidth() < 20 || bounds.getHeight() < 20)
        return;

    const int header_h = 26;
    auto header = bounds.removeFromTop(header_h);
    const juce::String src = "RMS:" + juce::String(m_used_rms_onnx ? "onnx" : "cpu")
        + " CQT:" + juce::String(m_used_cqt_onnx ? "onnx" : "cpu");
    const juce::String stats = "job #" + juce::String(static_cast<long long>(m_job_id))
        + "  rms_ms=" + juce::String(m_rms_compute_ms, 2)
        + "  cqt_ms=" + juce::String(m_cqt_compute_ms, 2)
        + "  " + src;
    g.setColour(juce::Colours::white.withAlpha(0.9f));
    g.setFont(15.0f);
    g.drawText("Whale live controls", header.removeFromLeft(260), juce::Justification::centredLeft);
    g.setColour(juce::Colours::lightgreen.withAlpha(0.9f));
    g.drawText(stats, header, juce::Justification::centredRight);

    const int midi_strip_h = 30;
    const int rms_h = std::max(40, bounds.getHeight() / 4);
    auto rms_area = bounds.removeFromTop(rms_h).reduced(4, 2);
    bounds.removeFromTop(6);
    auto midi_area = bounds.removeFromBottom(midi_strip_h).reduced(4, 2);
    auto cqt_area = bounds.reduced(4, 2);

    g.setColour(juce::Colours::grey.withAlpha(0.5f));
    g.drawRect(rms_area);
    g.drawRect(cqt_area);
    g.drawRect(midi_area);

    if (!m_rms.empty())
    {
        juce::Path rms_path;
        const int n = static_cast<int>(m_rms.size());
        for (int x = 0; x < rms_area.getWidth(); ++x)
        {
            const int i = juce::jlimit(0, n - 1, (x * n) / std::max(1, rms_area.getWidth()));
            const float v = juce::jlimit(0.0f, 1.0f, m_rms[static_cast<size_t>(i)]);
            const float y = static_cast<float>(rms_area.getBottom()) - v * static_cast<float>(rms_area.getHeight());
            const float px = static_cast<float>(rms_area.getX() + x);
            if (x == 0)
                rms_path.startNewSubPath(px, y);
            else
                rms_path.lineTo(px, y);
        }
        g.setColour(juce::Colours::yellow);
        g.strokePath(rms_path, juce::PathStrokeType(1.5f));
    }

    if (!m_cqt.empty())
    {
        const int bins = 128;
        const int T = static_cast<int>(m_cqt.size()) / bins;
        if (T > 0)
        {
            for (int y = 0; y < cqt_area.getHeight(); ++y)
            {
                const int bin = juce::jlimit(0, bins - 1, bins - 1 - (y * bins) / std::max(1, cqt_area.getHeight()));
                for (int x = 0; x < cqt_area.getWidth(); ++x)
                {
                    const int t = juce::jlimit(0, T - 1, (x * T) / std::max(1, cqt_area.getWidth()));
                    const float v = juce::jlimit(0.0f, 1.0f, m_cqt[static_cast<size_t>(bin * T + t)]);
                    const uint8_t r = static_cast<uint8_t>(30 + v * 200.0f);
                    const uint8_t gch = static_cast<uint8_t>(20 + v * 90.0f);
                    const uint8_t b = static_cast<uint8_t>(120 + v * 110.0f);
                    g.setColour(juce::Colour(r, gch, b));
                    g.fillRect(cqt_area.getX() + x, cqt_area.getY() + y, 1, 1);
                }
            }
        }
    }

    // --- MIDI piano roll strip ---
    if (!m_midi_cqt_augment)
    {
        g.setColour(juce::Colours::grey.withAlpha(0.5f));
        g.setFont(12.0f);
        g.drawText("MIDI off", midi_area, juce::Justification::centred);
    }
    else
    {
        g.setColour(juce::Colours::white.withAlpha(0.7f));
        g.setFont(11.0f);
        g.drawText("MIDI held", midi_area.removeFromLeft(60), juce::Justification::centredLeft);

        const int bins = 128;
        const float bin_w = static_cast<float>(midi_area.getWidth()) / static_cast<float>(bins);
        for (int i = 0; i < bins; ++i)
        {
            const float x = static_cast<float>(midi_area.getX()) + static_cast<float>(i) * bin_w;
            if (m_midi_held_notes[static_cast<size_t>(i)])
            {
                g.setColour(juce::Colours::cyan);
                g.fillRect(x, static_cast<float>(midi_area.getY()),
                           std::max(bin_w, 1.0f), static_cast<float>(midi_area.getHeight()));
            }
            else
            {
                g.setColour(juce::Colour(30, 30, 50));
                g.fillRect(x, static_cast<float>(midi_area.getY()),
                           std::max(bin_w, 1.0f), static_cast<float>(midi_area.getHeight()));
            }
        }
    }
}

} // namespace streamgen
