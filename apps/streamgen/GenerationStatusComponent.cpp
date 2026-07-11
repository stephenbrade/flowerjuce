#include "GenerationStatusComponent.h"
#include "LayerCakeLookAndFeel.h"

namespace streamgen {

GenerationStatusComponent::GenerationStatusComponent()
{
    setOpaque(true);
}

void GenerationStatusComponent::update(
    int queue_depth,
    int64_t generation_count,
    double last_latency_ms,
    int64_t last_job_id,
    bool worker_busy,
    bool landing_late,
    const juce::String& source_label,
    const juce::String& last_land_timeline,
    bool drums_hold,
    const juce::String& inference_phase,
    const juce::String& last_worker_error,
    int rms_clipping_frames)
{
    m_queue_depth = queue_depth;
    m_generation_count = generation_count;
    m_last_latency_ms = last_latency_ms;
    m_last_job_id = last_job_id;
    m_worker_busy = worker_busy;
    m_landing_late = landing_late;
    m_source_label = source_label;
    m_last_land_timeline = last_land_timeline;
    m_drums_hold = drums_hold;
    m_inference_phase = inference_phase;
    m_last_worker_error = last_worker_error;
    m_rms_clipping_frames = rms_clipping_frames;
    ++m_flash_counter;
    repaint();
}

void GenerationStatusComponent::paint(juce::Graphics& g)
{
    auto bounds = getLocalBounds();
    auto& lf = getLookAndFeel();
    const juce::Colour panel = lf.findColour(juce::ComboBox::backgroundColourId);
    const juce::Colour terminal = lf.findColour(juce::Label::textColourId);
    juce::Colour dim = terminal.withAlpha(0.5f);
    juce::Colour idle_grey = terminal.withAlpha(0.42f);
    juce::Colour busy_on(0xff3cff9f);
    juce::Colour gen_c(0xff35c0ff);
    juce::Colour lat_y(0xfff2b950);
    juce::Colour land_m(0xfff45bff);
    juce::Colour hold_c(0xffffaa44);
    juce::Colour phase_c(0xffb388ff);
    if (auto* lc = dynamic_cast<LayerCakeLookAndFeel*>(&lf))
    {
        busy_on = lc->getControlAccentColour(LayerCakeLookAndFeel::ControlButtonType::Clock);
        gen_c = lc->getLayerColour(1).brighter(0.45f);
        lat_y = lc->getLayerColour(2).brighter(0.45f);
        land_m = lc->getLayerColour(5).brighter(0.45f);
        hold_c = lc->getLayerColour(2).brighter(0.2f);
        phase_c = lc->getLayerColour(4).brighter(0.35f);
    }

    g.fillAll(panel);

    const int w = bounds.getWidth();

    g.setColour(terminal);
    g.setFont(juce::Font(juce::FontOptions(juce::Font::getDefaultMonospacedFontName(), 22.0f, juce::Font::plain)));
    g.drawText("STATUS", 4, 4, w - 16, 28, juce::Justification::centredLeft);

    g.setFont(juce::Font(juce::FontOptions(juce::Font::getDefaultMonospacedFontName(), 20.0f, juce::Font::plain)));
    int y = 40;
    const int row_height = 28;

    auto draw_row = [&](const juce::String& label, const juce::String& value, juce::Colour value_colour)
    {
        g.setColour(dim);
        g.drawText(label, 4, y, w / 2, row_height, juce::Justification::centredLeft);
        g.setColour(value_colour);
        g.drawText(value, w / 2, y, w / 2 - 4, row_height, juce::Justification::centredRight);
        y += row_height + 2;
    };

    const juce::Colour busy_colour = m_worker_busy ? busy_on : idle_grey;
    draw_row("Worker:", m_worker_busy ? "BUSY" : "IDLE", busy_colour);

    if (m_landing_late)
    {
        juce::Colour warn_red(0xffff3333);
        g.setColour(warn_red);
        g.fillRoundedRectangle(4.0f, static_cast<float>(y), static_cast<float>(w - 8), static_cast<float>(row_height), 4.0f);
        g.setColour(juce::Colours::white);
        g.drawText("TOO SLOW - increase Land Delay", 8, y, w - 16, row_height, juce::Justification::centred);
        y += row_height + 2;
    }

    if (m_rms_clipping_frames > 0 && (m_flash_counter % 4) < 3)
    {
        juce::Colour warn_orange(0xffff8800);
        g.setColour(warn_orange);
        g.fillRoundedRectangle(4.0f, static_cast<float>(y), static_cast<float>(w - 8), static_cast<float>(row_height), 4.0f);
        g.setColour(juce::Colours::white);
        g.drawText("RMS CLIPPING: " + juce::String(m_rms_clipping_frames) + " frames at min/max",
                   8, y, w - 16, row_height, juce::Justification::centred);
        y += row_height + 2;
    }

    draw_row("Phase:", m_inference_phase, phase_c);

    const juce::Colour drums_out_colour = m_drums_hold ? hold_c : idle_grey;
    draw_row("Drums out:", m_drums_hold ? "HOLD" : "LIVE", drums_out_colour);

    draw_row("Queue:", juce::String(m_queue_depth), terminal);

    draw_row("Gen #:", juce::String(m_generation_count), gen_c);

    juce::String latency_str = (m_last_latency_ms > 0.0)
        ? juce::String(m_last_latency_ms, 0) + "ms"
        : "--";
    draw_row("Latency:", latency_str, lat_y);

    draw_row("Job ID:", (m_last_job_id >= 0) ? juce::String(m_last_job_id) : "--", terminal);

    if (m_last_land_timeline.isNotEmpty())
        draw_row("Land @:", m_last_land_timeline, land_m);

    if (m_last_worker_error.isNotEmpty())
    {
        g.setColour(juce::Colour(0xffff6644));
        g.setFont(juce::Font(juce::FontOptions(juce::Font::getDefaultMonospacedFontName(), 14.0f, juce::Font::plain)));
        const int err_lines = 3;
        const int err_h = 20 * err_lines;
        g.drawText("Last error:", 4, y, w - 8, 18, juce::Justification::centredLeft);
        y += 20;
        g.drawFittedText(
            m_last_worker_error,
            4,
            y,
            w - 8,
            err_h,
            juce::Justification::topLeft,
            err_lines,
            0.75f);
        y += err_h + 4;
    }

    y += 8;
    g.setColour(dim);
    g.setFont(juce::Font(juce::FontOptions(juce::Font::getDefaultMonospacedFontName(), 20.0f, juce::Font::plain)));
    g.drawText("Source:", 4, y, w / 3, row_height, juce::Justification::centredLeft);
    g.setColour(busy_on);
    g.drawText(m_source_label, 4, y + row_height, w - 16, row_height,
               juce::Justification::centredLeft);
}

} // namespace streamgen
