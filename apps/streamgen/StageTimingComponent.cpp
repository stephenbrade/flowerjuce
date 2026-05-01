#include "StageTimingComponent.h"
#include "LayerCakeLookAndFeel.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace streamgen {

StageTimingComponent::StageTimingComponent()
{
    setOpaque(true);
}

void StageTimingComponent::update(const StageTiming& timing)
{
    m_timing = timing;
    repaint();
}

void StageTimingComponent::paint(juce::Graphics& g)
{
    auto bounds = getLocalBounds();
    auto& lf = getLookAndFeel();
    const juce::Colour panel = lf.findColour(juce::ComboBox::backgroundColourId);
    const juce::Colour terminal = lf.findColour(juce::Label::textColourId);
    const juce::Colour dim = terminal.withAlpha(0.5f);

    g.fillAll(panel);

    const int w = bounds.getWidth();

    g.setColour(terminal);
    g.setFont(juce::Font(juce::FontOptions(juce::Font::getDefaultMonospacedFontName(), 20.0f, juce::Font::plain)));
    g.drawText("TIMING", 4, 4, w - 16, kTitleBottomY - 8, juce::Justification::centredLeft);

    struct StageInfo {
        const char* name;
        double ms;
        juce::Colour colour;
        bool use_for_bar_scale;
    };

    juce::Colour c_prep(0xff88a0b0), c_enc(0xff35c0ff), c_t5(0xff3cff9f), c_cond(0xff9fff6a);
    juce::Colour c_dit(0xffff564a), c_dec(0xfff45bff), c_pipe(0xff6688ff), c_gap(0xffffaa44);
    juce::Colour c_post(0xffc0a888), c_wall(0xfff2b950), c_queue(0xffff6688);
    if (auto* lc = dynamic_cast<LayerCakeLookAndFeel*>(&lf))
    {
        c_enc = lc->getLayerColour(1).brighter(0.4f);
        c_t5 = lc->getLayerColour(4).brighter(0.4f);
        c_dit = lc->getLayerColour(0).brighter(0.4f);
        c_dec = lc->getLayerColour(5).brighter(0.4f);
        c_wall = lc->getLayerColour(2).brighter(0.4f);
    }

    StageInfo stages[] = {
        {"Q·age",     m_timing.queue_age_ms,               c_queue, true},
        {"Prep",      m_timing.prep_ms,                    c_prep,  true},
        {"Pr Tok",    m_timing.prep_tokenize_ms,           c_prep,  true},
        {"Pr Snap",   m_timing.prep_snapshot_ms,           c_prep,  true},
        {"Pr LCtrl",  m_timing.prep_live_controls_ms,      c_prep,  true},
        {"Pr RMS",    m_timing.prep_whale_rms_ms,          c_prep,  true},
        {"Pr CQT",    m_timing.prep_whale_cqt_ms,          c_prep,  true},
        {"VAE Enc",   m_timing.vae_encode_ms,              c_enc,   true},
        {"T5",        m_timing.t5_encode_ms,               c_t5,    true},
        {"C·emb",     m_timing.conditioning_number_embed_ms, c_cond, true},
        {"C·asm",     m_timing.conditioning_assemble_ms,   c_cond,  true},
        {"DiT",       m_timing.sampling_total_ms,          c_dit,   true},
        {"VAE Dec",   m_timing.vae_decode_ms,              c_dec,   true},
        {"P·ctrl",    m_timing.pipeline_control_prep_ms,   c_pipe,  true},
        {"Pw RMS",    m_timing.pipeline_whale_rms_build_ms, c_pipe, true},
        {"Pw CQT",    m_timing.pipeline_whale_cqt_build_ms, c_pipe, true},
        {"P·init",    m_timing.pipeline_inpaint_bootstrap_ms, c_pipe, true},
        {"P·blk",     m_timing.pipeline_block_bookkeep_ms, c_pipe, true},
        {"P·pack",    m_timing.pipeline_latent_pack_ms,    c_pipe, true},
        {"P·nz",      m_timing.pipeline_zenon_noise_ms,    c_pipe, true},
        {"PipeΣ",     m_timing.pipeline_report_total_ms,   c_pipe,  true},
        {"Gap",       m_timing.pipeline_bucket_residual_ms,c_gap,   true},
        {"Post",      m_timing.post_ms,                    c_post,  true},
        {"Wr Out",    m_timing.write_output_ms,            c_post,  true},
        {"Wall",      m_timing.total_ms,                   c_wall,  false},
    };

    double max_ms = 1.0;
    for (const auto& s : stages)
    {
        if (s.use_for_bar_scale)
            max_ms = std::max(max_ms, s.ms);
    }

    const int bar_height = kBarRowHeight;
    const int label_width = 112;
    const int value_width = 124;
    const int bar_area_width = juce::jmax(8, w - label_width - value_width - 24);
    int y = kTitleBottomY;

    g.setFont(juce::Font(juce::FontOptions(juce::Font::getDefaultMonospacedFontName(), 17.0f, juce::Font::plain)));

    for (const auto& s : stages)
    {
        g.setColour(dim);
        g.drawText(juce::String::fromUTF8(s.name), 4, y, label_width, bar_height, juce::Justification::centredRight);

        float bar_frac = static_cast<float>(s.ms / max_ms);
        if (!s.use_for_bar_scale)
            bar_frac = juce::jmin(1.0f, bar_frac);

        int bar_width = static_cast<int>(bar_frac * static_cast<float>(bar_area_width));
        bar_width = juce::jmax(bar_width, 1);

        g.setColour(s.colour.withAlpha(0.7f));
        g.fillRect(label_width + 6, y + 1, bar_width, bar_height - 2);

        juce::String val = juce::String(s.ms, 1) + "ms";
        if (std::strcmp(s.name, "DiT") == 0 && m_timing.steps > 0)
            val += " (" + juce::String(m_timing.steps) + " st)";

        g.setColour(terminal);
        g.drawText(val, label_width + bar_area_width + 8, y, value_width, bar_height,
                   juce::Justification::centredLeft);

        y += bar_height + kBarRowGap;
    }
}

} // namespace streamgen
