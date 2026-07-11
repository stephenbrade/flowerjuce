#include "ControlsComponent.h"
#include "MusicalTime.h"
#include "StreamGenProcessor.h"
#include "LayerCakeLookAndFeel.h"

namespace streamgen {

namespace {

struct TimeSigPreset {
    int n;
    int d;
    const char* label;
};

constexpr TimeSigPreset k_time_sig_presets[] = {
    {4, 4, "4/4"},
    {3, 4, "3/4"},
    {2, 4, "2/4"},
    {6, 8, "6/8"},
    {5, 4, "5/4"},
    {7, 8, "7/8"},
};

constexpr int k_time_sig_preset_count = static_cast<int>(sizeof(k_time_sig_presets) / sizeof(k_time_sig_presets[0]));

constexpr int k_quantize_item_ids[] = {0, 1, 2, 4, 8};
constexpr int k_quantize_item_count = static_cast<int>(sizeof(k_quantize_item_ids) / sizeof(k_quantize_item_ids[0]));

constexpr int k_hop_bar_combo_id_half = 1;
constexpr int k_hop_bar_combo_id_one = 2;
constexpr int k_hop_bar_combo_id_two = 3;
constexpr int k_hop_bar_combo_id_three = 4;
constexpr int k_hop_bar_combo_id_four = 5;

constexpr int k_delay_bar_combo_id_zero = 1;
constexpr int k_delay_bar_combo_id_one = 2;
constexpr int k_delay_bar_combo_id_two = 3;
constexpr int k_delay_bar_combo_id_three = 4;
constexpr int k_delay_bar_combo_id_four = 5;

float hop_bars_for_combo_id(int combo_id)
{
    if (combo_id == k_hop_bar_combo_id_half)
        return 0.5f;
    if (combo_id == k_hop_bar_combo_id_one)
        return 1.0f;
    if (combo_id == k_hop_bar_combo_id_two)
        return 2.0f;
    if (combo_id == k_hop_bar_combo_id_three)
        return 3.0f;
    if (combo_id == k_hop_bar_combo_id_four)
        return 4.0f;
    return 1.0f;
}

int combo_id_for_hop_bars(float hop_bars)
{
    if (hop_bars <= 0.625f)
        return k_hop_bar_combo_id_half;
    if (hop_bars <= 1.5f)
        return k_hop_bar_combo_id_one;
    if (hop_bars <= 2.5f)
        return k_hop_bar_combo_id_two;
    if (hop_bars <= 3.5f)
        return k_hop_bar_combo_id_three;
    return k_hop_bar_combo_id_four;
}

float delay_bars_for_combo_id(int combo_id)
{
    if (combo_id == k_delay_bar_combo_id_one)
        return 1.0f;
    if (combo_id == k_delay_bar_combo_id_two)
        return 2.0f;
    if (combo_id == k_delay_bar_combo_id_three)
        return 3.0f;
    if (combo_id == k_delay_bar_combo_id_four)
        return 4.0f;
    return 0.0f;
}

int combo_id_for_delay_bars(float delay_bars)
{
    if (delay_bars <= 0.5f)
        return k_delay_bar_combo_id_zero;
    if (delay_bars <= 1.5f)
        return k_delay_bar_combo_id_one;
    if (delay_bars <= 2.5f)
        return k_delay_bar_combo_id_two;
    if (delay_bars <= 3.5f)
        return k_delay_bar_combo_id_three;
    return k_delay_bar_combo_id_four;
}

} // namespace

ControlsComponent::ControlsComponent()
{
    setOpaque(true);

    addAndMakeVisible(m_group_prompt);
    addAndMakeVisible(m_group_musical);
    addAndMakeVisible(m_group_inference);
    addAndMakeVisible(m_group_session);

    m_group_prompt.toBack();
    m_group_musical.toBack();
    m_group_inference.toBack();
    m_group_session.toBack();

    m_prompt_label.setText("Prompt", juce::dontSendNotification);
    addAndMakeVisible(m_prompt_label);

    m_prompt_editor.setMultiLine(true, true);
    m_prompt_editor.setReturnKeyStartsNewLine(true);
    m_prompt_editor.setText("percussion");
    m_prompt_editor.onFocusLost = [this]()
    {
        if (on_prompt_changed)
            on_prompt_changed(m_prompt_editor.getText());
    };
    addAndMakeVisible(m_prompt_editor);
    m_prompt_editor.setFont(juce::Font(juce::FontOptions(juce::Font::getDefaultMonospacedFontName(), 28.0f, juce::Font::plain)));

    m_musical_time_toggle.onClick = [this]()
    {
        if (on_musical_time_changed)
            on_musical_time_changed(m_musical_time_toggle.getToggleState());
        refresh_musical_hop_delay_visibility();
    };
    addAndMakeVisible(m_musical_time_toggle);

    m_bpm_label.setText("BPM", juce::dontSendNotification);
    addAndMakeVisible(m_bpm_label);

    m_bpm_slider.setRange(20.0, 400.0, 0.5);
    m_bpm_slider.setValue(static_cast<double>(kStreamGenDefaultBpm));
    m_bpm_slider.setTextBoxStyle(juce::Slider::TextBoxRight, false, 104, 40);
    m_bpm_slider.onValueChange = [this]()
    {
        if (on_bpm_changed)
            on_bpm_changed(static_cast<float>(m_bpm_slider.getValue()));
    };
    addAndMakeVisible(m_bpm_slider);

    m_time_sig_label.setText("Sig", juce::dontSendNotification);
    addAndMakeVisible(m_time_sig_label);

    for (int i = 0; i < k_time_sig_preset_count; ++i)
        m_time_sig_combo.addItem(k_time_sig_presets[i].label, i + 1);
    m_time_sig_combo.setSelectedItemIndex(0, juce::dontSendNotification);
    m_time_sig_combo.onChange = [this]()
    {
        const int idx = m_time_sig_combo.getSelectedItemIndex();
        if (idx < 0 || idx >= k_time_sig_preset_count)
            return;
        const auto& pre = k_time_sig_presets[idx];
        if (on_time_signature_changed)
            on_time_signature_changed(pre.n, pre.d);
    };
    addAndMakeVisible(m_time_sig_combo);

    m_quantize_label.setText("Launch Q", juce::dontSendNotification);
    addAndMakeVisible(m_quantize_label);

    m_quantize_combo.addItem("Off", 1);
    m_quantize_combo.addItem("1 beat", 2);
    m_quantize_combo.addItem("2 beats", 3);
    m_quantize_combo.addItem("4 beats", 4);
    m_quantize_combo.addItem("8 beats", 5);
    m_quantize_combo.setSelectedId(1, juce::dontSendNotification);
    m_quantize_combo.onChange = [this]()
    {
        const int idx = m_quantize_combo.getSelectedItemIndex();
        if (idx < 0 || idx >= k_quantize_item_count)
            return;
        if (on_quantize_launch_changed)
            on_quantize_launch_changed(k_quantize_item_ids[idx]);
    };
    addAndMakeVisible(m_quantize_combo);

    m_hop_label.setText("Hop (s):", juce::dontSendNotification);
    addAndMakeVisible(m_hop_label);

    m_hop_slider.setRange(0.5, 15.0, 0.1);
    m_hop_slider.setValue(6.0);
    m_hop_slider.setTextBoxStyle(juce::Slider::TextBoxRight, false, 100, 40);
    m_hop_slider.onValueChange = [this]()
    {
        if (on_hop_changed)
            on_hop_changed(static_cast<float>(m_hop_slider.getValue()));
    };
    addAndMakeVisible(m_hop_slider);

    m_hop_bars_combo.addItem("Hop: 1/2 bar", k_hop_bar_combo_id_half);
    m_hop_bars_combo.addItem("Hop: 1 bar", k_hop_bar_combo_id_one);
    m_hop_bars_combo.addItem("Hop: 2 bars", k_hop_bar_combo_id_two);
    m_hop_bars_combo.addItem("Hop: 3 bars", k_hop_bar_combo_id_three);
    m_hop_bars_combo.addItem("Hop: 4 bars", k_hop_bar_combo_id_four);
    m_hop_bars_combo.setSelectedId(k_hop_bar_combo_id_one, juce::dontSendNotification);
    m_hop_bars_combo.onChange = [this]()
    {
        if (on_hop_bars_changed)
            on_hop_bars_changed(hop_bars_for_combo_id(m_hop_bars_combo.getSelectedId()));
    };
    addAndMakeVisible(m_hop_bars_combo);

    m_schedule_delay_label.setText("Land delay (s):", juce::dontSendNotification);
    addAndMakeVisible(m_schedule_delay_label);

    m_schedule_delay_slider.setRange(0.0, 30.0, 0.25);
    m_schedule_delay_slider.setValue(0.0);
    m_schedule_delay_slider.setTextBoxStyle(juce::Slider::TextBoxRight, false, 104, 40);
    m_schedule_delay_slider.onValueChange = [this]()
    {
        if (on_schedule_delay_changed)
            on_schedule_delay_changed(static_cast<float>(m_schedule_delay_slider.getValue()));
    };
    addAndMakeVisible(m_schedule_delay_slider);

    m_schedule_delay_bars_combo.addItem("Land: 0 bars", k_delay_bar_combo_id_zero);
    m_schedule_delay_bars_combo.addItem("Land: 1 bar", k_delay_bar_combo_id_one);
    m_schedule_delay_bars_combo.addItem("Land: 2 bars", k_delay_bar_combo_id_two);
    m_schedule_delay_bars_combo.addItem("Land: 3 bars", k_delay_bar_combo_id_three);
    m_schedule_delay_bars_combo.addItem("Land: 4 bars", k_delay_bar_combo_id_four);
    m_schedule_delay_bars_combo.setSelectedId(k_delay_bar_combo_id_zero, juce::dontSendNotification);
    m_schedule_delay_bars_combo.onChange = [this]()
    {
        if (on_schedule_delay_bars_changed)
            on_schedule_delay_bars_changed(delay_bars_for_combo_id(m_schedule_delay_bars_combo.getSelectedId()));
    };
    addAndMakeVisible(m_schedule_delay_bars_combo);

    m_click_track_toggle.onClick = [this]()
    {
        if (on_click_track_enabled_changed)
            on_click_track_enabled_changed(m_click_track_toggle.getToggleState());
    };
    addAndMakeVisible(m_click_track_toggle);

    m_click_vol_label.setText("Click gain", juce::dontSendNotification);
    addAndMakeVisible(m_click_vol_label);

    m_click_volume_slider.setRange(0.0, 1.0, 0.01);
    m_click_volume_slider.setValue(0.35);
    m_click_volume_slider.setTextBoxStyle(juce::Slider::TextBoxRight, false, 88, 40);
    m_click_volume_slider.onValueChange = [this]()
    {
        if (on_click_track_volume_changed)
            on_click_track_volume_changed(static_cast<float>(m_click_volume_slider.getValue()));
    };
    addAndMakeVisible(m_click_volume_slider);

    m_keep_ratio_label.setText("Keep:", juce::dontSendNotification);
    addAndMakeVisible(m_keep_ratio_label);

    m_keep_ratio_slider.setRange(0.0, 0.9, 0.05);
    m_keep_ratio_slider.setValue(0.5);
    m_keep_ratio_slider.setTextBoxStyle(juce::Slider::TextBoxRight, false, 100, 40);
    m_keep_ratio_slider.onValueChange = [this]()
    {
        if (on_keep_ratio_changed)
            on_keep_ratio_changed(static_cast<float>(m_keep_ratio_slider.getValue()));
    };
    addAndMakeVisible(m_keep_ratio_slider);

    m_steps_label.setText("Steps:", juce::dontSendNotification);
    addAndMakeVisible(m_steps_label);

    m_steps_slider.setRange(1.0, 50.0, 1.0);
    m_steps_slider.setValue(8.0);
    m_steps_slider.setNumDecimalPlacesToDisplay(0);
    m_steps_slider.setSliderSnapsToMousePosition(true);
    m_steps_slider.setVelocityBasedMode(false);
    m_steps_slider.setTextBoxStyle(juce::Slider::TextBoxRight, false, 104, 40);
    m_steps_slider.onValueChange = [this]()
    {
        if (on_steps_changed)
            on_steps_changed(static_cast<int>(m_steps_slider.getValue()));
    };
    addAndMakeVisible(m_steps_slider);

    m_cfg_label.setText("CFG:", juce::dontSendNotification);
    addAndMakeVisible(m_cfg_label);

    m_cfg_slider.setRange(0.0, 15.0, 0.5);
    m_cfg_slider.setValue(7.0);
    m_cfg_slider.setTextBoxStyle(juce::Slider::TextBoxRight, false, 80, 40);
    m_cfg_slider.onValueChange = [this]()
    {
        if (on_cfg_changed)
            on_cfg_changed(static_cast<float>(m_cfg_slider.getValue()));
    };
    addAndMakeVisible(m_cfg_slider);

    m_input_add_cfg_label.setText("Input CFG:", juce::dontSendNotification);
    addAndMakeVisible(m_input_add_cfg_label);

    m_input_add_cfg_slider.setRange(0.0, 15.0, 0.5);
    m_input_add_cfg_slider.setValue(2.0);
    m_input_add_cfg_slider.setTextBoxStyle(juce::Slider::TextBoxRight, false, 80, 40);
    m_input_add_cfg_slider.onValueChange = [this]()
    {
        if (on_input_add_cfg_changed)
            on_input_add_cfg_changed(static_cast<float>(m_input_add_cfg_slider.getValue()));
    };
    addAndMakeVisible(m_input_add_cfg_slider);
    m_input_add_cfg_label.setVisible(false);
    m_input_add_cfg_slider.setVisible(false);

    m_crossfade_label.setText("Crossfade:", juce::dontSendNotification);
    addAndMakeVisible(m_crossfade_label);

    m_crossfade_slider.setRange(0.0, 500.0, 1.0);
    m_crossfade_slider.setValue(100.0);
    m_crossfade_slider.setNumDecimalPlacesToDisplay(0);
    m_crossfade_slider.setTextBoxStyle(juce::Slider::TextBoxRight, false, 80, 40);
    m_crossfade_slider.setTextValueSuffix(" ms");
    m_crossfade_slider.onValueChange = [this]()
    {
        if (on_crossfade_ms_changed)
            on_crossfade_ms_changed(static_cast<int>(m_crossfade_slider.getValue()));
    };
    addAndMakeVisible(m_crossfade_slider);

    m_median_filter_label.setText("Median Filt:", juce::dontSendNotification);
    addAndMakeVisible(m_median_filter_label);
    m_median_filter_combo.addItem("Off (1)", 1);
    m_median_filter_combo.addItem("3", 3);
    m_median_filter_combo.addItem("5", 5);
    m_median_filter_combo.addItem("7", 7);
    m_median_filter_combo.setSelectedId(7, juce::dontSendNotification);
    m_median_filter_combo.onChange = [this]()
    {
        if (on_median_filter_changed)
            on_median_filter_changed(m_median_filter_combo.getSelectedId());
    };
    addAndMakeVisible(m_median_filter_combo);

    m_cqt_topk_label.setText("CQT top-k:", juce::dontSendNotification);
    addAndMakeVisible(m_cqt_topk_label);
    m_cqt_topk_combo.addItem("1", 1);
    m_cqt_topk_combo.addItem("2", 2);
    m_cqt_topk_combo.addItem("4", 4);
    m_cqt_topk_combo.addItem("8", 8);
    m_cqt_topk_combo.setSelectedId(4, juce::dontSendNotification);
    m_cqt_topk_combo.onChange = [this]()
    {
        if (on_cqt_top_k_changed)
            on_cqt_top_k_changed(m_cqt_topk_combo.getSelectedId());
    };
    addAndMakeVisible(m_cqt_topk_combo);

    m_midi_cqt_toggle.setToggleState(false, juce::dontSendNotification);
    m_midi_cqt_toggle.onClick = [this]()
    {
        if (on_midi_cqt_augment_changed)
            on_midi_cqt_augment_changed(m_midi_cqt_toggle.getToggleState());
    };
    addAndMakeVisible(m_midi_cqt_toggle);

    m_midi_device_label.setText("MIDI in:", juce::dontSendNotification);
    addAndMakeVisible(m_midi_device_label);
    m_midi_device_combo.addItem("None", 1);
    m_midi_device_combo.setSelectedId(1, juce::dontSendNotification);
    m_midi_device_combo.onChange = [this]()
    {
        if (on_midi_device_changed)
        {
            const int sel = m_midi_device_combo.getSelectedId();
            const int idx = sel - 2;
            juce::String device_id;
            if (idx >= 0 && idx < m_midi_device_ids.size())
                device_id = m_midi_device_ids[idx];
            on_midi_device_changed(device_id);
        }
    };
    addAndMakeVisible(m_midi_device_combo);

    m_midi_scan_button.onClick = [this]() { refresh_midi_devices(); };
    addAndMakeVisible(m_midi_scan_button);

    m_pipeline_modality_label.setText("Pipeline", juce::dontSendNotification);
    addAndMakeVisible(m_pipeline_modality_label);
    m_pipeline_modality_combo.addItem("Zenon (inpaint)", 1);
    m_pipeline_modality_combo.addItem("Whale (block-AR)", 2);
    m_pipeline_modality_combo.addItem("FSD50K (block-AR)", 3);
    m_pipeline_modality_combo.addItem("SAOS Self-Forcing", 4);
    m_pipeline_modality_combo.addItem("Enc-Dec 192 (block-AR)", 5);
    m_pipeline_modality_combo.addItem("Enc-Dec 230 (block-AR)", 6);
    m_pipeline_modality_combo.setSelectedId(1, juce::dontSendNotification);
    m_pipeline_modality_combo.onChange = [this]()
    {
        if (on_pipeline_modality_changed)
            on_pipeline_modality_changed(m_pipeline_modality_combo.getSelectedId());
    };
    addAndMakeVisible(m_pipeline_modality_combo);

    LayerCakeLookAndFeel::setControlButtonType(m_warmup_audio_button, LayerCakeLookAndFeel::ControlButtonType::Preset);
    m_warmup_audio_button.onClick = [this]()
    {
        if (on_warmup_audio_clicked)
            on_warmup_audio_clicked();
    };
    addAndMakeVisible(m_warmup_audio_button);

    m_warmup_audio_route_toggle.onClick = [this]()
    {
        if (on_warmup_audio_route_toggled)
            on_warmup_audio_route_toggled(m_warmup_audio_route_toggle.getToggleState());
    };
    addAndMakeVisible(m_warmup_audio_route_toggle);

    LayerCakeLookAndFeel::setControlButtonType(m_loop_input_button, LayerCakeLookAndFeel::ControlButtonType::Preset);
    m_loop_input_button.onClick = [this]()
    {
        if (on_loop_input_clicked)
            on_loop_input_clicked();
    };
    addAndMakeVisible(m_loop_input_button);

    m_loop_last_gen_toggle.setToggleState(true, juce::dontSendNotification);
    m_loop_last_gen_toggle.onClick = [this]()
    {
        if (on_loop_last_generation_changed)
            on_loop_last_generation_changed(m_loop_last_gen_toggle.getToggleState());
    };
    addAndMakeVisible(m_loop_last_gen_toggle);

    LayerCakeLookAndFeel::setControlButtonType(m_simulate_button, LayerCakeLookAndFeel::ControlButtonType::Trigger);
    m_simulate_button.onClick = [this]()
    {
        if (on_simulate_clicked)
            on_simulate_clicked();
    };
    addAndMakeVisible(m_simulate_button);

    LayerCakeLookAndFeel::setControlButtonType(m_audio_settings_button, LayerCakeLookAndFeel::ControlButtonType::Clock);
    m_audio_settings_button.onClick = [this]()
    {
        if (on_audio_settings_clicked)
            on_audio_settings_clicked();
    };
    addAndMakeVisible(m_audio_settings_button);

    LayerCakeLookAndFeel::setControlButtonType(m_reset_button, LayerCakeLookAndFeel::ControlButtonType::Record);
    m_reset_button.onClick = [this]()
    {
        if (on_reset_clicked)
            on_reset_clicked();
    };
    addAndMakeVisible(m_reset_button);

    LayerCakeLookAndFeel::setControlButtonType(
        m_export_streamgen_ring_button, LayerCakeLookAndFeel::ControlButtonType::Trigger);
    m_export_streamgen_ring_button.onClick = [this]()
    {
        if (on_export_streamgen_ring_clicked)
            on_export_streamgen_ring_clicked();
    };
    addAndMakeVisible(m_export_streamgen_ring_button);

    m_generation_toggle.onClick = [this]()
    {
        if (on_generation_enabled_changed)
            on_generation_enabled_changed(m_generation_toggle.getToggleState());
    };
    addAndMakeVisible(m_generation_toggle);

    m_inspect_controls_toggle.onClick = [this]()
    {
        if (on_inspect_controls_changed)
            on_inspect_controls_changed(m_inspect_controls_toggle.getToggleState());
    };
    addAndMakeVisible(m_inspect_controls_toggle);

    refresh_musical_hop_delay_visibility();
}

void ControlsComponent::refresh_musical_hop_delay_visibility()
{
    const bool musical = m_musical_time_toggle.getToggleState();
    m_hop_slider.setVisible(!musical);
    m_hop_bars_combo.setVisible(musical);
    m_schedule_delay_slider.setVisible(!musical);
    m_schedule_delay_bars_combo.setVisible(musical);
    if (musical)
    {
        m_hop_label.setText("Hop (bars):", juce::dontSendNotification);
        m_schedule_delay_label.setText("Land delay (bars):", juce::dontSendNotification);
    }
    else
    {
        m_hop_label.setText("Hop (s):", juce::dontSendNotification);
        m_schedule_delay_label.setText("Land delay (s):", juce::dontSendNotification);
    }
    refresh_click_track_control_enabled_state();
}

void ControlsComponent::refresh_click_track_control_enabled_state()
{
    const bool musical = m_musical_time_toggle.getToggleState();
    m_click_track_toggle.setEnabled(musical);
    m_click_vol_label.setEnabled(musical);
    m_click_volume_slider.setEnabled(musical);
}

void ControlsComponent::set_pipeline_modality_combo_id(int id, juce::NotificationType notification)
{
    m_pipeline_modality_combo.setSelectedId(id, notification);
}

void ControlsComponent::set_whale_keep_ratio_locked(bool locked, float display_keep)
{
    if (locked)
    {
        m_keep_ratio_label.setText("Keep (fixed T=255):", juce::dontSendNotification);
        m_keep_ratio_slider.setEnabled(false);
        m_keep_ratio_slider.setValue(static_cast<double>(display_keep), juce::dontSendNotification);
    }
    else
    {
        m_keep_ratio_label.setText("Keep:", juce::dontSendNotification);
        m_keep_ratio_slider.setEnabled(true);
        m_keep_ratio_slider.setValue(static_cast<double>(display_keep), juce::dontSendNotification);
    }
    repaint();
}

void ControlsComponent::set_whale_cfg_steps_defaults(bool whale_mode)
{
    if (whale_mode)
    {
        m_cfg_label.setText("CFG (locked):", juce::dontSendNotification);
        m_cfg_slider.setValue(1.0, juce::dontSendNotification);
        m_cfg_slider.setEnabled(false);
        m_steps_slider.setValue(50.0, juce::dontSendNotification);

        // Whale block size is fixed at 2048 * 47 = 96256 samples; lock the hop slider so
        // it cannot be accidentally dragged to a mismatched value.
        m_hop_label.setText("Hop (locked):", juce::dontSendNotification);
        m_hop_slider.setEnabled(false);
    }
    else
    {
        m_cfg_label.setText("CFG:", juce::dontSendNotification);
        m_cfg_slider.setEnabled(true);
        m_cfg_slider.setValue(7.0, juce::dontSendNotification);
        m_steps_slider.setValue(8.0, juce::dontSendNotification);

        m_hop_label.setText("Hop (s):", juce::dontSendNotification);
        m_hop_slider.setEnabled(true);
    }
    repaint();
}

void ControlsComponent::set_saos_cfg_steps_defaults(bool saos_mode)
{
    m_input_add_cfg_label.setVisible(saos_mode);
    m_input_add_cfg_slider.setVisible(saos_mode);

    if (saos_mode)
    {
        m_cfg_label.setText("Text CFG:", juce::dontSendNotification);
        m_cfg_slider.setEnabled(true);
        m_cfg_slider.setValue(12.0, juce::dontSendNotification);
        m_input_add_cfg_slider.setValue(2.0, juce::dontSendNotification);
        m_steps_slider.setValue(6.0, juce::dontSendNotification);

        m_hop_label.setText("Hop (locked):", juce::dontSendNotification);
        m_hop_slider.setEnabled(false);

        m_crossfade_label.setVisible(false);
        m_crossfade_slider.setVisible(false);
    }
    else
    {
        m_crossfade_label.setVisible(true);
        m_crossfade_slider.setVisible(true);
    }
    resized();
    repaint();
}

void ControlsComponent::set_whale_prompt_locked(bool locked, bool reset_prompt_to_percussion_when_unlock)
{
    if (locked)
    {
        m_prompt_label.setText("Prompt (locked):", juce::dontSendNotification);
        m_prompt_editor.setText("whale", false);
        m_prompt_editor.setReadOnly(true);
        m_prompt_editor.setEnabled(false);
    }
    else
    {
        m_prompt_label.setText("Prompt", juce::dontSendNotification);
        m_prompt_editor.setReadOnly(false);
        m_prompt_editor.setEnabled(true);
        if (reset_prompt_to_percussion_when_unlock)
            m_prompt_editor.setText("percussion", false);
    }
    repaint();
}

void ControlsComponent::sync_click_track_from_processor(const StreamGenProcessor& processor)
{
    m_click_track_toggle.setToggleState(
        processor.click_track_enabled.load(std::memory_order_relaxed),
        juce::dontSendNotification);
    m_click_volume_slider.setValue(
        static_cast<double>(processor.click_track_volume.load(std::memory_order_relaxed)),
        juce::dontSendNotification);
    refresh_click_track_control_enabled_state();
}

void ControlsComponent::set_hop_bars_combo_from_value(float hop_bars)
{
    const int id = combo_id_for_hop_bars(hop_bars);
    m_hop_bars_combo.setSelectedId(id, juce::dontSendNotification);
}

void ControlsComponent::set_schedule_delay_bars_combo_from_value(float delay_bars)
{
    const int id = combo_id_for_delay_bars(delay_bars);
    m_schedule_delay_bars_combo.setSelectedId(id, juce::dontSendNotification);
}

void ControlsComponent::paint(juce::Graphics& g)
{
    g.fillAll(getLookAndFeel().findColour(juce::ComboBox::backgroundColourId));
    g.setColour(getLookAndFeel().findColour(juce::ComboBox::outlineColourId).withAlpha(0.45f));
    g.drawHorizontalLine(0, 0.0f, static_cast<float>(getWidth()));
}

void ControlsComponent::sync_inference_controls_from_scheduler(GenerationScheduler& sched)
{
    int med_id = sched.median_filter_size.load(std::memory_order_relaxed);
    if (med_id != 1 && med_id != 3 && med_id != 5 && med_id != 7)
        med_id = 7;
    m_median_filter_combo.setSelectedId(med_id, juce::dontSendNotification);

    int k = sched.cqt_top_k.load(std::memory_order_relaxed);
    if (k != 1 && k != 2 && k != 4 && k != 8)
    {
        k = 4;
        sched.cqt_top_k.store(4, std::memory_order_relaxed);
    }
    m_cqt_topk_combo.setSelectedId(k, juce::dontSendNotification);

    m_midi_cqt_toggle.setToggleState(
        sched.midi_cqt_augment.load(std::memory_order_relaxed),
        juce::dontSendNotification);
}

void ControlsComponent::refresh_midi_devices()
{
    const auto devices = juce::MidiInput::getAvailableDevices();
    DBG("refresh_midi_devices: found " + juce::String(devices.size()) + " device(s)");
    for (int i = 0; i < devices.size(); ++i)
        DBG("  MIDI device [" + juce::String(i) + "] name=\"" + devices[i].name
            + "\" id=\"" + devices[i].identifier + "\"");

    const int prev_sel = m_midi_device_combo.getSelectedId();
    juce::String prev_device_id;
    {
        const int idx = prev_sel - 2;
        if (idx >= 0 && idx < m_midi_device_ids.size())
            prev_device_id = m_midi_device_ids[idx];
    }

    m_midi_device_combo.clear(juce::dontSendNotification);
    m_midi_device_ids.clear();
    m_midi_device_combo.addItem("None", 1);

    int restore_id = 1;
    for (int i = 0; i < devices.size(); ++i)
    {
        const int item_id = i + 2;
        m_midi_device_combo.addItem(devices[i].name, item_id);
        m_midi_device_ids.add(devices[i].identifier);
        if (devices[i].identifier == prev_device_id)
            restore_id = item_id;
    }

    m_midi_device_combo.setSelectedId(restore_id, juce::dontSendNotification);
}

void ControlsComponent::sync_time_mode_from_scheduler(GenerationScheduler& sched, bool loop_last_generation_enabled)
{
    const bool musical = sched.musical_time_enabled.load(std::memory_order_relaxed);
    m_musical_time_toggle.setToggleState(musical, juce::dontSendNotification);

    m_bpm_slider.setValue(static_cast<double>(sched.bpm.load(std::memory_order_relaxed)), juce::dontSendNotification);

    const int sig_n = sched.time_sig_numerator.load(std::memory_order_relaxed);
    const int sig_d = sched.time_sig_denominator.load(std::memory_order_relaxed);
    const int sig_idx = time_sig_combo_index_for(sig_n, sig_d);
    m_time_sig_combo.setSelectedItemIndex(sig_idx, juce::dontSendNotification);

    const int q = sched.quantize_launch_beats.load(std::memory_order_relaxed);
    int q_combo_idx = 0;
    for (int i = 0; i < k_quantize_item_count; ++i)
    {
        if (k_quantize_item_ids[i] == q)
        {
            q_combo_idx = i;
            break;
        }
    }
    m_quantize_combo.setSelectedItemIndex(q_combo_idx, juce::dontSendNotification);

    m_loop_last_gen_toggle.setToggleState(loop_last_generation_enabled, juce::dontSendNotification);

    sync_hop_delay_controls_from_scheduler(sched);
    sync_inference_controls_from_scheduler(sched);
    refresh_musical_hop_delay_visibility();
}

void ControlsComponent::set_loop_last_generation_toggle(bool on, juce::NotificationType notification)
{
    m_loop_last_gen_toggle.setToggleState(on, notification);
}

void ControlsComponent::set_inspect_controls_toggle(bool on, juce::NotificationType notification)
{
    m_inspect_controls_toggle.setToggleState(on, notification);
}

void ControlsComponent::sync_hop_delay_controls_from_scheduler(const GenerationScheduler& sched)
{
    const bool musical = sched.musical_time_enabled.load(std::memory_order_relaxed);
    if (musical)
    {
        set_hop_bars_combo_from_value(sched.hop_bars.load(std::memory_order_relaxed));
        set_schedule_delay_bars_combo_from_value(sched.schedule_delay_bars.load(std::memory_order_relaxed));
    }
    else
    {
        const double hop_val = static_cast<double>(sched.hop_seconds.load(std::memory_order_relaxed));
        const double hop_min = juce::jmin(0.5, hop_val);
        m_hop_slider.setRange(hop_min, 15.0, 0.1);
        m_hop_slider.setValue(hop_val, juce::dontSendNotification);
        m_schedule_delay_slider.setRange(0.0, 30.0, 0.25);
        m_schedule_delay_slider.setValue(
            static_cast<double>(sched.schedule_delay_seconds.load(std::memory_order_relaxed)),
            juce::dontSendNotification);
    }
}

int ControlsComponent::time_sig_combo_index_for(int numerator, int denominator)
{
    for (int i = 0; i < k_time_sig_preset_count; ++i)
    {
        if (k_time_sig_presets[i].n == numerator && k_time_sig_presets[i].d == denominator)
            return i;
    }
    return 0;
}

void ControlsComponent::set_warmup_audio_route_toggle(bool route_to_output, juce::NotificationType notification)
{
    m_warmup_audio_route_toggle.setToggleState(route_to_output, notification);
}

void ControlsComponent::set_warmup_audio_route_enabled(bool enabled)
{
    m_warmup_audio_route_toggle.setEnabled(enabled);
}

void ControlsComponent::layout_prompt_block(juce::Rectangle<int> inner)
{
    const int label_h = 36;
    auto label_row = inner.removeFromTop(label_h);
    m_prompt_label.setBounds(label_row);
    inner.removeFromTop(8);
    m_prompt_editor.setBounds(inner);
}

void ControlsComponent::layout_musical_rows(juce::Rectangle<int> inner)
{
    const int row_h = 52;
    const int spacing = 8;
    const int musical_toggle_w = 200;
    const int bpm_lbl = 72;
    const int bpm_sl = 216;
    const int sig_lbl = 56;
    const int sig_cb = 144;
    const int q_lbl = 112;
    const int q_cb = 192;
    const int hop_lbl = 192;

    auto row = inner.removeFromTop(row_h);
    m_musical_time_toggle.setBounds(row.removeFromLeft(musical_toggle_w));
    row.removeFromLeft(spacing);
    m_bpm_label.setBounds(row.removeFromLeft(bpm_lbl));
    m_bpm_slider.setBounds(row.removeFromLeft(bpm_sl));
    row.removeFromLeft(spacing);
    m_time_sig_label.setBounds(row.removeFromLeft(sig_lbl));
    m_time_sig_combo.setBounds(row.removeFromLeft(sig_cb));
    row.removeFromLeft(spacing);
    m_quantize_label.setBounds(row.removeFromLeft(q_lbl));
    m_quantize_combo.setBounds(row.removeFromLeft(q_cb));

    inner.removeFromTop(spacing);
    row = inner.removeFromTop(row_h);
    m_hop_label.setBounds(row.removeFromLeft(hop_lbl));
    const auto hop_val_bounds = row.removeFromLeft(juce::jmax(320, row.getWidth() / 2 - 120));
    m_hop_slider.setBounds(hop_val_bounds);
    m_hop_bars_combo.setBounds(hop_val_bounds);
    row.removeFromLeft(spacing);
    m_schedule_delay_label.setBounds(row.removeFromLeft(224));
    const auto delay_val_bounds = row;
    m_schedule_delay_slider.setBounds(delay_val_bounds);
    m_schedule_delay_bars_combo.setBounds(delay_val_bounds);

    inner.removeFromTop(spacing);
    row = inner.removeFromTop(row_h);
    m_click_track_toggle.setBounds(row.removeFromLeft(216));
    row.removeFromLeft(spacing);
    m_click_vol_label.setBounds(row.removeFromLeft(144));
    m_click_volume_slider.setBounds(row.removeFromLeft(juce::jmin(320, row.getWidth())));
}

void ControlsComponent::layout_inference_rows(juce::Rectangle<int> inner)
{
    const int row_h = 52;
    const int spacing = 8;
    const int lbl = 104;

    auto row0 = inner.removeFromTop(row_h);
    m_pipeline_modality_label.setBounds(row0.removeFromLeft(112));
    m_pipeline_modality_combo.setBounds(row0.removeFromLeft(320));

    inner.removeFromTop(spacing);
    auto row1 = inner.removeFromTop(row_h);
    auto left = row1.removeFromLeft(row1.getWidth() / 2 - spacing / 2);
    auto right = row1;
    m_keep_ratio_label.setBounds(left.removeFromLeft(lbl));
    m_keep_ratio_slider.setBounds(left);
    m_steps_label.setBounds(right.removeFromLeft(lbl));
    m_steps_slider.setBounds(right);

    inner.removeFromTop(spacing);
    auto row2 = inner.removeFromTop(row_h);
    auto cfg_half = row2.removeFromLeft(row2.getWidth() / 2 - spacing / 2);
    auto xfade_half = row2;
    m_cfg_label.setBounds(cfg_half.removeFromLeft(lbl));
    m_cfg_slider.setBounds(cfg_half);
    if (m_input_add_cfg_slider.isVisible())
    {
        m_input_add_cfg_label.setBounds(xfade_half.removeFromLeft(lbl));
        m_input_add_cfg_slider.setBounds(xfade_half);
    }
    else
    {
        m_crossfade_label.setBounds(xfade_half.removeFromLeft(lbl));
        m_crossfade_slider.setBounds(xfade_half);
    }

    inner.removeFromTop(spacing);
    auto row3 = inner.removeFromTop(row_h);
    m_median_filter_label.setBounds(row3.removeFromLeft(lbl));
    m_median_filter_combo.setBounds(row3.removeFromLeft(100));
    row3.removeFromLeft(12);
    m_cqt_topk_label.setBounds(row3.removeFromLeft(90));
    m_cqt_topk_combo.setBounds(row3.removeFromLeft(72));

    inner.removeFromTop(spacing);
    auto row4 = inner.removeFromTop(row_h);
    m_midi_cqt_toggle.setBounds(row4.removeFromLeft(120));
    row4.removeFromLeft(12);
    m_midi_device_label.setBounds(row4.removeFromLeft(72));
    m_midi_device_combo.setBounds(row4.removeFromLeft(220));
    row4.removeFromLeft(8);
    m_midi_scan_button.setBounds(row4.removeFromLeft(60));
}

void ControlsComponent::layout_session_rows(juce::Rectangle<int> inner)
{
    const int row_h = 52;
    const int spacing = 8;
    const int btn_w = 224;
    const int small_toggle_w = 184;
    const int generation_toggle_w = 250;
    const int inspect_toggle_w = 230;
    const int loop_toggle_w = 220;

    auto row = inner.removeFromTop(row_h);
    m_generation_toggle.setBounds(row.removeFromLeft(generation_toggle_w));
    row.removeFromLeft(spacing);
    m_inspect_controls_toggle.setBounds(row.removeFromLeft(inspect_toggle_w));
    row.removeFromLeft(spacing);
    m_loop_last_gen_toggle.setBounds(row.removeFromLeft(loop_toggle_w));
    row.removeFromLeft(spacing);
    m_warmup_audio_button.setBounds(row.removeFromLeft(btn_w));
    row.removeFromLeft(spacing);
    m_warmup_audio_route_toggle.setBounds(row.removeFromLeft(small_toggle_w));
    row.removeFromLeft(spacing);
    m_simulate_button.setBounds(row.removeFromLeft(btn_w));
    row.removeFromLeft(spacing);
    m_audio_settings_button.setBounds(row.removeFromLeft(btn_w));

    inner.removeFromTop(spacing);
    row = inner.removeFromTop(row_h);
    // Reset first so it stays visible when the row is narrow; export uses remaining width.
    constexpr int reset_w = 176;
    m_reset_button.setBounds(row.removeFromLeft(reset_w));
    row.removeFromLeft(spacing);
    m_loop_input_button.setBounds(row.removeFromLeft(btn_w));
    row.removeFromLeft(spacing);
    m_export_streamgen_ring_button.setBounds(row);
}

void ControlsComponent::resized()
{
    auto bounds = getLocalBounds().reduced(12);

    const int group_inset_top = 32;
    const int group_inset_bottom = 16;
    const int group_inset_x = 20;
    const int inter_group = 16;
    const int row_h = 52;
    const int row_spacing = 8;
    const int grid_gutter = 20;
    constexpr int k_prompt_editor_min_height = 152;

    const int prompt_block = group_inset_top + 36 + 8 + k_prompt_editor_min_height + group_inset_bottom;
    const int musical_block = group_inset_top + row_h + row_spacing + row_h + row_spacing + row_h + group_inset_bottom;
    // Five inference rows: pipeline | keep/steps | cfg/crossfade | median + CQT top-k | MIDI toggle + device.
    const int inference_block = group_inset_top + row_h + row_spacing + row_h + row_spacing + row_h
        + row_spacing + row_h + row_spacing + row_h + group_inset_bottom;
    const int session_block = group_inset_top + row_h + row_spacing + row_h + group_inset_bottom;
    const int grid_row_height = juce::jmax(musical_block, inference_block);

    auto pr = bounds.removeFromTop(prompt_block);
    m_group_prompt.setBounds(pr);
    layout_prompt_block(pr.reduced(group_inset_x, group_inset_top).withTrimmedBottom(group_inset_bottom));

    bounds.removeFromTop(inter_group);
    auto grid_bounds = bounds.removeFromTop(grid_row_height);
    const int half_w = (grid_bounds.getWidth() - grid_gutter) / 2;
    auto col_left = grid_bounds.removeFromLeft(half_w);
    grid_bounds.removeFromLeft(grid_gutter);
    auto col_right = grid_bounds;

    m_group_musical.setBounds(col_left);
    layout_musical_rows(col_left.reduced(group_inset_x, group_inset_top).withTrimmedBottom(group_inset_bottom));

    m_group_inference.setBounds(col_right);
    layout_inference_rows(col_right.reduced(group_inset_x, group_inset_top).withTrimmedBottom(group_inset_bottom));

    bounds.removeFromTop(inter_group);
    auto sess = bounds.removeFromTop(session_block);
    m_group_session.setBounds(sess);
    layout_session_rows(sess.reduced(group_inset_x, group_inset_top).withTrimmedBottom(group_inset_bottom));
}

} // namespace streamgen
