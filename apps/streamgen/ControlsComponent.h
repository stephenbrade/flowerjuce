#pragma once

#include "GenerationScheduler.h"
#include <juce_audio_devices/juce_audio_devices.h>
#include <juce_gui_basics/juce_gui_basics.h>
#include <functional>

namespace streamgen {

class StreamGenProcessor;

/// Controls panel grouped into Prompt, Musical time & grid, Inference, and Session / I/O.
class ControlsComponent : public juce::Component {
public:
    ControlsComponent();

    void paint(juce::Graphics& g) override;
    void resized() override;

    // --- Callbacks (set by the parent component) ---
    std::function<void(const juce::String&)> on_prompt_changed;
    std::function<void(float)> on_hop_changed;
    std::function<void(float)> on_hop_bars_changed;
    std::function<void(float)> on_schedule_delay_changed;
    std::function<void(float)> on_schedule_delay_bars_changed;
    std::function<void(float)> on_keep_ratio_changed;
    std::function<void(int)> on_steps_changed;
    std::function<void(float)> on_cfg_changed;
    std::function<void(float)> on_input_add_cfg_changed;
    std::function<void(int)> on_crossfade_ms_changed;
    std::function<void(bool)> on_musical_time_changed;
    std::function<void(float)> on_bpm_changed;
    std::function<void(int, int)> on_time_signature_changed;
    std::function<void(int)> on_quantize_launch_changed;
    std::function<void(bool)> on_loop_last_generation_changed;
    std::function<void()> on_warmup_audio_clicked;
    std::function<void(bool)> on_warmup_audio_route_toggled;
    std::function<void()> on_loop_input_clicked;
    std::function<void()> on_simulate_clicked;
    std::function<void()> on_audio_settings_clicked;
    std::function<void()> on_reset_clicked;
    /// 1 = Zenon, 2 = Whale, 3 = FSD50K, 4 = SAOS Self-Forcing, 5 = Enc-Dec 192, 6 = Enc-Dec 230.
    std::function<void(int)> on_pipeline_modality_changed;
    std::function<void()> on_export_streamgen_ring_clicked;
    std::function<void(bool)> on_generation_enabled_changed;
    std::function<void(bool)> on_inspect_controls_changed;
    std::function<void(bool)> on_click_track_enabled_changed;
    std::function<void(float)> on_click_track_volume_changed;
    std::function<void(int)> on_median_filter_changed;
    std::function<void(int)> on_cqt_top_k_changed;
    std::function<void(bool)> on_midi_cqt_augment_changed;
    std::function<void(juce::String)> on_midi_device_changed;

    /// Set the prompt text (e.g. when loading saved state).
    void set_prompt(const juce::String& text) { m_prompt_editor.setText(text, false); }

    juce::String get_prompt_text() const { return m_prompt_editor.getText(); }

    /// Sync musical toggle, BPM, sig, quantize, hop, land delay, and loop-last toggle (no callbacks).
    void sync_time_mode_from_scheduler(GenerationScheduler& sched, bool loop_last_generation_enabled);

    /// Sync median filter, CQT top-k, and MIDI CQT augment from scheduler (coerces invalid values; no callbacks).
    void sync_inference_controls_from_scheduler(GenerationScheduler& sched);

    /// Rescan available MIDI input devices and repopulate the dropdown.
    void refresh_midi_devices();

    /// Set loop-last-gen toggle from code (e.g. auto-off when generation disabled).
    void set_loop_last_generation_toggle(bool on, juce::NotificationType notification);

    /// Set inspect-controls toggle from code (e.g. auto-on when Whale pipeline loads).
    void set_inspect_controls_toggle(bool on, juce::NotificationType notification);

    /// After toggling musical mode, refresh hop/land controls from scheduler.
    void sync_hop_delay_controls_from_scheduler(const GenerationScheduler& sched);

    void set_warmup_audio_route_toggle(bool route_to_output, juce::NotificationType notification);

    void set_warmup_audio_route_enabled(bool enabled);

    /// Sync click metronome toggle and volume from processor atomics (no callbacks).
    void sync_click_track_from_processor(const StreamGenProcessor& processor);

    /// Select Zenon (id 1) vs Whale (id 2) without firing `on_pipeline_modality_changed`.
    void set_pipeline_modality_combo_id(int id, juce::NotificationType notification);

    /// Whale: keep ratio is driven by block-AR (208-of-255 latents); disable slider and show `display_keep`.
    void set_whale_keep_ratio_locked(bool locked, float display_keep);

    /// Whale: lock CFG at 1.0 (disabled slider) and set steps to 50; Zenon: restore defaults.
    void set_whale_cfg_steps_defaults(bool whale_mode);

    /// SAOS self-forcing: set text CFG=12, input-add CFG=2, steps=6, show input-add slider.
    void set_saos_cfg_steps_defaults(bool saos_mode);

    /// Whale AR requires the text prompt to be exactly "whale" — empty / other prompts (e.g.
    /// Zenon's "percussion" default) produce corrupted cold-start generations. When locked,
    /// the editor is forced to "whale" and disabled; when unlocked, the editor is re-enabled
    /// and optionally reset to the Zenon default (`reset_prompt_to_percussion_when_unlock`).
    void set_whale_prompt_locked(bool locked, bool reset_prompt_to_percussion_when_unlock = true);

private:
    static int time_sig_combo_index_for(int numerator, int denominator);
    void layout_prompt_block(juce::Rectangle<int> inner);
    void layout_musical_rows(juce::Rectangle<int> inner);
    void layout_inference_rows(juce::Rectangle<int> inner);
    void layout_session_rows(juce::Rectangle<int> inner);
    void refresh_musical_hop_delay_visibility();
    void refresh_click_track_control_enabled_state();
    void set_hop_bars_combo_from_value(float hop_bars);
    void set_schedule_delay_bars_combo_from_value(float delay_bars);

    juce::GroupComponent m_group_prompt{"Prompt"};
    juce::Label m_prompt_label;
    juce::TextEditor m_prompt_editor;

    juce::GroupComponent m_group_musical{"Musical time & grid"};
    juce::ToggleButton m_musical_time_toggle{"Musical time"};

    juce::Label m_bpm_label;
    juce::Slider m_bpm_slider;

    juce::Label m_time_sig_label;
    juce::ComboBox m_time_sig_combo;

    juce::Label m_quantize_label;
    juce::ComboBox m_quantize_combo;

    juce::Label m_hop_label;
    juce::Slider m_hop_slider;
    juce::ComboBox m_hop_bars_combo;

    juce::Label m_schedule_delay_label;
    juce::Slider m_schedule_delay_slider;
    juce::ComboBox m_schedule_delay_bars_combo;

    juce::ToggleButton m_click_track_toggle{"Click track"};
    juce::Label m_click_vol_label;
    juce::Slider m_click_volume_slider;

    juce::GroupComponent m_group_inference{"Inference"};
    juce::Label m_keep_ratio_label;
    juce::Slider m_keep_ratio_slider;

    juce::Label m_steps_label;
    juce::Slider m_steps_slider;

    juce::Label m_cfg_label;
    juce::Slider m_cfg_slider;

    juce::Label m_input_add_cfg_label;
    juce::Slider m_input_add_cfg_slider;

    juce::Label m_crossfade_label;
    juce::Slider m_crossfade_slider;

    juce::Label m_median_filter_label;
    juce::ComboBox m_median_filter_combo;

    juce::Label m_cqt_topk_label;
    juce::ComboBox m_cqt_topk_combo;

    juce::ToggleButton m_midi_cqt_toggle{"MIDI CQT"};

    juce::Label m_midi_device_label;
    juce::ComboBox m_midi_device_combo;
    juce::TextButton m_midi_scan_button{"Scan"};
    juce::StringArray m_midi_device_ids;

    juce::Label m_pipeline_modality_label;
    juce::ComboBox m_pipeline_modality_combo;

    juce::GroupComponent m_group_session{"Session & I/O"};
    juce::ToggleButton m_generation_toggle{"Enable Generation"};
    juce::ToggleButton m_inspect_controls_toggle{"Inspect controls"};
    juce::ToggleButton m_loop_last_gen_toggle{"Loop last gen"};
    juce::TextButton m_warmup_audio_button{"Load Warmup Audio"};
    juce::ToggleButton m_warmup_audio_route_toggle{"Warmup out"};
    juce::TextButton m_loop_input_button{"Load Loop Input"};
    juce::TextButton m_simulate_button{"Simulate..."};
    juce::TextButton m_audio_settings_button{"Audio Settings"};
    juce::TextButton m_reset_button{"Reset"};
    juce::TextButton m_export_streamgen_ring_button{"Export streamgen 5s WAV"};
};

} // namespace streamgen
