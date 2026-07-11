#pragma once

#include "GenerationTimelineStore.h"
#include "StreamGenProcessor.h"
#include "InferenceWorker.h"
#include "WaveformTimelineComponent.h"
#include "StageTimingComponent.h"
#include "GenerationStatusComponent.h"
#include "ControlsComponent.h"
#include "MixerComponent.h"
#include "SimulationWindow.h"
#include "WhaleControlsInspectComponent.h"

#include <juce_gui_basics/juce_gui_basics.h>
#include <juce_audio_utils/juce_audio_utils.h>

#include <memory>
#include <string>

namespace streamgen {

/// Main dashboard component for StreamGen Live.
///
/// Composes all sub-components: two scrolling waveforms (streamgen_audio + drums output),
/// stage timing bars, generation status, controls, and mixer.
/// Runs a timer to poll the processor and update the UI.
class StreamGenComponent : public juce::Component,
                           private juce::Timer {
public:
    /// Args:
    ///     processor: The audio processor owning ring buffers and scheduler.
    ///     device_manager: JUCE audio device manager for the settings dialog.
    StreamGenComponent(StreamGenProcessor& processor,
                       juce::AudioDeviceManager& device_manager);

    ~StreamGenComponent() override;

    /// Load the inference pipeline. Must be called after construction.
    ///
    /// Args:
    ///     manifest_path: Path to zenon_pipeline_manifest.json.
    ///     use_cuda: Whether to use CUDA execution provider.
    ///     use_coreml: Whether to use CoreML execution provider (macOS).
    ///     use_mlx_vae: VAE via MLX Metal when sao_inference built with SAO_ENABLE_MLX.
    void load_pipeline(
        const std::string& manifest_path,
        bool use_cuda,
        bool use_coreml = false,
        bool use_mlx_vae = false,
        const std::string& whale_ref_audio_path = {});

    void resized() override;
    void paint(juce::Graphics& g) override;

private:
    void timerCallback() override;
    void show_audio_settings();
    void show_simulation_window();
    void load_warmup_audio();
    void load_loop_input();
    void try_load_default_audio_from_repo(const juce::File& manifest_file);

    /// Set scheduler + UI to default BPM / 4/4 musical grid when default repo test assets are loaded.
    void apply_default_musical_grid_preset();

    /// Re-register the processor with the device manager after pipeline load and recover if I/O is down.
    void reattach_audio_callback_after_pipeline_load();

    /// Stop audio and the inference worker, clear timeline/rings/scheduler transport, then restart.
    void reset_session();

    void reload_pipeline_for_modality(int combo_id);
    void export_streamgen_ring_wav_5s();

    std::string m_pipeline_manifest_path;
    std::string m_whale_ref_audio_path;
    bool m_pipeline_use_cuda = false;
    bool m_pipeline_use_coreml = false;
    bool m_pipeline_use_mlx_vae = false;

    StreamGenProcessor& m_processor;
    juce::AudioDeviceManager& m_device_manager;
    std::unique_ptr<InferenceWorker> m_worker;

    WaveformTimelineComponent m_streamgen_audio_waveform;
    WaveformTimelineComponent m_drums_waveform;
    /// Declared before ``m_timing_viewport`` so the viewport is destroyed first (releases viewed component).
    StageTimingComponent m_stage_timing;
    /// Scroll host: timing content is taller than the sidebar slot after mixer + status.
    juce::Viewport m_timing_viewport;
    GenerationStatusComponent m_gen_status;
    ControlsComponent m_controls;
    WhaleControlsInspectComponent m_whale_controls_inspect;
    MixerComponent m_mixer;

    std::unique_ptr<SimulationWindow> m_simulation_window;

    juce::Label m_title_label;

    std::vector<JobTimelineRecord> m_timeline_paint_cache;
    std::vector<float> m_streamgen_audio_wave_min;
    std::vector<float> m_streamgen_audio_wave_max;
    std::vector<float> m_drums_wave_min;
    std::vector<float> m_drums_wave_max;
    std::vector<float> m_drums_wave_warm_min;
    std::vector<float> m_drums_wave_warm_max;
    std::vector<float> m_drums_wave_gen_min;
    std::vector<float> m_drums_wave_gen_max;
    std::vector<float> m_drums_wave_hold_min;
    std::vector<float> m_drums_wave_hold_max;

    /// Last `wave_w` passed to bucket vectors; skip resize when unchanged.
    int m_waveform_bucket_width = -1;
    bool m_show_controls_inspect = false;
    juce::String m_current_midi_device_id;
};

} // namespace streamgen
