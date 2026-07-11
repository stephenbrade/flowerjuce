#include "StreamGenComponent.h"
#include "MusicalTime.h"
#include "StreamGenDebugLog.h"

#include <juce_audio_formats/juce_audio_formats.h>

#include <memory>

namespace streamgen {

namespace {

juce::File resolve_repo_relative_manifest(const juce::String& rel)
{
    juce::File probe = juce::File::getCurrentWorkingDirectory().getChildFile(rel);
    if (probe.existsAsFile())
        return probe;
    juce::File walk = juce::File::getSpecialLocation(juce::File::currentExecutableFile);
    for (int depth = 0; depth < 24; ++depth)
    {
        juce::File candidate = walk.getChildFile(rel);
        if (candidate.existsAsFile())
            return candidate;
        juce::File parent = walk.getParentDirectory();
        if (parent == walk)
            break;
        walk = parent;
    }
    return probe;
}

constexpr const char* k_default_warmup_audio_rel = "tests/streamgen_slakh_test_audio/prefix-130bpm.wav";
constexpr const char* k_default_sim_rel = "tests/streamgen_slakh_test_audio/input-130bpm.wav";

/// Walk parents of `manifest_path` until a known streamgen test audio dir exists (repo layout).
juce::File find_repo_root_with_streamgen_tests(const juce::File& manifest_path)
{
    juce::File start(manifest_path.getFullPathName());
    if (!start.exists())
        return {};
    if (!start.isDirectory())
        start = start.getParentDirectory();
    for (int depth = 0; depth < 40; ++depth)
    {
        const juce::File generic_tests = start.getChildFile("tests/streamgen_test_audio");
        const juce::File slakh_tests = start.getChildFile("tests/streamgen_slakh_test_audio");
        if (generic_tests.isDirectory() || slakh_tests.isDirectory())
            return start;
        const juce::File parent = start.getParentDirectory();
        if (parent == start)
            break;
        start = parent;
    }
    return {};
}

} // namespace

StreamGenComponent::StreamGenComponent(
    StreamGenProcessor& processor,
    juce::AudioDeviceManager& device_manager)
    : m_processor(processor),
      m_device_manager(device_manager)
{
    m_title_label.setText("streamgen live", juce::dontSendNotification);
    m_title_label.setJustificationType(juce::Justification::centred);
    juce::FontOptions title_options(juce::Font::getDefaultMonospacedFontName(), 34.0f, juce::Font::bold);
    m_title_label.setFont(juce::Font(title_options));
    addAndMakeVisible(m_title_label);

    m_streamgen_audio_waveform.set_label("STREAMGEN AUDIO");
    m_drums_waveform.set_label("DRUMS OUTPUT");
    addAndMakeVisible(m_streamgen_audio_waveform);
    addAndMakeVisible(m_drums_waveform);
    addAndMakeVisible(m_whale_controls_inspect);
    addAndMakeVisible(m_timing_viewport);
    m_timing_viewport.setScrollBarsShown(true, false);
    m_timing_viewport.setScrollBarThickness(10);
    m_timing_viewport.setViewedComponent(&m_stage_timing, false);
    addAndMakeVisible(m_gen_status);
    addAndMakeVisible(m_controls);
    addAndMakeVisible(m_mixer);
    m_whale_controls_inspect.setVisible(false);

    // Wire up controls callbacks
    m_controls.on_prompt_changed = [this](const juce::String& text)
    {
        if (m_worker != nullptr)
            m_worker->set_prompt(text.toStdString());
    };

    m_controls.on_hop_changed = [this](float val)
    {
        m_processor.scheduler().hop_seconds.store(val, std::memory_order_relaxed);
    };

    m_controls.on_hop_bars_changed = [this](float bars)
    {
        auto& sched = m_processor.scheduler();
        sched.hop_bars.store(bars, std::memory_order_relaxed);
        const int bpb = juce::jmax(1, sched.time_sig_numerator.load(std::memory_order_relaxed));
        sched.hop_beats.store(bars * static_cast<float>(bpb), std::memory_order_relaxed);
    };

    m_controls.on_keep_ratio_changed = [this](float val)
    {
        auto& sched = m_processor.scheduler();
        if (sched.whale_keep_ratio_is_fixed())
            return;
        sched.keep_ratio.store(val, std::memory_order_relaxed);
        if (!sched.musical_time_enabled.load(std::memory_order_relaxed))
        {
            sched.sync_hop_seconds_to_keep_ratio();
            m_controls.sync_hop_delay_controls_from_scheduler(sched);
        }
    };

    m_controls.on_steps_changed = [this](int val)
    {
        m_processor.scheduler().steps.store(val, std::memory_order_relaxed);
    };

    m_controls.on_cfg_changed = [this](float val)
    {
        m_processor.scheduler().cfg_scale.store(val, std::memory_order_relaxed);
    };

    m_controls.on_input_add_cfg_changed = [this](float val)
    {
        m_processor.scheduler().input_add_cfg_scale.store(val, std::memory_order_relaxed);
    };

    m_controls.on_median_filter_changed = [this](int val)
    {
        m_processor.scheduler().median_filter_size.store(val, std::memory_order_relaxed);
    };

    m_controls.on_cqt_top_k_changed = [this](int val)
    {
        if (val == 1 || val == 2 || val == 4 || val == 8)
            m_processor.scheduler().cqt_top_k.store(val, std::memory_order_relaxed);
    };

    m_controls.on_midi_cqt_augment_changed = [this](bool on)
    {
        m_processor.scheduler().midi_cqt_augment.store(on, std::memory_order_relaxed);
    };

    m_controls.on_midi_device_changed = [this](juce::String device_id)
    {
        if (!m_current_midi_device_id.isEmpty())
            m_device_manager.setMidiInputDeviceEnabled(m_current_midi_device_id, false);

        m_current_midi_device_id = device_id;

        if (!device_id.isEmpty())
            m_device_manager.setMidiInputDeviceEnabled(device_id, true);
    };

    m_controls.refresh_midi_devices();
    juce::Timer::callAfterDelay(1000, [this]() { m_controls.refresh_midi_devices(); });

    m_controls.on_crossfade_ms_changed = [this](int ms)
    {
        if (m_worker != nullptr)
        {
            const int sr = m_processor.current_sample_rate();
            m_worker->crossfade_samples.store(sr * ms / 1000, std::memory_order_relaxed);
        }
    };

    m_controls.on_schedule_delay_changed = [this](float val)
    {
        m_processor.scheduler().schedule_delay_seconds.store(val, std::memory_order_relaxed);
    };

    m_controls.on_schedule_delay_bars_changed = [this](float bars)
    {
        auto& sched = m_processor.scheduler();
        sched.schedule_delay_bars.store(bars, std::memory_order_relaxed);
        const int bpb = juce::jmax(1, sched.time_sig_numerator.load(std::memory_order_relaxed));
        sched.schedule_delay_beats.store(bars * static_cast<float>(bpb), std::memory_order_relaxed);
    };

    m_controls.on_musical_time_changed = [this](bool musical)
    {
        auto& sched = m_processor.scheduler();
        sched.musical_time_enabled.store(musical, std::memory_order_relaxed);
        if (musical && sched.quantize_launch_beats.load(std::memory_order_relaxed) == 0)
        {
            const int bar_beats = juce::jmax(1, sched.time_sig_numerator.load(std::memory_order_relaxed));
            sched.quantize_launch_beats.store(bar_beats, std::memory_order_relaxed);
        }
        m_controls.sync_time_mode_from_scheduler(
            sched,
            m_processor.loop_last_generation.load(std::memory_order_relaxed));
        m_controls.sync_click_track_from_processor(m_processor);
    };

    m_controls.on_bpm_changed = [this](float val)
    {
        m_processor.scheduler().bpm.store(val, std::memory_order_relaxed);
    };

    m_controls.on_time_signature_changed = [this](int n, int d)
    {
        auto& sched = m_processor.scheduler();
        sched.time_sig_numerator.store(n, std::memory_order_relaxed);
        sched.time_sig_denominator.store(d, std::memory_order_relaxed);
        const int bpb = juce::jmax(1, n);
        const float hb = sched.hop_bars.load(std::memory_order_relaxed);
        sched.hop_beats.store(hb * static_cast<float>(bpb), std::memory_order_relaxed);
        const float db = sched.schedule_delay_bars.load(std::memory_order_relaxed);
        sched.schedule_delay_beats.store(db * static_cast<float>(bpb), std::memory_order_relaxed);
    };

    m_controls.on_loop_last_generation_changed = [this](bool enabled)
    {
        m_processor.loop_last_generation.store(enabled, std::memory_order_relaxed);
        if (!enabled)
            m_processor.clear_drums_output_buffers();
    };

    m_controls.on_click_track_enabled_changed = [this](bool enabled)
    {
        m_processor.click_track_enabled.store(enabled, std::memory_order_relaxed);
    };

    m_controls.on_click_track_volume_changed = [this](float v)
    {
        m_processor.click_track_volume.store(v, std::memory_order_relaxed);
    };

    m_controls.on_quantize_launch_changed = [this](int beats)
    {
        m_processor.scheduler().quantize_launch_beats.store(beats, std::memory_order_relaxed);
    };

    m_controls.on_warmup_audio_clicked = [this]() { load_warmup_audio(); };
    m_controls.on_warmup_audio_route_toggled = [this](bool route_to_output)
    {
        m_processor.set_warmup_audio_playing(route_to_output);
    };
    m_controls.on_loop_input_clicked = [this]() { load_loop_input(); };
    m_controls.on_simulate_clicked = [this]() { show_simulation_window(); };
    m_controls.on_audio_settings_clicked = [this]() { show_audio_settings(); };

    m_controls.on_reset_clicked = [this]() { reset_session(); };

    m_controls.on_pipeline_modality_changed = [this](int id) { reload_pipeline_for_modality(id); };
    m_controls.on_export_streamgen_ring_clicked = [this]() { export_streamgen_ring_wav_5s(); };

    m_controls.on_generation_enabled_changed = [this](bool enabled)
    {
        m_processor.scheduler().generation_enabled.store(enabled, std::memory_order_relaxed);
        m_processor.set_loop_input_active(enabled);
        if (!enabled)
        {
            m_processor.loop_last_generation.store(false, std::memory_order_relaxed);
            m_controls.set_loop_last_generation_toggle(false, juce::dontSendNotification);
            m_processor.clear_drums_output_buffers();
        }
        DBG("StreamGenComponent: generation " + juce::String(enabled ? "enabled" : "disabled"));
        streamgen_log("UI: generation_enabled=" + juce::String(enabled ? "true" : "false"));
    };
    m_controls.on_inspect_controls_changed = [this](bool enabled)
    {
        m_show_controls_inspect = enabled;
        m_whale_controls_inspect.setVisible(enabled);
        if (m_worker != nullptr)
            m_worker->set_controls_inspect_enabled(enabled);
        resized();
        streamgen_log("UI: inspect_controls=" + juce::String(enabled ? "true" : "false"));
    };

    m_mixer.on_streamgen_audio_gain_changed = [this](float val)
    {
        m_processor.streamgen_audio_gain.store(val, std::memory_order_relaxed);
    };

    m_mixer.on_drums_gain_changed = [this](float val)
    {
        m_processor.drums_gain.store(val, std::memory_order_relaxed);
    };

    m_mixer.on_loop_input_gain_changed = [this](float val)
    {
        m_processor.loop_input_gain.store(val, std::memory_order_relaxed);
    };

    m_controls.set_warmup_audio_route_enabled(false);

    m_controls.sync_time_mode_from_scheduler(
        m_processor.scheduler(),
        m_processor.loop_last_generation.load(std::memory_order_relaxed));
    m_controls.sync_click_track_from_processor(m_processor);

    setSize(2000, 1440);
    startTimerHz(18);
}

StreamGenComponent::~StreamGenComponent()
{
    stopTimer();
    if (m_worker != nullptr)
        m_worker->stopThread(5000);
}

void StreamGenComponent::load_pipeline(
    const std::string& manifest_path,
    bool use_cuda,
    bool use_coreml,
    bool use_mlx_vae,
    const std::string& whale_ref_audio_path)
{
    streamgen_log("load_pipeline: removeAudioCallback (safe window for processor.configure / ring rebuild)");
    m_device_manager.removeAudioCallback(&m_processor);

    m_worker = std::make_unique<InferenceWorker>(m_processor);

    if (!m_worker->load_pipeline(manifest_path, use_cuda, use_coreml, use_mlx_vae, whale_ref_audio_path))
    {
        DBG("StreamGenComponent: FAILED to load pipeline from " + juceStringFromUtf8View(manifest_path));
        streamgen_log("load_pipeline: FAILED, re-attaching audio callback");
        m_worker.reset();
        reattach_audio_callback_after_pipeline_load();
        return;
    }

    // While the callback is detached, zero playhead/rings/timeline so the first block sees abs=0.
    // Warmup audio uses absolute_sample_pos % loop; this avoids a stale playhead after reload.
    m_processor.reset_timeline_and_transport();

    juce::File manifest_file_juce(juceStringFromUtf8View(manifest_path));
    try_load_default_audio_from_repo(manifest_file_juce);

    const juce::String manifest_basename = manifest_file_juce.getFileName();
    if (manifest_basename == juce::String("whale_pipeline_manifest.json"))
    {
        m_processor.apply_whale_live_scheduler_defaults();
        streamgen_log("load_pipeline: whale live scheduler defaults applied (after default audio)");
        m_controls.set_whale_keep_ratio_locked(
            true,
            m_processor.scheduler().keep_ratio.load(std::memory_order_relaxed));
        m_controls.set_whale_cfg_steps_defaults(true);
        m_controls.set_saos_cfg_steps_defaults(false);
        m_controls.set_whale_prompt_locked(true);
        if (m_worker != nullptr)
            m_worker->set_prompt("whale");

        m_show_controls_inspect = true;
        m_whale_controls_inspect.setVisible(true);
        m_controls.set_inspect_controls_toggle(true, juce::dontSendNotification);

        m_processor.loop_last_generation.store(false, std::memory_order_relaxed);
        m_controls.set_loop_last_generation_toggle(false, juce::dontSendNotification);

        m_mixer.set_drums_gain(2.0f);

        m_streamgen_audio_waveform.set_fixed_display_gain(1.0f);
    }
    else if (manifest_basename == juce::String("fsd50k_pipeline_manifest.json"))
    {
        m_processor.apply_whale_live_scheduler_defaults();
        streamgen_log("load_pipeline: fsd50k live scheduler defaults applied (after default audio)");
        m_controls.set_whale_keep_ratio_locked(
            true,
            m_processor.scheduler().keep_ratio.load(std::memory_order_relaxed));
        m_controls.set_whale_cfg_steps_defaults(true);
        m_controls.set_saos_cfg_steps_defaults(false);
        m_controls.set_whale_prompt_locked(false, false);
        if (m_worker != nullptr)
            m_worker->set_prompt(m_controls.get_prompt_text().toStdString());
    }
    else if (manifest_basename == juce::String("saos_self_forcing_manifest.json"))
    {
        streamgen_log("load_pipeline: SAOS self-forcing scheduler defaults applied");
        m_controls.set_whale_keep_ratio_locked(
            true,
            m_processor.scheduler().keep_ratio.load(std::memory_order_relaxed));
        m_controls.set_whale_cfg_steps_defaults(false);
        m_controls.set_saos_cfg_steps_defaults(true);
        m_controls.set_whale_prompt_locked(false, false);
        const juce::String saos_default_prompt = "Edm, house music, sub bass, soaring synthesizer melodies";
        m_controls.set_prompt(saos_default_prompt);
        if (m_worker != nullptr)
            m_worker->set_prompt(saos_default_prompt.toStdString());
    }
    else
    {
        m_controls.set_whale_keep_ratio_locked(
            false,
            m_processor.scheduler().keep_ratio.load(std::memory_order_relaxed));
        m_controls.set_whale_cfg_steps_defaults(false);
        m_controls.set_saos_cfg_steps_defaults(false);
        m_controls.set_whale_prompt_locked(false);
        if (m_worker != nullptr)
            m_worker->set_prompt("percussion");

        m_streamgen_audio_waveform.set_fixed_display_gain(-1.0f);
    }

    reattach_audio_callback_after_pipeline_load();

    auto& sched = m_processor.scheduler();
    sched.cqt_top_k.store(m_worker->zenon_config().cqt_top_k, std::memory_order_relaxed);
    m_controls.sync_hop_delay_controls_from_scheduler(sched);
    m_controls.sync_inference_controls_from_scheduler(sched);

    m_worker->startThread(juce::Thread::Priority::high);
    m_worker->set_controls_inspect_enabled(m_show_controls_inspect);
    DBG("StreamGenComponent: inference worker started");
    streamgen_log("load_pipeline: worker thread started");

    m_pipeline_manifest_path = manifest_path;
    m_whale_ref_audio_path = whale_ref_audio_path;
    m_pipeline_use_cuda = use_cuda;
    m_pipeline_use_coreml = use_coreml;
    m_pipeline_use_mlx_vae = use_mlx_vae;
    {
        const juce::File mf(juceStringFromUtf8View(manifest_path));
        const juce::String fname = mf.getFileName();
        int pipeline_combo_id = 1;
        if (fname == juce::String("whale_pipeline_manifest.json"))
            pipeline_combo_id = 2;
        else if (fname == juce::String("fsd50k_pipeline_manifest.json"))
            pipeline_combo_id = 3;
        else if (fname == juce::String("saos_self_forcing_manifest.json"))
            pipeline_combo_id = 4;
        m_controls.set_pipeline_modality_combo_id(pipeline_combo_id, juce::dontSendNotification);
    }
}

void StreamGenComponent::reset_session()
{
    streamgen_log("UI: reset_session (stop audio + worker, clear timeline/transport)");
    m_device_manager.removeAudioCallback(&m_processor);
    if (m_worker != nullptr)
        m_worker->stopThread(8000);
    m_processor.reset_timeline_and_transport();
    if (m_worker != nullptr)
        m_worker->clear_whale_block_ar_carry_state();
    if (m_worker != nullptr)
        m_worker->startThread(juce::Thread::Priority::high);
    reattach_audio_callback_after_pipeline_load();
    if (m_simulation_window != nullptr)
        m_simulation_window->sync_from_processor();
}

void StreamGenComponent::reattach_audio_callback_after_pipeline_load()
{
    m_device_manager.addAudioCallback(&m_processor);

    juce::AudioIODevice* dev = m_device_manager.getCurrentAudioDevice();
    const bool playing = dev != nullptr && dev->isPlaying();

    streamgen_log(
        "reattach_audio: dev="
        + (dev != nullptr ? dev->getName() : juce::String("<null>"))
        + " playing=" + juce::String(playing ? "y" : "n")
        + " sr=" + juce::String(m_processor.current_sample_rate())
        + " abs_pos=" + juce::String(m_processor.scheduler().absolute_sample_pos()));

    if (dev == nullptr)
    {
        streamgen_log("reattach_audio: no device; restartLastAudioDevice()");
        m_device_manager.restartLastAudioDevice();
        dev = m_device_manager.getCurrentAudioDevice();
        const bool playing_after = dev != nullptr && dev->isPlaying();
        streamgen_log("reattach_audio: after restart dev="
            + (dev != nullptr ? dev->getName() : juce::String("<null>"))
            + " playing=" + juce::String(playing_after ? "y" : "n"));
        return;
    }

    if (!playing)
    {
        streamgen_log("reattach_audio: device not playing; closeAudioDevice + restartLastAudioDevice");
        m_device_manager.closeAudioDevice();
        m_device_manager.restartLastAudioDevice();
        dev = m_device_manager.getCurrentAudioDevice();
        streamgen_log("reattach_audio: after cycle dev="
            + (dev != nullptr ? dev->getName() : juce::String("<null>"))
            + " playing=" + juce::String(dev != nullptr && dev->isPlaying() ? "y" : "n"));
    }
}

void StreamGenComponent::resized()
{
    auto bounds = getLocalBounds();

    const int title_height = 60;
    const int sidebar_width = 320;
    // Controls: full-width prompt, (musical | inference) grid row, full-width session.
    // Must fit ``ControlsComponent::resized`` vertical stack (inference block includes
    // median/CQT row + MIDI row) so nothing in the Inference group is clipped.
    const int controls_height = 800;
    const int waveform_min_height = 200;
    const int mixer_width = 160;

    // Title bar
    m_title_label.setBounds(bounds.removeFromTop(title_height));

    // Controls at the bottom
    m_controls.setBounds(bounds.removeFromBottom(controls_height));

    // Right sidebar: timing + status + mixer stacked vertically
    auto sidebar = bounds.removeFromRight(sidebar_width);
    m_mixer.setBounds(sidebar.removeFromBottom(360));
    m_gen_status.setBounds(sidebar.removeFromBottom(sidebar.getHeight() / 2));
    m_timing_viewport.setBounds(sidebar);
    m_stage_timing.setSize(
        juce::jmax(1, m_timing_viewport.getWidth() - m_timing_viewport.getScrollBarThickness()),
        StageTimingComponent::preferred_content_height());

    // Main area: two waveforms stacked + optional whale controls panel
    constexpr int whale_controls_height = 210;
    const bool show_controls_panel = m_show_controls_inspect;
    juce::Rectangle<int> controls_panel_bounds;
    if (show_controls_panel)
    {
        controls_panel_bounds = bounds.removeFromBottom(whale_controls_height);
        controls_panel_bounds = controls_panel_bounds.reduced(0, 4);
    }
    m_whale_controls_inspect.setBounds(controls_panel_bounds);

    int available_height = bounds.getHeight();
    int waveform_height = std::max(waveform_min_height, available_height / 2);

    m_streamgen_audio_waveform.setBounds(bounds.removeFromTop(waveform_height));
    m_drums_waveform.setBounds(bounds);
}

void StreamGenComponent::paint(juce::Graphics& g)
{
    g.fillAll(getLookAndFeel().findColour(juce::ResizableWindow::backgroundColourId));
}

void StreamGenComponent::timerCallback()
{
    auto& sched_for_timer = m_processor.scheduler();
    const bool worker_busy = sched_for_timer.status.worker_busy.load(std::memory_order_relaxed);

    int sr = m_processor.current_sample_rate();
    int64_t abs_pos = sched_for_timer.absolute_sample_pos();

    static int ui_tick = 0;
    ++ui_tick;
    if (ui_tick <= 8 || ui_tick % 40 == 0)
    {
        auto* dev = m_device_manager.getCurrentAudioDevice();
        streamgen_log("UI timer: abs_pos=" + juce::String(abs_pos) + " sr=" + juce::String(sr)
            + " gen_en=" + juce::String(m_processor.scheduler().generation_enabled.load() ? 1 : 0)
            + " queue=" + juce::String(m_processor.scheduler().status.queue_depth.load())
            + " device=" + (dev != nullptr ? dev->getName() : juce::String("<none>"))
            + " playing=" + juce::String(dev != nullptr && dev->isPlaying() ? "y" : "n"));
    }
    const float visible_seconds = 30.0f;
    int visible_samples = static_cast<int>(visible_seconds * static_cast<float>(sr));

    m_streamgen_audio_waveform.set_visible_duration(visible_seconds);
    m_drums_waveform.set_visible_duration(visible_seconds);

    auto& sched = sched_for_timer;
    const bool musical = sched.musical_time_enabled.load(std::memory_order_relaxed);
    const float bpm = sched.bpm.load(std::memory_order_relaxed);
    const int sig_n = sched.time_sig_numerator.load(std::memory_order_relaxed);
    const int sig_d = sched.time_sig_denominator.load(std::memory_order_relaxed);
    m_streamgen_audio_waveform.set_time_axis_for_paint(musical, bpm, sig_n, sig_d);
    m_drums_waveform.set_time_axis_for_paint(musical, bpm, sig_n, sig_d);

    const bool skip_timeline_tick = worker_busy && (ui_tick % 2 != 0);
    if (!skip_timeline_tick)
    {
        if (m_processor.timeline_store() != nullptr)
            m_timeline_paint_cache = m_processor.timeline_store()->snapshot_intersecting(
                abs_pos, sr, visible_seconds);
        else
            m_timeline_paint_cache.clear();
    }

    // Waveforms: one bucket column per panel pixel (capped); ~30s window with playhead at
    // k_timeline_playhead_past_fraction (see GenerationTimelineStore.h).
    constexpr int k_waveform_buckets_max = 2048;
    const int panel_w = juce::jmax(1, juce::jmin(m_streamgen_audio_waveform.getWidth(), m_drums_waveform.getWidth()));
    const int wave_w = juce::jmin(k_waveform_buckets_max, panel_w);
    if (wave_w != m_waveform_bucket_width)
    {
        m_waveform_bucket_width = wave_w;
        const size_t w = static_cast<size_t>(wave_w);
        m_streamgen_audio_wave_min.resize(w);
        m_streamgen_audio_wave_max.resize(w);
        m_drums_wave_min.resize(w);
        m_drums_wave_max.resize(w);
        m_drums_wave_warm_min.resize(w);
        m_drums_wave_warm_max.resize(w);
        m_drums_wave_gen_min.resize(w);
        m_drums_wave_gen_max.resize(w);
        m_drums_wave_hold_min.resize(w);
        m_drums_wave_hold_max.resize(w);
    }

    m_processor.fill_recent_streamgen_audio_waveform_buckets(
        visible_samples, wave_w, m_streamgen_audio_wave_min.data(), m_streamgen_audio_wave_max.data());
    m_streamgen_audio_waveform.update(
        m_streamgen_audio_wave_min.data(),
        m_streamgen_audio_wave_max.data(),
        wave_w,
        abs_pos,
        sr,
        &m_timeline_paint_cache,
        TimelineWaveRole::StreamgenAudio);

    m_processor.fill_recent_drums_output_waveform_buckets(
        visible_samples, wave_w, m_drums_wave_min.data(), m_drums_wave_max.data());
    m_processor.fill_recent_drums_source_buckets(
        visible_samples,
        wave_w,
        m_drums_wave_warm_min.data(),
        m_drums_wave_warm_max.data(),
        m_drums_wave_gen_min.data(),
        m_drums_wave_gen_max.data(),
        m_drums_wave_hold_min.data(),
        m_drums_wave_hold_max.data(),
        &m_timeline_paint_cache);
    m_drums_waveform.update(
        m_drums_wave_min.data(),
        m_drums_wave_max.data(),
        wave_w,
        abs_pos,
        sr,
        &m_timeline_paint_cache,
        TimelineWaveRole::DrumsOutput,
        m_drums_wave_warm_min.data(),
        m_drums_wave_warm_max.data(),
        m_drums_wave_gen_min.data(),
        m_drums_wave_gen_max.data(),
        m_drums_wave_hold_min.data(),
        m_drums_wave_hold_max.data());

    const bool drums_source_layers = m_processor.warmup_audio_has_audio();
    const juce::String drums_wave_legend = drums_source_layers
        ? juce::String("  orange=warmup  cyan=model  magenta=loop hold")
        : juce::String("  cyan=model  magenta=loop hold");

    // Source tags
    if (m_processor.simulation_playing.load(std::memory_order_relaxed))
        m_streamgen_audio_waveform.set_source_tag("[SIM]");
    else
        m_streamgen_audio_waveform.set_source_tag("[LIVE]");

    const bool drums_hold = m_processor.drums_output_from_last_gen_hold.load(std::memory_order_relaxed);
    juce::String drums_tag;
    if (m_processor.warmup_audio_playing.load(std::memory_order_relaxed))
        drums_tag = "[WARMUP]" + drums_wave_legend;
    else if (m_processor.warmup_audio_has_audio())
        drums_tag = "[WARMUP ·]" + drums_wave_legend;
    else
    {
        int64_t gen_count = m_processor.scheduler().status.generation_count.load(std::memory_order_relaxed);
        if (gen_count > 0)
            drums_tag = "[GEN #" + juce::String(gen_count) + "]";
        else
            drums_tag = "[IDLE]";
    }
    if (drums_hold)
        drums_tag += " [HOLD]";
    m_drums_waveform.set_source_tag(drums_tag);

    // Update timing
    if (m_worker != nullptr)
    {
        auto timing = m_worker->last_timing();
        m_stage_timing.update(timing);
        if (m_show_controls_inspect)
        {
            auto preview = m_worker->last_whale_controls_preview();
            m_whale_controls_inspect.update(
                preview.job_id,
                preview.rms,
                preview.cqt,
                preview.used_rms_onnx,
                preview.used_cqt_onnx,
                preview.rms_compute_ms,
                preview.cqt_compute_ms,
                preview.midi_held_notes,
                preview.midi_cqt_augment);
        }
    }

    // Update status
    auto& status = m_processor.scheduler().status;
    juce::String source_label = "Not started";
    if (m_processor.simulation_playing.load(std::memory_order_relaxed))
        source_label = "Simulation";
    else if (abs_pos > 0)
        source_label = "Live Mic";

    juce::String land_timeline;
    juce::String worker_err;
    if (m_worker != nullptr && m_worker->is_loaded())
    {
        InferenceSnapshot snap = m_worker->last_snapshot();
        worker_err = juce::String(snap.last_worker_error);
        if (snap.job.job_id >= 0)
        {
            land_timeline = juce::String(format_time(snap.job.output_start_sample(), sr))
                + "  #" + juce::String(snap.job.job_id);
            if (sched.musical_time_enabled.load(std::memory_order_relaxed))
            {
                const float bpm = sched.bpm.load(std::memory_order_relaxed);
                const int bpb = sched.time_sig_numerator.load(std::memory_order_relaxed);
                const double bpm_d = static_cast<double>(juce::jlimit(20.0f, 400.0f, bpm));
                const int bpb_cl = juce::jmax(1, bpb);
                land_timeline += "  ";
                land_timeline += juce::String(format_bar_beat(snap.job.output_start_sample(), sr, bpm_d, bpb_cl));
            }
        }
    }

    juce::String phase_label = "[idle]";
    if (m_worker != nullptr)
        phase_label = m_worker->inference_phase_display();

    const int rms_clip = (m_worker != nullptr)
        ? m_worker->rms_clipping_frame_count.load(std::memory_order_relaxed) : 0;

    m_gen_status.update(
        status.queue_depth.load(std::memory_order_relaxed),
        status.generation_count.load(std::memory_order_relaxed),
        status.last_latency_ms.load(std::memory_order_relaxed),
        status.last_job_id.load(std::memory_order_relaxed),
        status.worker_busy.load(std::memory_order_relaxed),
        status.landing_late.load(std::memory_order_relaxed),
        source_label,
        land_timeline,
        drums_hold,
        phase_label,
        worker_err,
        rms_clip);
}

void StreamGenComponent::show_audio_settings()
{
    auto* selector = new juce::AudioDeviceSelectorComponent(
        m_device_manager, 1, 1, 2, 2, false, false, true, true);
    selector->setSize(1000, 800);

    juce::DialogWindow::LaunchOptions options;
    options.content.setOwned(selector);
    options.dialogTitle = "Audio Device Settings";
    options.dialogBackgroundColour = getLookAndFeel().findColour(juce::ComboBox::backgroundColourId);
    options.escapeKeyTriggersCloseButton = true;
    options.useNativeTitleBar = true;
    options.resizable = false;
    options.launchAsync();
}

void StreamGenComponent::show_simulation_window()
{
    if (m_simulation_window == nullptr)
        m_simulation_window = std::make_unique<SimulationWindow>(m_processor);

    m_simulation_window->sync_from_processor();
    m_simulation_window->setVisible(true);
    m_simulation_window->toFront(true);
}

void StreamGenComponent::load_warmup_audio()
{
    auto chooser = std::make_shared<juce::FileChooser>(
        "Load Warmup Audio WAV", juce::File(), "*.wav;*.aif;*.aiff;*.flac");

    chooser->launchAsync(juce::FileBrowserComponent::openMode
                         | juce::FileBrowserComponent::canSelectFiles,
        [this, chooser](const juce::FileChooser& fc)
        {
            auto result = fc.getResult();
            if (result == juce::File())
            {
                DBG("StreamGenComponent: warmup audio file chooser cancelled");
                return;
            }

            if (m_processor.load_warmup_audio(result, false))
            {
                m_controls.set_warmup_audio_route_enabled(true);
                m_controls.set_warmup_audio_route_toggle(false, juce::dontSendNotification);
                DBG("StreamGenComponent: warmup audio loaded: " + result.getFileName());
            }
        });
}

void StreamGenComponent::load_loop_input()
{
    auto chooser = std::make_shared<juce::FileChooser>(
        "Load Loop Input", juce::File(), "*.wav;*.aif;*.aiff;*.flac");

    chooser->launchAsync(juce::FileBrowserComponent::openMode
                         | juce::FileBrowserComponent::canSelectFiles,
        [this, chooser](const juce::FileChooser& fc)
        {
            auto result = fc.getResult();
            if (result == juce::File())
            {
                DBG("StreamGenComponent: loop input file chooser cancelled");
                return;
            }

            if (m_processor.load_loop_input(result))
            {
                DBG("StreamGenComponent: loop input loaded: " + result.getFileName());
                streamgen_log("UI: loop_input loaded " + result.getFileName());
            }
        });
}

void StreamGenComponent::apply_default_musical_grid_preset()
{
    auto& sched = m_processor.scheduler();
    sched.musical_time_enabled.store(true, std::memory_order_relaxed);
    sched.bpm.store(kStreamGenDefaultBpm, std::memory_order_relaxed);
    sched.time_sig_numerator.store(4, std::memory_order_relaxed);
    sched.time_sig_denominator.store(4, std::memory_order_relaxed);
    if (sched.quantize_launch_beats.load(std::memory_order_relaxed) == 0)
        sched.quantize_launch_beats.store(4, std::memory_order_relaxed);
    const int bpb = juce::jmax(1, sched.time_sig_numerator.load(std::memory_order_relaxed));
    const float hb = sched.hop_bars.load(std::memory_order_relaxed);
    sched.hop_beats.store(hb * static_cast<float>(bpb), std::memory_order_relaxed);
    const float db = sched.schedule_delay_bars.load(std::memory_order_relaxed);
    sched.schedule_delay_beats.store(db * static_cast<float>(bpb), std::memory_order_relaxed);
    m_controls.sync_time_mode_from_scheduler(
        sched,
        m_processor.loop_last_generation.load(std::memory_order_relaxed));
    m_controls.sync_click_track_from_processor(m_processor);
    streamgen_log(
        "default_musical_grid: musical=on bpm="
        + juce::String(kStreamGenDefaultBpm, 1)
        + " sig=4/4 quant_launch="
        + juce::String(sched.quantize_launch_beats.load(std::memory_order_relaxed)));
}

void StreamGenComponent::try_load_default_audio_from_repo(const juce::File& manifest_file)
{
    juce::File manifest(manifest_file.getFullPathName());
    juce::File repo_root = find_repo_root_with_streamgen_tests(manifest);
    if (!repo_root.exists())
    {
        repo_root = manifest.getParentDirectory().getParentDirectory().getParentDirectory();
        streamgen_log(
            "try_load_default_audio: walk-up miss; fallback repo_root=" + repo_root.getFullPathName());
    }
    else
    {
        streamgen_log("try_load_default_audio: repo_root=" + repo_root.getFullPathName());
    }

    juce::File warm_file = repo_root.getChildFile(k_default_warmup_audio_rel);
    juce::File sim_file = repo_root.getChildFile(k_default_sim_rel);

    bool loaded_any = false;

    if (warm_file.existsAsFile())
    {
        if (m_processor.load_warmup_audio(warm_file, false))
        {
            m_controls.set_warmup_audio_route_enabled(true);
            m_controls.set_warmup_audio_route_toggle(false, juce::dontSendNotification);
            loaded_any = true;
            DBG("StreamGenComponent: default warmup audio loaded: " + warm_file.getFileName());
            streamgen_log("default warmup audio: " + warm_file.getFullPathName());
        }
    }
    else
    {
        DBG("StreamGenComponent: default warmup audio not found at " + warm_file.getFullPathName());
        streamgen_log("default warmup audio missing: " + warm_file.getFullPathName());
    }

    if (sim_file.existsAsFile())
    {
        if (m_processor.load_simulation_file(sim_file))
        {
            loaded_any = true;
            DBG("StreamGenComponent: default simulation file loaded: " + sim_file.getFileName());
            streamgen_log("default sim: " + sim_file.getFullPathName());
            if (m_simulation_window != nullptr)
                m_simulation_window->sync_from_processor();
        }
    }
    else
    {
        DBG("StreamGenComponent: default simulation file not found at " + sim_file.getFullPathName());
        streamgen_log("default sim missing: " + sim_file.getFullPathName());
    }

    if (loaded_any)
        apply_default_musical_grid_preset();
}

void StreamGenComponent::reload_pipeline_for_modality(int combo_id)
{
    juce::String rel = "models/zenon/zenon_pipeline_manifest.json";
    if (combo_id == 2)
        rel = "models/whale/whale_pipeline_manifest.json";
    else if (combo_id == 3)
        rel = "models/fsd50k/fsd50k_pipeline_manifest.json";
    else if (combo_id == 4)
        rel = "models/saos_self_forcing/saos_self_forcing_manifest.json";
    else if (combo_id == 5)
        rel = "models/enc_dec_192/enc_dec_192_pipeline_manifest.json";
    else if (combo_id == 6)
        rel = "models/enc_dec_230/enc_dec_230_pipeline_manifest.json";
    juce::File f = resolve_repo_relative_manifest(rel);
    if (!f.existsAsFile())
    {
        streamgen_log("reload_pipeline_for_modality: not found: " + f.getFullPathName());
        return;
    }
    load_pipeline(
        f.getFullPathName().toStdString(),
        m_pipeline_use_cuda,
        m_pipeline_use_coreml,
        m_pipeline_use_mlx_vae,
        m_whale_ref_audio_path);
}

void StreamGenComponent::export_streamgen_ring_wav_5s()
{
    const int sr = m_processor.current_sample_rate();
    const int64_t abs = m_processor.scheduler().absolute_sample_pos();
    const int64_t want = static_cast<int64_t>(sr) * 5;
    const int64_t n = juce::jmin(abs, want);
    if (n <= 0)
        return;
    const int64_t start = abs - n;
    auto buf = m_processor.snapshot_streamgen_audio(start, n);
    juce::AudioBuffer<float> ab(2, static_cast<int>(n));
    for (int i = 0; i < static_cast<int>(n); ++i)
    {
        ab.setSample(0, i, buf[static_cast<size_t>(i)]);
        ab.setSample(1, i, buf[static_cast<size_t>(static_cast<size_t>(n) + static_cast<size_t>(i))]);
    }

    juce::File out_file = juce::File::getSpecialLocation(juce::File::userDesktopDirectory)
                              .getChildFile("streamgen_ring_last5s.wav");
    juce::WavAudioFormat wav_format;
    std::unique_ptr<juce::FileOutputStream> out_stream = std::make_unique<juce::FileOutputStream>(out_file);
    if (!out_stream->openedOk())
        return;

    std::unique_ptr<juce::AudioFormatWriter> writer(wav_format.createWriterFor(
        out_stream.release(),
        static_cast<double>(sr),
        static_cast<unsigned int>(ab.getNumChannels()),
        16,
        {},
        0));
    if (writer == nullptr)
        return;

    writer->writeFromAudioSampleBuffer(ab, 0, ab.getNumSamples());
    writer.reset();
    DBG("StreamGenComponent: wrote " + out_file.getFullPathName());
    streamgen_log("export_streamgen_ring_wav_5s: " + out_file.getFullPathName());
}

} // namespace streamgen
