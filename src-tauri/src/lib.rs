#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::thread::{self, JoinHandle};

use arboard::Clipboard;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use enigo::{Direction, Enigo, Key, Keyboard, Settings};
use futures_util::StreamExt;
use global_hotkey::{
    hotkey::{Code, HotKey, Modifiers},
    GlobalHotKeyEvent, GlobalHotKeyManager,
};
use hound::{SampleFormat, WavSpec, WavWriter};
use tauri::{
    menu::{Menu, MenuItem},
    tray::TrayIconBuilder,
    AppHandle, Emitter, Manager, State, WindowEvent,
};
use tauri_plugin_shell::ShellExt;
use tokio::io::AsyncWriteExt;

const WHISPER_MODEL_URL: &str =
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin";
const LLAMA_MODEL_URL: &str = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf";

struct RecordingHandle {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

struct AppState {
    mode: Mutex<String>,
    recording: Mutex<Option<RecordingHandle>>,
}

fn app_data_dir(app: &AppHandle) -> Result<std::path::PathBuf, String> {
    app.path()
        .app_data_dir()
        .map_err(|error| format!("Could not resolve app data directory: {error}"))
}

fn model_paths(app: &AppHandle) -> Result<(std::path::PathBuf, std::path::PathBuf), String> {
    let models = app_data_dir(app)?.join("models");
    Ok((
        models.join("ggml-small.bin"),
        models.join("qwen2.5-1.5b-instruct-q4_k_m.gguf"),
    ))
}

#[tauri::command]
async fn check_models_status(app: AppHandle) -> Result<bool, String> {
    let (whisper, llama) = model_paths(&app)?;
    Ok(whisper.is_file() && llama.is_file())
}

async fn download_file(
    url: &str,
    destination: &std::path::Path,
    app: &AppHandle,
) -> Result<(), String> {
    let response = reqwest::Client::new()
        .get(url)
        .send()
        .await
        .map_err(|error| format!("Download request failed: {error}"))?;
    if !response.status().is_success() {
        return Err(format!("Download failed with HTTP {}", response.status()));
    }

    let mut stream = response.bytes_stream();
    let mut file = tokio::fs::File::create(destination)
        .await
        .map_err(|error| format!("Could not create {}: {error}", destination.display()))?;
    let mut downloaded = 0_u64;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|error| format!("Download interrupted: {error}"))?;
        file.write_all(&chunk)
            .await
            .map_err(|error| format!("Could not write model: {error}"))?;
        downloaded += chunk.len() as u64;
        if downloaded % (8 * 1024 * 1024) < chunk.len() as u64 {
            let _ = app.emit(
                "download-status",
                format!("Downloading models... {} MB", downloaded / (1024 * 1024)),
            );
        }
    }
    file.flush()
        .await
        .map_err(|error| format!("Could not finish model file: {error}"))?;
    Ok(())
}

#[tauri::command]
async fn download_models(app: AppHandle) -> Result<(), String> {
    let models = app_data_dir(&app)?.join("models");
    tokio::fs::create_dir_all(&models)
        .await
        .map_err(|error| format!("Could not create models directory: {error}"))?;
    let whisper = models.join("ggml-small.bin");
    let llama = models.join("qwen2.5-1.5b-instruct-q4_k_m.gguf");

    if !whisper.is_file() {
        let _ = app.emit("download-status", "Downloading Whisper model...");
        download_file(WHISPER_MODEL_URL, &whisper, &app).await?;
    }
    if !llama.is_file() {
        let _ = app.emit("download-status", "Downloading Qwen model...");
        download_file(LLAMA_MODEL_URL, &llama, &app).await?;
    }
    let _ = app.emit("download-status", "Models installed and ready.");
    Ok(())
}

#[tauri::command]
fn set_mode(mode: String, state: State<'_, AppState>) -> Result<(), String> {
    if !matches!(mode.as_str(), "clean" | "formal" | "raw") {
        return Err("Mode must be clean, formal, or raw".into());
    }
    *state.mode.lock().map_err(|_| "Mode state is unavailable")? = mode;
    Ok(())
}

#[tauri::command]
fn verify_license(key: String) -> bool {
    key.starts_with("VF-PRO-")
}

fn start_recording(app: &AppHandle, state: &AppState) -> Result<(), String> {
    let output = app_data_dir(app)?.join("temp_input.wav");
    let stop = Arc::new(AtomicBool::new(false));
    let thread_stop = stop.clone();
    let thread = thread::spawn(move || {
        if let Err(error) = record_to_wav(output, thread_stop) {
            eprintln!("Recording failed: {error}");
        }
    });
    *state
        .recording
        .lock()
        .map_err(|_| "Recording state is unavailable")? = Some(RecordingHandle {
        stop,
        thread: Some(thread),
    });
    let _ = app.emit("recording-state", true);
    Ok(())
}

fn stop_recording(app: &AppHandle, state: &AppState) -> Result<(), String> {
    let handle = state
        .recording
        .lock()
        .map_err(|_| "Recording state is unavailable")?
        .take();
    if let Some(mut handle) = handle {
        handle.stop.store(true, Ordering::SeqCst);
        if let Some(thread) = handle.thread.take() {
            thread.join().map_err(|_| "Recording thread panicked")?;
        }
    }
    let _ = app.emit("recording-state", false);
    Ok(())
}

fn record_to_wav(output: std::path::PathBuf, stop: Arc<AtomicBool>) -> Result<(), String> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .ok_or_else(|| "No microphone input device found".to_string())?;
    let supported = device
        .supported_input_configs()
        .map_err(|error| format!("Could not inspect microphone formats: {error}"))?;
    let config = supported
        .filter(|config| config.channels() == 1)
        .filter(|config| {
            config.min_sample_rate().0 <= 16_000 && config.max_sample_rate().0 >= 16_000
        })
        .next()
        .ok_or_else(|| "Microphone does not support mono 16 kHz".to_string())?
        .with_sample_rate(cpal::SampleRate(16_000));
    let sample_format = config.sample_format();
    let stream_config: cpal::StreamConfig = config.into();
    let samples = Arc::new(Mutex::new(Vec::<i16>::new()));
    let callback_samples = samples.clone();

    let stream = match sample_format {
        cpal::SampleFormat::I16 => device.build_input_stream(
            &stream_config,
            move |data: &[i16], _| {
                if let Ok(mut captured) = callback_samples.lock() {
                    captured.extend_from_slice(data);
                }
            },
            |error| eprintln!("Microphone stream error: {error}"),
            None,
        ),
        cpal::SampleFormat::F32 => device.build_input_stream(
            &stream_config,
            move |data: &[f32], _| {
                if let Ok(mut captured) = callback_samples.lock() {
                    captured.extend(data.iter().map(|sample| (sample * i16::MAX as f32) as i16));
                }
            },
            |error| eprintln!("Microphone stream error: {error}"),
            None,
        ),
        _ => Err(cpal::BuildStreamError::StreamConfigNotSupported),
    }
    .map_err(|error| format!("Could not open microphone: {error}"))?;
    stream
        .play()
        .map_err(|error| format!("Could not start microphone: {error}"))?;

    while !stop.load(Ordering::SeqCst) {
        thread::sleep(std::time::Duration::from_millis(20));
    }
    drop(stream);

    let captured = samples
        .lock()
        .map_err(|_| "Could not read recorded audio")?;
    let spec = WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(output, spec)
        .map_err(|error| format!("Could not create WAV file: {error}"))?;
    for sample in captured.iter() {
        writer
            .write_sample(*sample)
            .map_err(|error| format!("Could not write WAV file: {error}"))?;
    }
    writer
        .finalize()
        .map_err(|error| format!("Could not finalize WAV file: {error}"))
}

async fn run_pipeline(app: AppHandle, mode: String) -> Result<(), String> {
    let (whisper_model, llama_model) = model_paths(&app)?;
    let input = app_data_dir(&app)?.join("temp_input.wav");
    let shell = app.shell();

    let whisper_output = shell
        .sidecar("binaries/whisper-cli")
        .map_err(|error| format!("Could not find whisper-cli sidecar: {error}"))?
        .args([
            "-m",
            whisper_model.to_string_lossy().as_ref(),
            "-f",
            input.to_string_lossy().as_ref(),
            "-l",
            "auto",
            "--no-timestamps",
        ])
        .output()
        .await
        .map_err(|error| format!("Whisper failed: {error}"))?;
    if !whisper_output.status.success() {
        return Err(format!(
            "Whisper failed: {}",
            String::from_utf8_lossy(&whisper_output.stderr)
        ));
    }
    let transcript = String::from_utf8_lossy(&whisper_output.stdout)
        .trim()
        .to_string();
    if transcript.is_empty() {
        return Err("Whisper did not return any speech".into());
    }

    let instruction = match mode.as_str() {
        "formal" => "Rewrite the transcript as polished, formal text.",
        "raw" => "Preserve the transcript closely while correcting only obvious transcription errors.",
        _ => "Remove filler words including um, uh, মানে, আ; resolve self-corrections by keeping the corrected meaning; preserve the speaker's language.",
    };
    let prompt = format!(
        "{instruction} Return only the final text, with no explanation or quotation marks.\n\nTranscript:\n{transcript}"
    );
    let llama_output = shell
        .sidecar("binaries/llama-cli")
        .map_err(|error| format!("Could not find llama-cli sidecar: {error}"))?
        .args([
            "-m",
            llama_model.to_string_lossy().as_ref(),
            "-p",
            prompt.as_str(),
            "--temp",
            "0.2",
            "-n",
            "512",
        ])
        .output()
        .await
        .map_err(|error| format!("Qwen failed: {error}"))?;
    if !llama_output.status.success() {
        return Err(format!(
            "Qwen failed: {}",
            String::from_utf8_lossy(&llama_output.stderr)
        ));
    }
    let final_text = String::from_utf8_lossy(&llama_output.stdout)
        .trim()
        .to_string();
    if final_text.is_empty() {
        return Err("Qwen did not return formatted text".into());
    }

    Clipboard::new()
        .map_err(|error| format!("Could not open clipboard: {error}"))?
        .set_text(final_text)
        .map_err(|error| format!("Could not copy text: {error}"))?;
    let mut enigo = Enigo::new(&Settings::default())
        .map_err(|error| format!("Could not initialize input: {error}"))?;
    enigo
        .key(Key::Control, Direction::Press)
        .map_err(|error| format!("Could not press Ctrl: {error}"))?;
    enigo
        .key(Key::Unicode('v'), Direction::Click)
        .map_err(|error| format!("Could not press V: {error}"))?;
    enigo
        .key(Key::Control, Direction::Release)
        .map_err(|error| format!("Could not release Ctrl: {error}"))?;
    Ok(())
}

fn toggle_recording(app: AppHandle, state: State<'_, AppState>) {
    let is_recording = state
        .recording
        .lock()
        .ok()
        .and_then(|recording| recording.as_ref().map(|_| true))
        .unwrap_or(false);
    if is_recording {
        if let Err(error) = stop_recording(&app, &state) {
            eprintln!("{error}");
            return;
        }
        let mode = state
            .mode
            .lock()
            .map(|mode| mode.clone())
            .unwrap_or_else(|_| "clean".into());
        tauri::async_runtime::spawn(async move {
            if let Err(error) = run_pipeline(app, mode).await {
                eprintln!("AI pipeline failed: {error}");
            }
        });
    } else if let Err(error) = start_recording(&app, &state) {
        eprintln!("{error}");
    }
}

pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .manage(AppState {
            mode: Mutex::new("clean".into()),
            recording: Mutex::new(None),
        })
        .setup(|app| {
            let open = MenuItem::with_id(app, "open", "Open VoiceFlow AI", true, None::<&str>)?;
            let quit = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&open, &quit])?;
            let _tray = TrayIconBuilder::with_id("voiceflow")
                .menu(&menu)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "open" => {
                        if let Some(window) = app.get_webview_window("main") {
                            let _ = window.show();
                            let _ = window.set_focus();
                        }
                    }
                    "quit" => app.exit(0),
                    _ => {}
                })
                .build(app)?;

            let main_window = app
                .get_webview_window("main")
                .ok_or("Main window not found")?;
            let close_window = main_window.clone();
            main_window.on_window_event(move |event| {
                if let WindowEvent::CloseRequested { api, .. } = event {
                    api.prevent_close();
                    let _ = close_window.hide();
                }
            });

            let hotkey = HotKey::new(Some(Modifiers::CONTROL), Code::Space);
            let manager = Box::leak(Box::new(GlobalHotKeyManager::new()?));
            manager.register(hotkey)?;
            let app_handle = app.handle().clone();
            thread::spawn(move || {
                let receiver = GlobalHotKeyEvent::receiver();
                while let Ok(event) = receiver.recv() {
                    if event.id == hotkey.id {
                        let app = app_handle.clone();
                        tauri::async_runtime::spawn(async move {
                            let state = app.state::<AppState>();
                            toggle_recording(app.clone(), state);
                        });
                    }
                }
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            check_models_status,
            download_models,
            set_mode,
            verify_license
        ])
        .run(tauri::generate_context!())
        .expect("error while running VoiceFlow AI");
}
