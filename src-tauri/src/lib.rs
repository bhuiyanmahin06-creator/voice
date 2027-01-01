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
    GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState,
};
use hound::{SampleFormat, WavSpec, WavWriter};
use tauri::{
    menu::{Menu, MenuItem},
    tray::TrayIconBuilder,
    AppHandle, Emitter, Manager, State, WebviewUrl, WebviewWindowBuilder, WindowEvent,
};
use tauri_plugin_opener::OpenerExt;
use tauri_plugin_shell::ShellExt;
use tokio::io::AsyncWriteExt;

const WHISPER_MODEL_URL: &str =
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin";
const LLAMA_MODEL_URL: &str = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf";
const TARGET_SAMPLE_RATE: u32 = 16_000;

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

fn emit_error(app: &AppHandle, error: impl Into<String>) {
    let error = error.into();
    eprintln!("{error}");
    let _ = app.emit("app-error", error);
}

fn set_recording_state(app: &AppHandle, recording: bool) {
    let _ = app.emit("recording-state", recording);
}

fn show_overlay(app: &AppHandle) -> Result<(), String> {
    let overlay = app
        .get_webview_window("mic-overlay")
        .ok_or_else(|| "Microphone overlay window is unavailable".to_string())?;
    overlay
        .show()
        .map_err(|error| format!("Could not show microphone overlay: {error}"))?;
    position_overlay(app)?;
    Ok(())
}

fn hide_overlay(app: &AppHandle) {
    if let Some(overlay) = app.get_webview_window("mic-overlay") {
        let _ = overlay.hide();
    }
}

#[cfg(windows)]
fn caret_or_cursor_position() -> Option<(i32, i32)> {
    use windows_sys::Win32::Foundation::{POINT, RECT};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetCursorPos, GetForegroundWindow, GetGUIThreadInfo, GetWindowThreadProcessId,
        GUITHREADINFO,
    };

    unsafe {
        let foreground = GetForegroundWindow();
        if foreground != std::ptr::null_mut() {
            let thread_id = GetWindowThreadProcessId(foreground, std::ptr::null_mut());
            let mut info = std::mem::zeroed::<GUITHREADINFO>();
            info.cbSize = std::mem::size_of::<GUITHREADINFO>() as u32;
            if GetGUIThreadInfo(thread_id, &mut info) != 0
                && info.rcCaret.right > info.rcCaret.left
                && info.rcCaret.bottom > info.rcCaret.top
            {
                let RECT {
                    left,
                    bottom,
                    right,
                    ..
                } = info.rcCaret;
                return Some(((left + right) / 2, bottom + 8));
            }
        }

        let mut point = std::mem::zeroed::<POINT>();
        if GetCursorPos(&mut point) != 0 {
            return Some((point.x, point.y + 18));
        }
    }
    None
}

#[cfg(not(windows))]
fn caret_or_cursor_position() -> Option<(i32, i32)> {
    None
}

fn position_overlay(app: &AppHandle) -> Result<(), String> {
    let overlay = app
        .get_webview_window("mic-overlay")
        .ok_or_else(|| "Microphone overlay window is unavailable".to_string())?;
    let (x, y) = caret_or_cursor_position().unwrap_or((0, 0));
    let position = if x == 0 && y == 0 {
        overlay
            .outer_position()
            .map_err(|error| format!("Could not read overlay position: {error}"))?
    } else {
        tauri::PhysicalPosition::new(x - 24, y - 56)
    };
    overlay
        .set_position(position)
        .map_err(|error| format!("Could not position microphone overlay: {error}"))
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

    let expected = response.content_length();
    let partial = destination.with_extension("part");
    let mut stream = response.bytes_stream();
    let mut file = tokio::fs::File::create(&partial)
        .await
        .map_err(|error| format!("Could not create {}: {error}", partial.display()))?;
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
    drop(file);
    if expected.is_some_and(|size| size != downloaded) {
        return Err("Download was incomplete, please try again".into());
    }
    tokio::fs::rename(&partial, destination)
        .await
        .map_err(|error| format!("Could not save model file: {error}"))?;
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

#[tauri::command]
async fn open_microphone_privacy(app: AppHandle) -> Result<(), String> {
    app.opener()
        .open_url("ms-settings:privacy-microphone", None::<&str>)
        .map_err(|error| format!("Could not open microphone privacy settings: {error}"))
}

fn start_recording(app: &AppHandle, state: &AppState) -> Result<(), String> {
    let output = app_data_dir(app)?.join("temp_input.wav");
    let stop = Arc::new(AtomicBool::new(false));
    let thread_stop = stop.clone();
    let thread_app = app.clone();
    let thread = thread::spawn(move || {
        if let Err(error) = record_to_wav(&thread_app, output, thread_stop) {
            emit_error(&thread_app, format!("মাইক্রোফোন চালু করা যায়নি: {error}"));
            if let Ok(mut recording) = thread_app.state::<AppState>().recording.lock() {
                recording.take();
            }
            set_recording_state(&thread_app, false);
            hide_overlay(&thread_app);
        }
    });
    *state
        .recording
        .lock()
        .map_err(|_| "Recording state is unavailable")? = Some(RecordingHandle {
        stop,
        thread: Some(thread),
    });
    show_overlay(app)?;
    set_recording_state(app, true);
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
    hide_overlay(app);
    set_recording_state(app, false);
    Ok(())
}

fn resample_to_mono_16k(captured: &[f32], channels: usize, input_rate: u32) -> Vec<i16> {
    let frames = captured.len() / channels.max(1);
    if frames == 0 || input_rate == 0 {
        return Vec::new();
    }
    let output_frames = ((frames as u64 * TARGET_SAMPLE_RATE as u64) / input_rate as u64) as usize;
    let mut output = Vec::with_capacity(output_frames);
    for output_index in 0..output_frames {
        let source = output_index as f64 * input_rate as f64 / TARGET_SAMPLE_RATE as f64;
        let source_index = source.floor() as usize;
        let next_index = (source_index + 1).min(frames.saturating_sub(1));
        let fraction = source - source_index as f64;
        let mut sample = 0.0_f32;
        for channel in 0..channels {
            let current = captured
                .get(source_index * channels + channel)
                .copied()
                .unwrap_or(0.0);
            let next = captured
                .get(next_index * channels + channel)
                .copied()
                .unwrap_or(current);
            sample += current + ((next - current) * fraction as f32);
        }
        sample /= channels as f32;
        output.push((sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16);
    }
    output
}

#[cfg(test)]
mod tests {
    use super::resample_to_mono_16k;

    #[test]
    fn resamples_stereo_audio_to_mono_16_khz() {
        let input = vec![0.0, 1.0, 0.5, 0.5, 1.0, 0.0, 0.0, 1.0, 0.5, 0.5, 1.0, 0.0];
        let output = resample_to_mono_16k(&input, 2, 48_000);

        assert_eq!(output.len(), 2);
        assert_eq!(output[0], 16_383);
        assert_eq!(output[1], 16_383);
    }

    #[test]
    fn returns_empty_audio_for_empty_input() {
        assert!(resample_to_mono_16k(&[], 1, 16_000).is_empty());
    }
}

fn record_to_wav(
    app: &AppHandle,
    output: std::path::PathBuf,
    stop: Arc<AtomicBool>,
) -> Result<(), String> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .ok_or_else(|| "মাইক্রোফোন ইনপুট ডিভাইস পাওয়া যায়নি".to_string())?;
    let config = device
        .default_input_config()
        .map_err(|error| format!("মাইক্রোফোনের ডিফল্ট ফরম্যাট পাওয়া যায়নি: {error}"))?;
    let sample_format = config.sample_format();
    let stream_config: cpal::StreamConfig = config.config();
    let channels = stream_config.channels as usize;
    let input_rate = stream_config.sample_rate.0;
    let captured = Arc::new(Mutex::new(Vec::<f32>::new()));
    let callback_captured = captured.clone();
    let error_app = app.clone();
    let stream = match sample_format {
        cpal::SampleFormat::I16 => device.build_input_stream(
            &stream_config,
            move |data: &[i16], _| {
                if let Ok(mut captured) = callback_captured.lock() {
                    captured.extend(data.iter().map(|sample| *sample as f32 / i16::MAX as f32));
                }
            },
            move |error| emit_error(&error_app, format!("মাইক্রোফোন স্ট্রিমে সমস্যা: {error}")),
            None,
        ),
        cpal::SampleFormat::I32 => device.build_input_stream(
            &stream_config,
            move |data: &[i32], _| {
                if let Ok(mut captured) = callback_captured.lock() {
                    captured.extend(data.iter().map(|sample| *sample as f32 / i32::MAX as f32));
                }
            },
            move |error| emit_error(&error_app, format!("মাইক্রোফোন স্ট্রিমে সমস্যা: {error}")),
            None,
        ),
        cpal::SampleFormat::F32 => device.build_input_stream(
            &stream_config,
            move |data: &[f32], _| {
                if let Ok(mut captured) = callback_captured.lock() {
                    captured.extend_from_slice(data);
                }
            },
            move |error| emit_error(&error_app, format!("মাইক্রোফোন স্ট্রিমে সমস্যা: {error}")),
            None,
        ),
        cpal::SampleFormat::U8 => device.build_input_stream(
            &stream_config,
            move |data: &[u8], _| {
                if let Ok(mut captured) = callback_captured.lock() {
                    captured.extend(data.iter().map(|sample| (*sample as f32 - 128.0) / 128.0));
                }
            },
            move |error| emit_error(&error_app, format!("মাইক্রোফোন স্ট্রিমে সমস্যা: {error}")),
            None,
        ),
        cpal::SampleFormat::U16 => device.build_input_stream(
            &stream_config,
            move |data: &[u16], _| {
                if let Ok(mut captured) = callback_captured.lock() {
                    captured.extend(
                        data.iter()
                            .map(|sample| (*sample as f32 - 32768.0) / 32768.0),
                    );
                }
            },
            move |error| emit_error(&error_app, format!("মাইক্রোফোন স্ট্রিমে সমস্যা: {error}")),
            None,
        ),
        cpal::SampleFormat::U32 => device.build_input_stream(
            &stream_config,
            move |data: &[u32], _| {
                if let Ok(mut captured) = callback_captured.lock() {
                    captured.extend(
                        data.iter()
                            .map(|sample| (*sample as f64 - 2147483648.0) as f32 / 2147483648.0),
                    );
                }
            },
            move |error| emit_error(&error_app, format!("মাইক্রোফোন স্ট্রিমে সমস্যা: {error}")),
            None,
        ),
        cpal::SampleFormat::I64 => device.build_input_stream(
            &stream_config,
            move |data: &[i64], _| {
                if let Ok(mut captured) = callback_captured.lock() {
                    captured.extend(data.iter().map(|sample| *sample as f32 / i64::MAX as f32));
                }
            },
            move |error| emit_error(&error_app, format!("মাইক্রোফোন স্ট্রিমে সমস্যা: {error}")),
            None,
        ),
        cpal::SampleFormat::U64 => {
            device.build_input_stream(
                &stream_config,
                move |data: &[u64], _| {
                    if let Ok(mut captured) = callback_captured.lock() {
                        captured.extend(data.iter().map(|sample| {
                            (*sample as f64 - i64::MAX as f64) as f32 / i64::MAX as f32
                        }));
                    }
                },
                move |error| emit_error(&error_app, format!("মাইক্রোফোন স্ট্রিমে সমস্যা: {error}")),
                None,
            )
        }
        _ => return Err("এই মাইক্রোফোনের অডিও ফরম্যাট সমর্থিত নয়".into()),
    }
    .map_err(|error| format!("মাইক্রোফোন খুলতে সমস্যা হয়েছে: {error}"))?;
    stream
        .play()
        .map_err(|error| format!("মাইক্রোফোন রেকর্ডিং শুরু করা যায়নি: {error}"))?;

    while !stop.load(Ordering::SeqCst) {
        thread::sleep(std::time::Duration::from_millis(50));
        let _ = position_overlay(app);
    }
    drop(stream);

    let captured = captured
        .lock()
        .map_err(|_| "Captured audio could not be read")?;
    let mono = resample_to_mono_16k(&captured, channels, input_rate);
    let spec = WavSpec {
        channels: 1,
        sample_rate: TARGET_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(output, spec)
        .map_err(|error| format!("WAV ফাইল তৈরি করা যায়নি: {error}"))?;
    for sample in mono {
        writer
            .write_sample(sample)
            .map_err(|error| format!("WAV ফাইল লেখা যায়নি: {error}"))?;
    }
    writer
        .finalize()
        .map_err(|error| format!("WAV ফাইল সম্পন্ন করা যায়নি: {error}"))
}

async fn run_pipeline(app: AppHandle, mode: String) -> Result<(), String> {
    let (whisper_model, llama_model) = model_paths(&app)?;
    let input = app_data_dir(&app)?.join("temp_input.wav");
    let shell = app.shell();
    let resource_dir = app
        .path()
        .resource_dir()
        .map_err(|error| format!("Could not resolve resources directory: {error}"))?;
    let executable_dir = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(|path| path.to_path_buf()))
        .unwrap_or_else(|| resource_dir.clone());
    let mut dll_search_paths = std::env::var_os("PATH")
        .map(|existing| std::env::split_paths(&existing).collect::<Vec<_>>())
        .unwrap_or_default();
    dll_search_paths.push(executable_dir.join("binaries"));
    dll_search_paths.push(resource_dir.join("binaries"));
    dll_search_paths.push(resource_dir);
    dll_search_paths.push(executable_dir);
    let path = std::env::join_paths(dll_search_paths)
        .map_err(|error| format!("Could not prepare sidecar DLL search path: {error}"))?;

    let whisper_output = shell
        .sidecar("whisper-cli")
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
        .env("PATH", path.clone())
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

    if mode == "raw" {
        return paste_text(transcript);
    }

    let instruction = match mode.as_str() {
        "formal" => "Rewrite the transcript as polished, formal text.",
        "raw" => "Preserve the transcript closely while correcting only obvious transcription errors.",
        _ => "Remove filler words including um, uh, মানে, আ; resolve self-corrections by keeping the corrected meaning; preserve the speaker's language.",
    };
    let system_prompt =
        format!("{instruction} Return only the final text, with no explanation or quotation marks.");
    let llama_output = shell
        .sidecar("llama-completion")
        .map_err(|error| format!("Could not find llama-completion sidecar: {error}"))?
        .args([
            "-m",
            llama_model.to_string_lossy().as_ref(),
            "-sys",
            system_prompt.as_str(),
            "-p",
            transcript.as_str(),
            "-cnv",
            "-st",
            "--no-display-prompt",
            "--simple-io",
            "--temp",
            "0.2",
            "-n",
            "512",
        ])
        .env("PATH", path)
        .output()
        .await
        .map_err(|error| format!("Qwen failed: {error}"))?;
    if !llama_output.status.success() {
        return Err(format!(
            "Qwen failed: {}",
            String::from_utf8_lossy(&llama_output.stderr)
        ));
    }
    let stdout = String::from_utf8_lossy(&llama_output.stdout);
    let text = stdout.trim();
    let final_text = text
        .strip_suffix("[end of text]")
        .unwrap_or(text)
        .trim()
        .to_string();
    if final_text.is_empty() {
        return Err("Qwen did not return formatted text".into());
    }

    paste_text(final_text)
}

fn paste_text(final_text: String) -> Result<(), String> {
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
            emit_error(&app, format!("রেকর্ডিং বন্ধ করতে সমস্যা হয়েছে: {error}"));
            return;
        }
        let mode = state
            .mode
            .lock()
            .map(|mode| mode.clone())
            .unwrap_or_else(|_| "clean".into());
        tauri::async_runtime::spawn(async move {
            if let Err(error) = run_pipeline(app.clone(), mode).await {
                emit_error(&app, format!("AI প্রক্রিয়ায় সমস্যা হয়েছে: {error}"));
            }
        });
    } else if let Err(error) = start_recording(&app, &state) {
        emit_error(&app, format!("মাইক্রোফোন চালু করা যায়নি: {error}"));
        set_recording_state(&app, false);
        hide_overlay(&app);
    }
}

pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(AppState {
            mode: Mutex::new("clean".into()),
            recording: Mutex::new(None),
        })
        .setup(|app| {
            let overlay = WebviewWindowBuilder::new(
                app,
                "mic-overlay",
                WebviewUrl::App("index.html?overlay=1".into()),
            )
            .title("VoiceFlow microphone")
            .inner_size(72.0, 72.0)
            .decorations(false)
            .resizable(false)
            .transparent(true)
            .always_on_top(true)
            .shadow(false)
            .skip_taskbar(true)
            .focusable(false)
            .visible(false)
            .build()?;
            overlay.set_ignore_cursor_events(true)?;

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
            if let Err(error) = manager.register(hotkey) {
                emit_error(app.handle(), format!("Ctrl+Space হটকি চালু করা যায়নি: {error}"));
            } else {
                let app_handle = app.handle().clone();
                thread::spawn(move || {
                    let receiver = GlobalHotKeyEvent::receiver();
                    while let Ok(event) = receiver.recv() {
                        if event.id == hotkey.id && event.state == HotKeyState::Pressed {
                            let app = app_handle.clone();
                            tauri::async_runtime::spawn(async move {
                                let state = app.state::<AppState>();
                                toggle_recording(app.clone(), state);
                            });
                        }
                    }
                });
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            check_models_status,
            download_models,
            set_mode,
            verify_license,
            open_microphone_privacy
        ])
        .run(tauri::generate_context!())
        .expect("error while running VoiceFlow AI");
}
