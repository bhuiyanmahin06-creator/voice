import { useState, useEffect } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { check } from "@tauri-apps/plugin-updater";
import "./App.css";

const UPDATES_ENABLED = false;

function MicrophoneOverlay() {
  return (
    <div className="mic-overlay" aria-hidden="true">
      <div className="mic-pulse" />
      <div className="mic-icon">🎙</div>
    </div>
  );
}

export default function App() {
  const [modelsReady, setModelsReady] = useState(false);
  const [downloadMsg, setDownloadMsg] = useState("");
  const [downloading, setDownloading] = useState(false);
  const [mode, setMode] = useState("clean");
  const [isRecording, setIsRecording] = useState(false);
  const [licenseKey, setLicenseKey] = useState("");
  const [isLicensed, setIsLicensed] = useState(false);
  const [licenseStatus, setLicenseStatus] = useState("");
  const [appError, setAppError] = useState("");
  const [update, setUpdate] = useState(null);
  const [updating, setUpdating] = useState(false);

  useEffect(() => {
    if (new URLSearchParams(window.location.search).has("overlay")) {
      return;
    }
    invoke("check_models_status").then(setModelsReady).catch(console.error);
    const unlistenDownload = listen("download-status", (e) => setDownloadMsg(e.payload));
    const unlistenRec = listen("recording-state", (e) => setIsRecording(e.payload));
    const unlistenError = listen("app-error", (event) => setAppError(String(event.payload)));
    if (UPDATES_ENABLED) {
      check()
        .then((nextUpdate) => setUpdate(nextUpdate))
        .catch((error) => console.warn("Could not check for updates:", error));
    }
    return () => {
      unlistenDownload.then((f) => f());
      unlistenRec.then((f) => f());
      unlistenError.then((f) => f());
      update?.close();
    };
  }, []);

  if (new URLSearchParams(window.location.search).has("overlay")) {
    return <MicrophoneOverlay />;
  }

  const handleDownload = async () => {
    setDownloading(true);
    try {
      await invoke("download_models");
      setModelsReady(true);
    } catch (err) {
      setDownloadMsg("Error: " + err);
    }
    setDownloading(false);
  };

  const handleModeChange = async (newMode) => {
    setMode(newMode);
    await invoke("set_mode", { mode: newMode });
  };

  const handleActivateLicense = async () => {
    const valid = await invoke("verify_license", { key: licenseKey });
    if (valid) {
      setIsLicensed(true);
      setLicenseStatus("Pro License Activated!");
    } else {
      setLicenseStatus("Invalid Key (Try VF-PRO-2026-KEY)");
    }
  };

  const handleOpenMicrophonePrivacy = async () => {
    try {
      await invoke("open_microphone_privacy");
    } catch (error) {
      setAppError("Windows-এর মাইক্রোফোন privacy settings খোলা যায়নি: " + error);
    }
  };

  const handleInstallUpdate = async () => {
    if (!UPDATES_ENABLED || !update) return;
    setUpdating(true);
    try {
      await update.downloadAndInstall();
    } catch (error) {
      setAppError("আপডেট ইনস্টল করা যায়নি: " + error);
      setUpdating(false);
    }
  };

  return (
    <div className="container">
      <header className="header">
        <h1>VoiceFlow AI</h1>
        <span className={`badge ${isLicensed ? "pro" : "trial"}`}>
          {isLicensed ? "PRO LIFETIME" : "FREE TRIAL"}
        </span>
      </header>

      <div className={`status-box ${isRecording ? "recording" : ""}`}>
        <div className="status-title">
          {isRecording ? "Listening... Press Ctrl + Space to Stop" : "Ready — Press Ctrl + Space Anywhere"}
        </div>

        {appError && (
          <div className="error-box" role="alert">
            <p>{appError}</p>
            {(appError.toLowerCase().includes("microphone") ||
              appError.includes("মাইক্রোফোন")) && (
              <button type="button" onClick={handleOpenMicrophonePrivacy}>
                Windows মাইক্রোফোন অনুমতি খুলুন
              </button>
            )}
          </div>
        )}

        {update && (
          <section className="card update-card">
            <h3>VoiceFlow AI v{update.version} পাওয়া গেছে</h3>
            <p className="status-sub">
              আপনার সম্মতি ছাড়া আপডেট ইনস্টল হবে না।
            </p>
            <div className="update-actions">
              <button type="button" onClick={handleInstallUpdate} disabled={updating}>
                {updating ? "আপডেট হচ্ছে..." : "ইনস্টল ও পুনরায় চালু করুন"}
              </button>
              <button type="button" className="secondary" onClick={() => update.close().then(() => setUpdate(null))}>
                পরে
              </button>
            </div>
          </section>
        )}
        <p className="status-sub">
          Bangla & English • Auto-removes "um/আ" & fixes self-corrections
        </p>
      </div>

      <section className="card">
        <h3>1. Offline AI Models</h3>
        {modelsReady ? (
          <p className="success">Whisper + Qwen 2.5 Models Installed & Ready</p>
        ) : (
          <div>
            <p className="status-sub" style={{ marginBottom: "10px" }}>
              One-time download (~1.5 GB) from Hugging Face required for offline AI.
            </p>
            <button onClick={handleDownload} disabled={downloading}>
              {downloading ? "Downloading..." : "Download AI Models"}
            </button>
            {downloadMsg && <p className="info">{downloadMsg}</p>}
          </div>
        )}
      </section>

      <section className="card">
        <h3>2. AI Dictation Mode</h3>
        <div className="mode-group">
          <button className={mode === "clean" ? "active" : ""} onClick={() => handleModeChange("clean")}>
            Auto-Clean
          </button>
          <button className={mode === "formal" ? "active" : ""} onClick={() => handleModeChange("formal")}>
            Formal Email
          </button>
          <button className={mode === "raw" ? "active" : ""} onClick={() => handleModeChange("raw")}>
            Raw Fast
          </button>
        </div>
      </section>

      {!isLicensed && (
        <section className="card">
          <h3>3. Activate Pro License</h3>
          <div className="license-row">
            <input
              type="text"
              placeholder="Enter License Key (e.g. VF-PRO-XXXX)"
              value={licenseKey}
              onChange={(e) => setLicenseKey(e.target.value)}
            />
            <button onClick={handleActivateLicense}>Activate</button>
          </div>
          {licenseStatus && <p className="info">{licenseStatus}</p>}
        </section>
      )}
    </div>
  );
}
