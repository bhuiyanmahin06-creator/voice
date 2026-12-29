import { useState, useEffect } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import "./App.css";

export default function App() {
  const [modelsReady, setModelsReady] = useState(false);
  const [downloadMsg, setDownloadMsg] = useState("");
  const [downloading, setDownloading] = useState(false);
  const [mode, setMode] = useState("clean");
  const [isRecording, setIsRecording] = useState(false);
  const [licenseKey, setLicenseKey] = useState("");
  const [isLicensed, setIsLicensed] = useState(false);
  const [licenseStatus, setLicenseStatus] = useState("");

  useEffect(() => {
    invoke("check_models_status").then(setModelsReady).catch(console.error);
    const unlistenDownload = listen("download-status", (e) => setDownloadMsg(e.payload));
    const unlistenRec = listen("recording-state", (e) => setIsRecording(e.payload));
    return () => {
      unlistenDownload.then((f) => f());
      unlistenRec.then((f) => f());
    };
  }, []);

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
