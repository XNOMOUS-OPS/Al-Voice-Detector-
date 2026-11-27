from __future__ import annotations

import base64
import json
import os
from html import escape
from pathlib import Path

import numpy as np
import requests
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
API_BASE = os.getenv("VOICE_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Voice Clone Defense",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
[data-testid="stAppDeployButton"] {
    display: none !important;
}
.stApp, [data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at 18% 0%, #0d2238 0%, #07111c 55%, #050c15 100%) !important;
    color: #e2e8f0 !important;
}
[data-testid="stHeader"] {
    background: transparent !important;
}
.block-container {
    max-width: 1280px;
    padding-top: 1rem;
    padding-bottom: 2.5rem;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #091726 0%, #06101b 100%) !important;
    border-right: 1px solid #16304a;
}
[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 0.5rem 0.75rem;
    border-radius: 10px;
    margin-bottom: 0.25rem;
    border: 1px solid transparent;
    transition: all 0.15s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, rgba(20, 184, 166, 0.22), rgba(6, 182, 212, 0.08));
    border: 1px solid rgba(20, 184, 166, 0.55);
    box-shadow: 0 0 16px rgba(20, 184, 166, 0.15);
}
[data-testid="stFileUploaderDropzone"] {
    background: rgba(11, 27, 45, 0.85) !important;
    border: 1px dashed #22d3ee !important;
    border-radius: 12px !important;
}
[data-baseweb="tab-list"] {
    gap: 0.5rem;
    border-bottom: 1px solid #1b3652;
}
[data-baseweb="tab"] {
    background: #0b1929;
    border-radius: 8px 8px 0 0;
    padding: 0.55rem 1rem;
}
[aria-selected="true"][data-baseweb="tab"] {
    background: #102a42 !important;
    border-bottom: 2px solid #14b8a6 !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(95deg, #10b981, #0ea5e9) !important;
    border: 0 !important;
    color: #04131c !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
    box-shadow: 0 4px 18px rgba(16, 185, 129, 0.25);
}
.cyber-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 1rem 1.35rem;
    margin-bottom: 0.9rem;
    border-radius: 16px;
    border: 1px solid #1c3d5a;
    background: linear-gradient(110deg, #0b1d30 0%, #091524 65%, #0f1c38 100%);
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.35);
}
.cyber-brand {
    display: flex;
    align-items: center;
    gap: 14px;
}
.shield-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 48px;
    height: 48px;
    border-radius: 13px;
    background: linear-gradient(135deg, #10b981, #06b6d4);
    color: #03151d;
    box-shadow: 0 0 22px rgba(20, 184, 166, 0.35);
    flex-shrink: 0;
}
.hero-title {
    font-size: 1.55rem;
    font-weight: 800;
    color: #f8fafc;
    line-height: 1.15;
}
.hero-title span {
    color: #2dd4bf;
}
.hero-subtitle {
    font-size: 0.9rem;
    color: #94a3b8;
    margin-top: 3px;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 650;
    white-space: nowrap;
}
.pill-ready { background: rgba(16, 185, 129, 0.14); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.45); }
.pill-down { background: rgba(239, 68, 68, 0.14); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.45); }
.glass-card {
    background: linear-gradient(160deg, rgba(14, 30, 49, 0.95), rgba(9, 20, 34, 0.95));
    border: 1px solid #1d3c5a;
    border-radius: 14px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.85rem;
}
.card-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #f1f5f9;
    margin-bottom: 0.35rem;
}
.card-sub {
    font-size: 0.84rem;
    color: #94a3b8;
    margin-bottom: 0.55rem;
}
.step-row {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
    margin-top: 0.45rem;
}
.chip {
    display: inline-block;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
}
.chip-teal { background: rgba(20, 184, 166, 0.16); color: #5eead4; border: 1px solid rgba(20, 184, 166, 0.4); }
.chip-cyan { background: rgba(6, 182, 212, 0.15); color: #67e8f9; border: 1px solid rgba(6, 182, 212, 0.38); }
.chip-amber { background: rgba(245, 158, 11, 0.16); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.4); }
.chip-red { background: rgba(239, 68, 68, 0.16); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.45); }
.model-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
    margin: 0.6rem 0 0.8rem;
}
.model-card {
    background: linear-gradient(160deg, #0e2238, #091726);
    border: 1px solid #1e3f5e;
    border-radius: 12px;
    padding: 0.85rem 0.9rem;
}
.model-name { font-size: 0.86rem; font-weight: 700; color: #cbd5e1; }
.model-score { font-size: 1.25rem; font-weight: 800; color: #2dd4bf; margin: 4px 0; }
.model-meta { font-size: 0.75rem; color: #94a3b8; }
.verdict-card {
    border-radius: 14px;
    padding: 1rem 1.15rem;
    text-align: center;
    margin: 0.6rem 0 0.8rem;
}
.verdict-low_risk { background: linear-gradient(160deg, rgba(16, 185, 129, 0.18), rgba(6, 78, 59, 0.28)); border: 1px solid #10b981; }
.verdict-suspicious { background: linear-gradient(160deg, rgba(239, 68, 68, 0.18), rgba(127, 29, 29, 0.28)); border: 1px solid #ef4444; }
.verdict-inconclusive { background: linear-gradient(160deg, rgba(245, 158, 11, 0.18), rgba(120, 53, 15, 0.28)); border: 1px solid #f59e0b; }
.verdict-title { font-size: 1.15rem; font-weight: 800; color: #f8fafc; }
.verdict-score { font-size: 1.85rem; font-weight: 850; color: #2dd4bf; margin: 0.35rem 0 0.15rem; }
.verdict-sub { font-size: 0.78rem; color: #cbd5e1; }
.sidebar-brand {
    text-align: center;
    padding: 0.5rem 0.25rem 0.75rem;
    border-bottom: 1px solid #16304a;
    margin-bottom: 0.75rem;
}
.sidebar-tagline {
    margin-top: 0.9rem;
    padding: 0.55rem 0.75rem;
    border-radius: 10px;
    border: 1px solid rgba(20, 184, 166, 0.35);
    background: rgba(16, 185, 129, 0.08);
    color: #5eead4;
    font-size: 0.78rem;
    font-weight: 650;
    text-align: center;
}
.table-wrap {
    max-width: 100%;
    overflow-x: auto;
    border: 1px solid #1d3c5a;
    border-radius: 12px;
    background: #091523;
}
.app-table {
    width: 100%;
    min-width: 680px;
    border-collapse: collapse;
    font-size: 0.86rem;
}
.app-table th {
    text-align: left;
    padding: 10px 12px;
    color: #5eead4;
    background: #0f2238;
    border-bottom: 1px solid #1d3c5a;
    white-space: nowrap;
}
.app-table td {
    padding: 9px 12px;
    color: #e2e8f0;
    border-bottom: 1px solid #152b42;
    vertical-align: top;
    overflow-wrap: anywhere;
}
.app-table tr:last-child td { border-bottom: 0; }
@media (max-width: 900px) {
    .model-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .cyber-header { flex-direction: column; align-items: flex-start; }
}
</style>
""",
    unsafe_allow_html=True,
)


def api_get(path: str, **kwargs):
    return requests.get(f"{API_BASE}{path}", timeout=kwargs.pop("timeout", 8), **kwargs)


def api_post(path: str, **kwargs):
    return requests.post(f"{API_BASE}{path}", timeout=kwargs.pop("timeout", 180), **kwargs)


def api_error(response: requests.Response) -> str:
    try:
        payload = response.json()
        return str(payload.get("detail", payload))
    except Exception:
        return response.text[:500]


def render_table(columns: list[tuple[str, str]], rows: list[dict]) -> None:
    headings = "".join(f"<th>{escape(label)}</th>" for label, _ in columns)
    body = []
    for row in rows:
        cells = []
        for _, key in columns:
            value = row.get(key)
            if isinstance(value, float):
                value_text = f"{value:.4f}" if key == "score" else f"{value:.1f}"
            elif value is None or value == "":
                value_text = "—"
            else:
                value_text = str(value)
            cells.append(f"<td>{escape(value_text)}</td>")
        body.append(f"<tr>{''.join(cells)}</tr>")
    st.markdown(
        f"<div class='table-wrap'><table class='app-table'><thead><tr>{headings}</tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def _waveform_peaks(audio_bytes: bytes, suffix: str) -> tuple[list[float], str]:
    bars = [0.22, 0.45, 0.72, 0.38, 0.85, 0.62, 0.92, 0.54, 0.78, 0.42, 0.88, 0.64,
            0.35, 0.76, 0.95, 0.58, 0.44, 0.82, 0.69, 0.48, 0.74, 0.52, 0.32, 0.24]
    duration_label = "Preview"
    if suffix.lower() in {".wav", ".flac"} and audio_bytes:
        try:
            from io import BytesIO
            import soundfile as sf

            data, sr = sf.read(BytesIO(audio_bytes), dtype="float32")
            if data.ndim > 1:
                data = data.mean(axis=1)
            if data.size > 0 and sr > 0:
                secs = int(round(data.size / sr))
                duration_label = f"{secs // 60:02d}:{secs % 60:02d}"
                chunks = np.array_split(np.abs(data), 48)
                peaks = [float(np.max(c)) if c.size else 0.0 for c in chunks]
                top = max(peaks) or 1.0
                bars = [max(0.10, p / top) for p in peaks]
        except Exception:
            pass
    return bars, duration_label


def render_waveform_svg(audio_bytes: bytes, suffix: str) -> str:
    """Build a lightweight SVG amplitude envelope from WAV/FLAC when readable, or a clean placeholder."""
    bars, duration_label = _waveform_peaks(audio_bytes, suffix)
    svg_bars = []
    n = len(bars)
    width = 560
    step = width / max(1, n)
    for idx, amp in enumerate(bars):
        h = max(6.0, amp * 54.0)
        y = 32.0 - h / 2.0
        x = idx * step + 1.5
        color = "#2dd4bf" if idx < n * 0.45 else ("#38bdf8" if idx < n * 0.75 else "#818cf8")
        svg_bars.append(f"<rect x='{x:.1f}' y='{y:.1f}' width='{max(2.5, step - 3):.1f}' height='{h:.1f}' rx='2' fill='{color}' />")
    return (
        "<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;'>"
        "<span style='color:#94a3b8;font-size:0.8rem;'>Audio envelope</span>"
        f"<span class='chip chip-cyan'>{escape(duration_label)}</span></div>"
        f"<svg viewBox='0 0 {width} 64' width='100%' height='64' preserveAspectRatio='none'>{''.join(svg_bars)}</svg>"
    )


def render_animated_audio_player(audio_bytes: bytes, filename: str, mime_type: str | None) -> None:
    """Render an HTML5 audio player with live animated waveform bars while playing."""
    suffix = Path(filename).suffix.lower() or ".wav"
    bars, duration_label = _waveform_peaks(audio_bytes, suffix)
    if len(audio_bytes) > 18 * 1024 * 1024:
        st.markdown(render_waveform_svg(audio_bytes, suffix), unsafe_allow_html=True)
        st.caption(f"File: `{filename}` · {len(audio_bytes) / 1024:.1f} KiB")
        st.audio(audio_bytes, format=mime_type or "audio/wav")
        return

    mime = mime_type or {
        ".wav": "audio/wav",
        ".flac": "audio/flac",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".aac": "audio/aac",
        ".ogg": "audio/ogg",
        ".opus": "audio/opus",
        ".webm": "audio/webm",
    }.get(suffix, "audio/wav")
    b64 = base64.b64encode(audio_bytes).decode("ascii")
    bars_json = json.dumps(bars)
    safe_name = escape(filename)
    size_kib = f"{len(audio_bytes) / 1024:.1f} KiB"

    html_doc = f"""
    <div style="font-family:system-ui,-apple-system,sans-serif;color:#e2e8f0;background:transparent;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <span id="stateLabel" style="color:#94a3b8;font-size:12px;font-weight:600;">Audio envelope · Ready</span>
        <span id="durBadge" style="background:rgba(6,182,212,0.16);color:#67e8f9;border:1px solid rgba(6,182,212,0.38);padding:2px 9px;border-radius:999px;font-size:12px;font-weight:600;">{escape(duration_label)}</span>
      </div>
      <canvas id="waveCanvas" width="600" height="72" style="width:100%;height:72px;display:block;"></canvas>
      <div style="font-size:12px;color:#94a3b8;margin:6px 0 8px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
        File: <code style="color:#5eead4;background:#091524;padding:2px 6px;border-radius:6px;">{safe_name}</code> · {size_kib}
      </div>
      <audio id="player" controls preload="metadata" style="width:100%;height:38px;border-radius:999px;">
        <source src="data:{escape(mime)};base64,{b64}" type="{escape(mime)}" />
      </audio>
    </div>
    <script>
      const baseBars = {bars_json};
      const canvas = document.getElementById("waveCanvas");
      const ctx = canvas.getContext("2d");
      const audio = document.getElementById("player");
      const stateLabel = document.getElementById("stateLabel");
      const durBadge = document.getElementById("durBadge");

      let audioCtx = null;
      let analyser = null;
      let freqData = null;
      let rafId = null;
      let phase = 0;

      function fmtTime(sec) {{
        if (!isFinite(sec) || sec <= 0) return null;
        const s = Math.round(sec);
        return String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
      }}

      audio.addEventListener("loadedmetadata", () => {{
        const t = fmtTime(audio.duration);
        if (t) durBadge.textContent = t;
      }});

      function ensureAnalyser() {{
        if (audioCtx) return;
        try {{
          const AC = window.AudioContext || window.webkitAudioContext;
          audioCtx = new AC();
          const src = audioCtx.createMediaElementSource(audio);
          analyser = audioCtx.createAnalyser();
          analyser.fftSize = 128;
          src.connect(analyser);
          analyser.connect(audioCtx.destination);
          freqData = new Uint8Array(analyser.frequencyBinCount);
        }} catch (e) {{
          analyser = null;
        }}
      }}

      function draw(playing) {{
        const w = canvas.width;
        const h = canvas.height;
        ctx.clearRect(0, 0, w, h);
        const n = baseBars.length;
        const step = w / n;
        const progress = (audio.duration > 0) ? (audio.currentTime / audio.duration) : 0;

        if (playing && analyser && freqData) {{
          analyser.getByteFrequencyData(freqData);
        }}
        phase += playing ? 0.16 : 0;

        for (let i = 0; i < n; i++) {{
          let amp = baseBars[i];
          if (playing) {{
            const fftVal = (analyser && freqData) ? (freqData[i % freqData.length] / 255.0) : 0;
            const wavePulse = 0.25 * Math.abs(Math.sin(phase + i * 0.45));
            amp = Math.min(1.0, Math.max(0.14, amp * 0.65 + fftVal * 0.55 + wavePulse));
          }}
          const barH = Math.max(6, amp * (h - 12));
          const x = i * step + 2;
          const y = (h - barH) / 2;
          const ratio = i / n;
          let color = ratio < 0.45 ? "#2dd4bf" : (ratio < 0.75 ? "#38bdf8" : "#818cf8");
          if (playing && ratio <= progress) {{
            color = "#34d399";
          }}
          ctx.fillStyle = color;
          ctx.beginPath();
          ctx.roundRect(x, y, Math.max(3, step - 4), barH, 3);
          ctx.fill();
        }}

        if (playing) {{
          rafId = requestAnimationFrame(() => draw(true));
        }}
      }}

      audio.addEventListener("play", () => {{
        ensureAnalyser();
        if (audioCtx && audioCtx.state === "suspended") audioCtx.resume();
        stateLabel.textContent = "Playing · Live waveform";
        stateLabel.style.color = "#34d399";
        if (rafId) cancelAnimationFrame(rafId);
        draw(true);
      }});

      audio.addEventListener("pause", () => {{
        stateLabel.textContent = "Paused";
        stateLabel.style.color = "#94a3b8";
        if (rafId) cancelAnimationFrame(rafId);
        draw(false);
      }});

      audio.addEventListener("ended", () => {{
        stateLabel.textContent = "Audio envelope · Finished";
        stateLabel.style.color = "#94a3b8";
        if (rafId) cancelAnimationFrame(rafId);
        draw(false);
      }});

      draw(false);
    </script>
    """
    components.html(html_doc, height=168)


def show_result(result: dict) -> None:
    st.session_state.latest_result = result
    risk = result.get("risk_state", "inconclusive")
    label = result.get("display_label", "Result")
    score = result.get("score")
    score_text = f"{float(score):+.4f}" if isinstance(score, (int, float)) else "—"
    prediction = str(result.get("prediction", "—")).replace("_", " ").upper()
    duration = result.get("duration_seconds", 0)
    detected_format = result.get("detected_format", "—")
    flags = result.get("quality_flags", [])
    breakdown = result.get("model_breakdown") or []
    video_info = result.get("video_analysis")

    if risk == "suspicious" or (video_info and video_info.get("risk_state") == "suspicious"):
        st.error(f"Potential spoof/artificial media detected — verify through another channel before trusting this file.")
    elif risk == "inconclusive":
        st.warning(f"{label} — uncertain result; verify through another channel.")
    else:
        st.success(f"{label} — low-risk signal only (not speaker identity proof).")

    left_col, right_col = st.columns([1.8, 1.25])
    with left_col:
        st.markdown("<div class='glass-card'><div class='card-title'>Detection Result</div>", unsafe_allow_html=True)
        cards = []
        if breakdown:
            item = breakdown[0]
            m_pred = str(item.get("prediction", "—")).upper()
            chip_cls = "chip-teal" if m_pred == "BONAFIDE" else "chip-red"
            m_score = item.get("score")
            m_score_txt = f"{float(m_score):+.4f}" if isinstance(m_score, (int, float)) else "—"
            cards.append(
                "<div class='model-card'>"
                f"<div class='model-name'>Audio · {escape(str(item.get('name', 'WavLM-Deepfake')))}</div>"
                f"<div class='model-score'>{escape(m_score_txt)}</div>"
                f"<div class='model-meta'><span class='chip {chip_cls}'>{escape(m_pred)}</span></div>"
                f"<div class='model-meta' style='margin-top:6px;'>{escape(str(item.get('device', '—')).upper())} · "
                f"{float(item.get('inference_latency_ms', 0)):.0f} ms</div>"
                "</div>"
            )
        if video_info:
            v_pred = str(video_info.get("prediction", "—")).upper()
            v_cls_chip = "chip-teal" if v_pred == "HUMAN" else "chip-red"
            v_score = video_info.get("score")
            v_score_txt = f"{float(v_score):+.4f}" if isinstance(v_score, (int, float)) else "—"
            cards.append(
                "<div class='model-card'>"
                "<div class='model-name'>Video Frames · AI-Image-Detector</div>"
                f"<div class='model-score'>{escape(v_score_txt)}</div>"
                f"<div class='model-meta'><span class='chip {v_cls_chip}'>{escape(v_pred)}</span></div>"
                f"<div class='model-meta' style='margin-top:6px;'>{escape(str(video_info.get('device', '—')).upper())} · "
                f"{int(video_info.get('frames_scored', 0))} frames · "
                f"{float(video_info.get('inference_latency_ms', 0)):.0f} ms</div>"
                "</div>"
            )
        if cards:
            st.markdown(f"<div class='model-grid'>{''.join(cards)}</div>", unsafe_allow_html=True)
        st.caption(
            f"Format: {detected_format} · Duration: {duration:.2f} s · "
            f"Windows: {result.get('windows_scored', 0)} · Quality warnings: {', '.join(flags) if flags else 'none'}"
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        overall_risk = risk
        if video_info:
            v_risk = video_info.get("risk_state", "inconclusive")
            if v_risk == "suspicious" or risk == "suspicious":
                overall_risk = "suspicious"
            elif v_risk == "inconclusive" or risk == "inconclusive":
                overall_risk = "inconclusive"

        v_cls = f"verdict-{overall_risk}" if overall_risk in {"suspicious", "inconclusive", "low_risk"} else "verdict-inconclusive"

        if overall_risk == "suspicious":
            conclusion_text = "Potential spoof or artificial media detected. Do not trust this file without independent verification."
        elif overall_risk == "inconclusive":
            conclusion_text = "Result is inconclusive (near threshold, short clip, or low-quality media). Verify independently."
        else:
            conclusion_text = "No strong spoofing or artificial-frame artifacts detected, though this is not proof of identity."

        verdict_heading = prediction if not video_info else f"AUDIO: {prediction} · VIDEO: {str(video_info.get('prediction', '—')).upper()}"
        st.markdown(
            f"<div class='verdict-card {v_cls}'>"
            "<div class='card-title' style='margin-bottom:4px;'>Conclusion</div>"
            f"<div class='verdict-title'>{escape(verdict_heading)}</div>"
            f"<div class='verdict-score'>{escape(score_text)}</div>"
            "<div class='verdict-sub'>Audio raw logit margin<br><b>Not a probability</b></div>"
            f"<div style='margin-top:8px;'><span class='chip chip-amber'>Provisional: {escape(overall_risk.replace('_', ' ').title())}</span></div>"
            f"<p style='font-size:0.8rem;color:#e2e8f0;margin-top:10px;text-align:left;line-height:1.45;'>{escape(conclusion_text)}</p>"
            "</div>",
            unsafe_allow_html=True,
        )

    st.caption(
        "Raw score is a bona-fide-minus-spoof logit margin, not a probability. "
        "This detects spoofing patterns and does not verify speaker identity."
    )


# Check API & model health
api_ok = False
status_text = "API unreachable"
try:
    health = api_get("/health").json()
    if health.get("model_loaded"):
        api_ok = True
        device = "unknown"
        gpu_note = ""
        model_count = 1
        try:
            info = api_get("/model-info").json()
            device = info.get("device", "unknown")
            gpu_name = info.get("gpu_name")
            if device == "cuda" and gpu_name:
                gpu_note = f" ({gpu_name})"
            loaded_models = [m for m in info.get("ensemble_models", []) if m.get("loaded")]
            if loaded_models:
                model_count = len(loaded_models)
        except requests.RequestException:
            pass
        status_text = f"API connected · WavLM-Deepfake loaded on {device.upper()}{gpu_note}"
    else:
        status_text = f"Model not loaded: {health.get('model_error') or 'unavailable'}"
except requests.RequestException:
    status_text = f"Cannot reach FastAPI at {API_BASE}. Start it with `uvicorn backend.main:app --host 127.0.0.1 --port 8000`."

pill_html = (
    "<span class='status-pill pill-ready'>● System Ready</span>"
    if api_ok
    else "<span class='status-pill pill-down'>● Offline / Degraded</span>"
)

st.markdown(
    f"""
<div class="cyber-header">
  <div class="cyber-brand">
    <div class="shield-badge" aria-hidden="true">
      <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
        <path d="M9 12v-1a3 3 0 0 1 6 0v1"/>
        <path d="M12 12v4"/>
      </svg>
    </div>
    <div>
      <div class="hero-title">Voice Clone <span>Defense</span></div>
      <div class="hero-subtitle">Local audio anti-spoofing &amp; voice-clone detection</div>
    </div>
  </div>
  <div>{pill_html}</div>
</div>
""",
    unsafe_allow_html=True,
)

if not api_ok:
    st.error(f"❌ {status_text}")

# Sidebar
st.sidebar.markdown(
    """
<div class="sidebar-brand">
  <div style="font-size:1.15rem;font-weight:800;color:#f8fafc;">🛡️ Voice Clone <span style="color:#2dd4bf;">Defense</span></div>
  <div style="font-size:0.78rem;color:#94a3b8;margin-top:2px;">Local Audio Anti-Spoofing</div>
</div>
""",
    unsafe_allow_html=True,
)
pages = ["Analyze Audio", "Live Microphone", "History"]
page = st.sidebar.radio("Navigation", pages)
st.sidebar.markdown("---")
st.sidebar.info(
    "Uploaded audio is processed in memory or a temporary file and deleted after analysis. Raw audio is not saved."
)
st.sidebar.markdown("<div class='sidebar-tagline'>Detect. Verify. Stay Secure.</div>", unsafe_allow_html=True)


if page == "Analyze Audio":
    tab_single, tab_batch = st.tabs(["Single File Upload", "Batch Analysis"])

    with tab_single:
        col_up, col_prev = st.columns([1.05, 1.25])
        with col_up:
            st.markdown(
                """
<div class="glass-card">
  <div class="card-title">Upload Audio or Video</div>
  <div class="card-sub">Upload audio (WAV, FLAC, MP3, M4A/AAC, OGG/Opus) or video (MP4, MOV, MKV, AVI, WebM) to analyze its speech track.</div>
  <div class="step-row">
    <span class="chip chip-teal">Max 25 MiB</span>
    <span class="chip chip-cyan">1.0 s – 180 s</span>
    <span class="chip chip-amber">&lt; 4.04 s inconclusive</span>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )
            upload = st.file_uploader(
                "Choose an audio or video file (WAV, FLAC, MP3, M4A, OGG, MP4, MOV, MKV)",
                type=["wav", "flac", "mp3", "m4a", "aac", "ogg", "opus", "webm", "wma", "mp4", "mov", "mkv", "avi"],
                key="single_upload",
            )
            st.caption("Video files have their audio track extracted locally. Lossy compression may affect anti-spoofing scores.")

        with col_prev:
            st.markdown("<div class='glass-card'><div class='card-title'>Media Preview</div>", unsafe_allow_html=True)
            if upload:
                suffix = Path(upload.name).suffix.lower()
                if suffix in {".mp4", ".mov", ".mkv", ".avi", ".webm"}:
                    st.video(upload.getvalue())
                    st.caption(f"Video file: `{upload.name}` ({len(upload.getvalue()) / 1024:.1f} KiB) — audio track will be analyzed.")
                else:
                    render_animated_audio_player(upload.getvalue(), upload.name, upload.type)
            else:
                st.markdown(render_waveform_svg(b"", ".wav"), unsafe_allow_html=True)
                st.caption("Select an audio file on the left to preview its waveform and playback before analysis.")
            st.markdown("</div>", unsafe_allow_html=True)

        if upload and st.button("Analyze audio", type="primary"):
            with st.spinner("Decoding and running WavLM-Deepfake analysis..."):
                try:
                    response = api_post(
                        "/analyze",
                        files={"file": (upload.name, upload.getvalue(), upload.type or "application/octet-stream")},
                    )
                    if response.ok:
                        show_result(response.json())
                    else:
                        st.error(api_error(response))
                except requests.RequestException as exc:
                    st.error(f"API request failed: {exc}")
        elif st.session_state.get("latest_result"):
            show_result(st.session_state.latest_result)
        else:
            st.markdown(
                "<div class='glass-card'>"
                "<div class='card-title'>Detection Result &amp; Conclusion</div>"
                "<div class='card-sub'>Upload an audio recording above and click <b>Analyze audio</b> to view the WavLM-Deepfake result and conclusion.</div>"
                "</div>",
                unsafe_allow_html=True,
            )

        # Bottom row: Recent Analysis History + Key Features
        hist_col, feat_col = st.columns([1.85, 1.0])
        with hist_col:
            st.markdown("<div class='glass-card'><div class='card-title'>Recent Analysis History</div>", unsafe_allow_html=True)
            try:
                ev_resp = api_get("/events?limit=5")
                if ev_resp.ok and ev_resp.json().get("events"):
                    render_table(
                        [
                            ("ID", "id"),
                            ("Sample", "sample_id"),
                            ("Prediction", "prediction"),
                            ("Raw score", "score"),
                            ("Risk", "risk_state"),
                            ("Created", "created_at"),
                        ],
                        ev_resp.json()["events"],
                    )
                else:
                    st.caption("No analysis events recorded yet.")
            except requests.RequestException:
                st.caption("History unavailable while API is offline.")
            st.markdown("</div>", unsafe_allow_html=True)

        with feat_col:
            st.markdown(
                """
<div class="glass-card">
  <div class="card-title">System Summary</div>
  <div style="font-size:0.86rem;line-height:1.75;color:#cbd5e1;">
    Detector: WavLM-Deepfake<br>
    Input: 16 kHz mono audio<br>
    Formats: WAV, FLAC, MP3, M4A, OGG<br>
    Privacy: Audio is not saved<br>
    Scope: Spoofing check, not speaker ID
  </div>
</div>
""",
                unsafe_allow_html=True,
            )

    with tab_batch:
        st.markdown(
            """
<div class="glass-card">
  <div class="card-title">Compare Multiple Recordings</div>
  <div class="step-row">
    <span class="chip chip-teal">Up to 16 audio files</span>
    <span class="chip chip-cyan">Max 25 MiB / file · 50 MiB total</span>
    <span class="chip chip-amber">1.0 s – 180 s per clip</span>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
        uploads = st.file_uploader(
            "Choose up to 16 audio or video files",
            type=["wav", "flac", "mp3", "m4a", "aac", "ogg", "opus", "webm", "wma", "mp4", "mov", "mkv", "avi"],
            accept_multiple_files=True,
            key="batch_upload",
        )
        if len(uploads) > 16:
            st.warning("Only batches of 16 files or fewer are accepted.")
        if uploads and len(uploads) <= 16 and st.button("Analyze batch", type="primary"):
            with st.spinner("Decoding and analyzing batch..."):
                try:
                    files = [("files", (f.name, f.getvalue(), f.type or "application/octet-stream")) for f in uploads]
                    response = api_post("/analyze-batch", files=files, timeout=600)
                    if response.ok:
                        st.session_state.batch_results = response.json()["results"]
                    else:
                        st.error(api_error(response))
                except requests.RequestException as exc:
                    st.error(f"Batch request failed: {exc}")
        if st.session_state.get("batch_results"):
            render_table(
                [
                    ("File", "filename"),
                    ("Format", "detected_format"),
                    ("Processed", "ok"),
                    ("Prediction", "prediction"),
                    ("Score", "score"),
                    ("Risk", "risk_state"),
                    ("Duration s", "duration_seconds"),
                    ("Server ms", "server_total_latency_ms"),
                    ("Error", "error"),
                ],
                st.session_state.batch_results,
            )


elif page == "Live Microphone":
    st.header("Live Microphone")
    st.write(
        "Record directly from your microphone and run the **WavLM-Deepfake** anti-spoofing detector. "
        "Recordings are analyzed in memory and not saved."
    )
    st.caption("Record at least 4.5 seconds of speech for a full model window (clips under 4.04 s are marked inconclusive).")

    mic_audio = st.audio_input("Record from microphone", key="mic_recorder")
    if mic_audio:
        mic_bytes = mic_audio.getvalue()
        render_animated_audio_player(mic_bytes, mic_audio.name or "microphone.wav", mic_audio.type or "audio/wav")
        if st.button("Analyze microphone recording", type="primary"):
            with st.spinner("Running WavLM-Deepfake analysis..."):
                try:
                    response = api_post(
                        "/analyze",
                        files={"file": (mic_audio.name or "microphone.wav", mic_bytes, mic_audio.type or "audio/wav")},
                    )
                    if response.ok:
                        show_result(response.json())
                    else:
                        st.error(api_error(response))
                except requests.RequestException as exc:
                    st.error(f"API request failed: {exc}")
    else:
        st.info("Click the microphone button above to record audio, then click **Analyze microphone recording**.")


elif page == "History":
    st.header("Analysis History")
    st.write("Local SQLite log of analysis metadata and scores. Raw uploaded audio is not stored.")

    try:
        response = api_get("/events?limit=200")
        if response.ok:
            payload = response.json()
            counts = payload.get("counts", {})
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total analyses", str(counts.get("total_analyzed", 0)))
            c2.metric("Spoof alerts", str(counts.get("potential_spoof_alerts", 0)))
            c3.metric("Uncertain", str(counts.get("uncertain", 0)))
            c4.metric("Bona-fide signals", str(counts.get("bonafide_predictions", 0)))

            rows = payload.get("events", [])
            if rows:
                render_table(
                    [
                        ("ID", "id"),
                        ("Created", "created_at"),
                        ("Sample", "sample_id"),
                        ("Source", "source"),
                        ("Ground truth", "ground_truth"),
                        ("Prediction", "prediction"),
                        ("Score", "score"),
                        ("Risk", "risk_state"),
                        ("Latency ms", "latency_ms"),
                        ("Error", "error"),
                    ],
                    rows,
                )
            else:
                st.info("No analysis events recorded yet.")
        else:
            st.error(api_error(response))
    except requests.RequestException as exc:
        st.error(f"API request failed: {exc}")

    with st.expander("Delete local event history"):
        st.write("Removes event metadata rows from the local SQLite database. Does not delete demo audio files.")
        if st.button("Clear all history", type="secondary"):
            try:
                response = requests.delete(f"{API_BASE}/events?confirm=true", timeout=30)
                if response.ok:
                    st.success(response.json().get("message", "History cleared."))
                else:
                    st.error(api_error(response))
            except requests.RequestException as exc:
                st.error(f"API request failed: {exc}")
