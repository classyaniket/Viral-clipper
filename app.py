"""
Viral Live Clipper — a single-file Streamlit app for Hugging Face Spaces.

Workflow
--------
1. Acquire a YouTube Live replay (or a bounded active-live sample) with yt-dlp,
   transcribe it with Whisper, read live chat (YouTube Data API for active chat,
   replay chat for VODs), and find a 30–90 second moment where chat and audio
   both spike.
2. Reframe to 9:16, optionally add a circular streamer face-cam, and burn in
   styled captions.
3. Generate metadata with Gemini 1.5 Flash, upload through YouTube Data API v3
   OAuth2, and save the upload record in Supabase.

Required Streamlit secrets
--------------------------
GEMINI_API_KEY, SUPABASE_URL, SUPABASE_KEY, YOUTUBE_API_KEY,
YOUTUBE_CLIENT_ID, YOUTUBE_CLIENT_SECRET

No API key or token is stored in this file.
"""

from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import threading
import time
import uuid
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yt_dlp
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

import google.generativeai as genai
from supabase import create_client


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

APP_NAME = "Viral Live Clipper"
MIN_CLIP_SECONDS = 30.0
MAX_CLIP_SECONDS = 90.0
# A 30-second candidate is cut at 30.25 s so container/frame rounding can never
# produce a file shorter than the required 30 seconds.
SAFE_MIN_CUT_SECONDS = 30.25
OUTPUT_WIDTH = 720
OUTPUT_HEIGHT = 1280
UPLOADS_TABLE = "uploads"
CAPTION_STYLES = [
    "Hormozi Big Yellow",
    "MrBeast White with Black Stroke",
    "Neon Glow",
    "Simple White",
]
REFRAME_MODES = ["Auto Face-Track", "Manual Drag", "Blur Background"]
OAUTH_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
ACTIVE_SAMPLE_SECONDS = 180  # active broadcasts are sampled in real time


def _secret(name: str) -> str | None:
    """Read a secret without crashing the whole Space when setup is incomplete."""
    try:
        value = st.secrets[name]
        return str(value) if value is not None and str(value).strip() else None
    except Exception:
        return None


# All credentials come from Hugging Face / Streamlit secrets.
GEMINI_API_KEY = _secret("GEMINI_API_KEY")
SUPABASE_URL = _secret("SUPABASE_URL")
SUPABASE_KEY = _secret("SUPABASE_KEY")
YOUTUBE_API_KEY = _secret("YOUTUBE_API_KEY")
YOUTUBE_CLIENT_ID = _secret("YOUTUBE_CLIENT_ID")
YOUTUBE_CLIENT_SECRET = _secret("YOUTUBE_CLIENT_SECRET")

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

supabase = None
if SUPABASE_URL and SUPABASE_KEY:
    try:
        supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
    except Exception as exc:
        # The UI shows the setup error when the user tries to use Supabase.
        SUPABASE_INIT_ERROR = str(exc)
    else:
        SUPABASE_INIT_ERROR = None
else:
    SUPABASE_INIT_ERROR = None


# ---------------------------------------------------------------------------
# Page theme
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --bg: #09090b;
        --panel: #131318;
        --panel-2: #1a1a22;
        --border: #2b2b36;
        --text: #f4f4f5;
        --muted: #9ca3af;
        --purple: #8b5cf6;
        --pink: #ec4899;
        --cyan: #22d3ee;
    }
    .stApp, [data-testid="stAppViewContainer"] {
        background: radial-gradient(circle at 85% -10%, #211638 0, var(--bg) 34%);
        color: var(--text);
    }
    [data-testid="stHeader"] { background: rgba(9, 9, 11, .75); }
    [data-testid="stSidebar"] {
        background: #0e0e12;
        border-right: 1px solid var(--border);
    }
    .block-container { max-width: 1480px; padding-top: 1.3rem; padding-bottom: 4rem; }
    h1, h2, h3, h4, p, label, span { color: var(--text); }
    .hero {
        padding: 1.25rem 1.45rem;
        margin-bottom: 1rem;
        border: 1px solid var(--border);
        border-radius: 20px;
        background: linear-gradient(120deg, rgba(139,92,246,.16), rgba(34,211,238,.05));
    }
    .hero h1 { margin: 0; font-size: 2rem; letter-spacing: -.04em; }
    .hero p { margin: .35rem 0 0; color: var(--muted); }
    .gradient-text {
        background: linear-gradient(90deg, #a78bfa, #f472b6, #67e8f9);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .panel {
        border: 1px solid var(--border);
        border-radius: 16px;
        background: rgba(19,19,24,.88);
        padding: 1rem;
        margin-bottom: .8rem;
    }
    .muted { color: var(--muted) !important; font-size: .9rem; }
    .pill {
        display: inline-block;
        border: 1px solid #3f3f46;
        border-radius: 999px;
        padding: .18rem .6rem;
        margin: .12rem .2rem .12rem 0;
        color: #d4d4d8;
        font-size: .78rem;
        background: #18181b;
    }
    .stButton > button, .stDownloadButton > button {
        border: 0;
        border-radius: 11px;
        color: white;
        font-weight: 700;
        background: linear-gradient(95deg, var(--purple), var(--pink));
        box-shadow: 0 5px 22px rgba(139,92,246,.2);
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        filter: brightness(1.1);
        color: white;
    }
    .stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div {
        background: var(--panel-2) !important;
        border-color: var(--border) !important;
        color: var(--text) !important;
        border-radius: 10px !important;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid var(--border); }
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        border-radius: 10px 10px 0 0;
        padding: 0 20px;
        background: transparent;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(139,92,246,.13);
        border-bottom: 2px solid var(--purple);
    }
    [data-testid="stMetric"] {
        background: var(--panel);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: .7rem .9rem;
    }
    div[data-testid="stExpander"] {
        background: var(--panel);
        border: 1px solid var(--border);
        border-radius: 12px;
    }
    .upload-card {
        padding: .8rem 1rem;
        border: 1px solid var(--border);
        border-radius: 12px;
        margin-bottom: .55rem;
        background: var(--panel);
    }
    .upload-card a { color: #a78bfa; text-decoration: none; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def ensure_ffmpeg() -> str:
    """Return an FFmpeg executable; packages.txt normally supplies it on HF."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        # Whisper invokes the command name `ffmpeg`, so expose a temporary shim.
        shim_dir = Path(tempfile.gettempdir()) / "viral_clipper_ffmpeg"
        shim_dir.mkdir(parents=True, exist_ok=True)
        shim = shim_dir / "ffmpeg"
        if not shim.exists():
            try:
                shim.symlink_to(exe)
            except Exception:
                shutil.copy2(exe, shim)
            shim.chmod(0o755)
        os.environ["PATH"] = str(shim_dir) + os.pathsep + os.environ.get("PATH", "")
        return str(shim)
    except Exception:
        return "ffmpeg"


FFMPEG = ensure_ffmpeg()


def run_command(args: list[str], timeout: int = 1800) -> None:
    result = subprocess.run(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        tail = "\n".join(result.stderr.splitlines()[-18:])
        raise RuntimeError(f"Command failed ({result.returncode}):\n{tail}")


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except Exception:
        return default


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def format_time(seconds: float) -> str:
    seconds = max(0, int(seconds))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}:{minutes:02d}:{sec:02d}" if hours else f"{minutes:d}:{sec:02d}"


def file_signature(path: str | None) -> str:
    if not path:
        return ""
    p = Path(path)
    if not p.exists():
        return ""
    return f"{p}:{p.stat().st_size}:{p.stat().st_mtime_ns}"


def extract_video_id(url: str) -> str | None:
    """Accept watch, youtu.be, /live/, /shorts/, and /embed/ YouTube URLs."""
    try:
        parsed = urlparse(url.strip())
        host = (parsed.hostname or "").lower().removeprefix("www.")
        candidate = None
        if host == "youtu.be":
            candidate = parsed.path.strip("/").split("/")[0]
        elif host in {"youtube.com", "m.youtube.com", "music.youtube.com"}:
            if parsed.path == "/watch":
                candidate = parse_qs(parsed.query).get("v", [None])[0]
            else:
                parts = [p for p in parsed.path.split("/") if p]
                if len(parts) >= 2 and parts[0] in {"live", "shorts", "embed", "v"}:
                    candidate = parts[1]
        if candidate and re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate):
            return candidate
    except Exception:
        pass
    return None


def probe_video(path: str | Path) -> dict[str, float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open the downloaded video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0
    cap.release()
    if fps <= 0 or not math.isfinite(fps):
        fps = 30.0
    duration = frames / fps if frames > 0 else 0.0
    return {
        "fps": float(fps),
        "frames": float(frames),
        "width": float(width),
        "height": float(height),
        "duration": float(duration),
    }


def read_video_frame(path: str | Path, seconds: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0, seconds) * 1000.0)
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Could not read a preview frame from the clip.")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def image_to_data_uri(image: Image.Image, quality: int = 82) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def init_state() -> None:
    defaults = {
        "work_dir": None,
        "source_path": None,
        "source_url": None,
        "video_id": None,
        "source_title": "",
        "clip_path": None,
        "analysis_id": None,
        "clip_start": 0.0,
        "clip_duration": 0.0,
        "viral_score": 0.0,
        "chat_peak": 0.0,
        "audio_peak": 0.0,
        "chat_source": "Not analyzed",
        "chat_message_count": 0,
        "transcript_segments": [],
        "clip_segments": [],
        "transcript_text": "",
        "reframe_mode": "Auto Face-Track",
        "crop_center_x": 0.5,
        "crop_center_y": 0.5,
        "face_overlay": False,
        "face_x": 0.78,
        "face_y": 0.20,
        "face_size": 0.28,
        "face_source_box": None,
        "caption_style": CAPTION_STYLES[0],
        "preview_time": 0.0,
        "final_path": None,
        "render_signature": "",
        "crop_nonce": "",
        "face_nonce": "",
        "metadata_for": "",
        "meta_title": "",
        "meta_description": "",
        "meta_hashtags": "",
        "youtube_credentials": None,
        "last_upload": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


def apply_state(values: dict[str, Any]) -> None:
    """SessionStateProxy is mapping-like but does not consistently expose update()."""
    for state_key, state_value in values.items():
        st.session_state[state_key] = state_value


# ---------------------------------------------------------------------------
# A tiny dependency-free Streamlit component for real pointer-based dragging.
# The Python app remains one file; this HTML is written to a temp directory.
# ---------------------------------------------------------------------------

_DRAG_COMPONENT_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><style>
html,body{margin:0;background:transparent;font-family:Inter,system-ui,sans-serif;overflow:hidden}
#stage{position:relative;user-select:none;touch-action:none;border-radius:14px;overflow:hidden;background:#0c0c10;border:1px solid #34343f}
#bg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
#crop{position:absolute;border:2px solid #a78bfa;background:rgba(139,92,246,.10);box-shadow:0 0 0 9999px rgba(0,0,0,.52);cursor:grab;box-sizing:border-box}
#crop:after{content:'9:16 CROP';position:absolute;left:6px;top:5px;background:#8b5cf6;color:#fff;border-radius:5px;padding:2px 6px;font-size:11px;font-weight:800}
#face{position:absolute;border:3px solid #67e8f9;border-radius:50%;background:rgba(34,211,238,.12);box-shadow:0 0 18px #22d3ee88;cursor:grab;box-sizing:border-box;display:none;align-items:center;justify-content:center;color:#cffafe;font-size:11px;font-weight:800}
#tip{position:absolute;left:8px;bottom:8px;background:#09090bee;border:1px solid #3f3f46;color:#d4d4d8;border-radius:7px;padding:4px 8px;font-size:11px;pointer-events:none}
</style></head><body>
<div id="stage"><img id="bg"><div id="crop"></div><div id="face">FACE</div><div id="tip"></div></div>
<script>
let A=null, drag=null, crop=null, face=null, dw=0, dh=0;
const stage=document.getElementById('stage'), bg=document.getElementById('bg');
const cropEl=document.getElementById('crop'), faceEl=document.getElementById('face');
function post(msg){parent.postMessage(Object.assign({isStreamlitMessage:true},msg),'*');}
function value(v){post({type:'streamlit:setComponentValue',value:v,dataType:'json'});}
function height(){post({type:'streamlit:setFrameHeight',height:document.body.scrollHeight+8});}
function layout(){
  if(!A)return;
  const maxW=A.mode==='crop'?700:390, maxH=A.mode==='crop'?480:650;
  const scale=Math.min(maxW/A.image_width,maxH/A.image_height,(window.innerWidth-12)/A.image_width);
  dw=Math.max(120,Math.floor(A.image_width*scale)); dh=Math.floor(A.image_height*scale);
  stage.style.width=dw+'px';stage.style.height=dh+'px';
  cropEl.style.display=A.mode==='crop'?'block':'none';
  faceEl.style.display=(A.mode==='overlay'&&A.face_enabled)?'flex':'none';
  document.getElementById('tip').textContent=A.mode==='crop'?'Drag the 9:16 window':'Drag the circular face-cam';
  draw();height();
}
function draw(){
  if(A.mode==='crop'&&crop){
    cropEl.style.left=(crop.x/A.image_width*dw)+'px';cropEl.style.top=(crop.y/A.image_height*dh)+'px';
    cropEl.style.width=(crop.w/A.image_width*dw)+'px';cropEl.style.height=(crop.h/A.image_height*dh)+'px';
  }
  if(A.mode==='overlay'&&face){
    const d=face.d*dw;
    faceEl.style.width=d+'px';faceEl.style.height=d+'px';
    faceEl.style.left=(face.x*dw-d/2)+'px';faceEl.style.top=(face.y*dh-d/2)+'px';
  }
}
function point(e){const r=stage.getBoundingClientRect();return{x:e.clientX-r.left,y:e.clientY-r.top};}
function start(e,kind){e.preventDefault();drag={kind,p:point(e),crop:crop?{...crop}:null,face:face?{...face}:null};e.target.setPointerCapture(e.pointerId);}
function move(e){
  if(!drag)return;const p=point(e),dx=p.x-drag.p.x,dy=p.y-drag.p.y;
  if(drag.kind==='crop'){
    crop.x=Math.max(0,Math.min(A.image_width-crop.w,drag.crop.x+dx/dw*A.image_width));
    crop.y=Math.max(0,Math.min(A.image_height-crop.h,drag.crop.y+dy/dh*A.image_height));
  }else{
    const d=face.d*dw;
    face.x=Math.max(face.d/2,Math.min(1-face.d/2,drag.face.x+dx/dw));
    face.y=Math.max(d/2/dh,Math.min(1-d/2/dh,drag.face.y+dy/dh));
  }draw();
}
function end(){
  if(!drag)return;
  if(drag.kind==='crop')value({kind:'crop',x:crop.x/A.image_width,y:crop.y/A.image_height,w:crop.w/A.image_width,h:crop.h/A.image_height,nonce:Date.now()});
  else value({kind:'overlay',x:face.x,y:face.y,d:face.d,nonce:Date.now()});
  drag=null;
}
cropEl.addEventListener('pointerdown',e=>start(e,'crop'));
faceEl.addEventListener('pointerdown',e=>start(e,'overlay'));
window.addEventListener('pointermove',move);window.addEventListener('pointerup',end);
window.addEventListener('message',e=>{
  if(!e.data||e.data.type!=='streamlit:render')return;
  A=e.data.args;bg.src=A.image;
  crop=A.crop?{...A.crop}:null;face=A.face?{...A.face}:null;
  if(bg.complete)layout();else bg.onload=layout;
});
window.addEventListener('resize',layout);
post({type:'streamlit:componentReady',apiVersion:1});height();
</script></body></html>"""

_COMPONENT_DIR = Path(tempfile.gettempdir()) / "viral_clipper_drag_v1"
_COMPONENT_DIR.mkdir(parents=True, exist_ok=True)
_component_file = _COMPONENT_DIR / "index.html"
if not _component_file.exists() or _component_file.read_text(encoding="utf-8") != _DRAG_COMPONENT_HTML:
    _component_file.write_text(_DRAG_COMPONENT_HTML, encoding="utf-8")
_drag_surface = components.declare_component("viral_clipper_drag_v1", path=str(_COMPONENT_DIR))


def drag_surface(
    image: Image.Image,
    mode: str,
    *,
    crop: dict[str, float] | None = None,
    face: dict[str, float] | None = None,
    face_enabled: bool = False,
    key: str,
) -> dict[str, Any] | None:
    return _drag_surface(
        image=image_to_data_uri(image),
        image_width=image.width,
        image_height=image.height,
        mode=mode,
        crop=crop,
        face=face,
        face_enabled=face_enabled,
        key=key,
        default=None,
    )


# ---------------------------------------------------------------------------
# Download, transcription, chat, and moment detection
# ---------------------------------------------------------------------------


def download_live_replay(
    url: str, work_dir: Path
) -> tuple[Path | None, str, list[Path], dict[str, Any]]:
    """Download a replay, or return stream info when the broadcast is active."""
    options = {
        "outtmpl": str(work_dir / "source.%(ext)s"),
        "format": "bv*[height<=720]+ba/b[height<=720]/b",
        "merge_output_format": "mkv",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 4,
        "fragment_retries": 4,
        "continuedl": True,
        "overwrites": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["live_chat"],
        # Replay chat is exposed as a subtitle-like stream on completed lives.
        "subtitlesformat": "json",
    }
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=False)
        title = str(info.get("title") or "YouTube Live")
        if info.get("is_live"):
            return None, title, [], info
        info = ydl.process_ie_result(info, download=True)

    candidates = [
        p
        for p in work_dir.glob("source*")
        if p.is_file()
        and p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov", ".m4v"}
        and p.stat().st_size > 100_000
    ]
    if not candidates:
        raise RuntimeError("yt-dlp did not produce a downloadable video file.")
    source = max(candidates, key=lambda p: p.stat().st_size)
    chat_files = list(work_dir.glob("*live_chat*.json*"))
    return source, title, chat_files, info


def extract_audio(source: Path, work_dir: Path) -> Path:
    audio_path = work_dir / "audio.wav"
    run_command(
        [
            FFMPEG,
            "-y",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(audio_path),
        ]
    )
    return audio_path


@st.cache_resource(show_spinner=False)
def load_whisper_model(model_name: str):
    import whisper

    return whisper.load_model(model_name)


def transcribe_audio(audio_path: Path, model_name: str) -> list[dict[str, Any]]:
    model = load_whisper_model(model_name)
    result = model.transcribe(
        str(audio_path),
        fp16=False,
        verbose=False,
        condition_on_previous_text=False,
    )
    segments = []
    for segment in result.get("segments", []):
        text = str(segment.get("text", "")).strip()
        if text:
            segments.append(
                {
                    "start": float(segment.get("start", 0)),
                    "end": float(segment.get("end", 0)),
                    "text": text,
                }
            )
    return segments


def audio_energy_by_second(audio_path: Path) -> np.ndarray:
    values: list[float] = []
    with wave.open(str(audio_path), "rb") as wav:
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        if sample_width != 2:
            return np.zeros(1, dtype=float)
        chunk_size = sample_rate
        while True:
            raw = wav.readframes(chunk_size)
            if not raw:
                break
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
            if channels > 1:
                samples = samples.reshape(-1, channels).mean(axis=1)
            if samples.size:
                values.append(float(np.sqrt(np.mean(np.square(samples / 32768.0)))))
    return np.asarray(values or [0.0], dtype=float)


def _walk_json(value: Any) -> Iterable[Any]:
    yield value
    if isinstance(value, dict):
        for child in value.values():
            yield from _walk_json(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_json(child)


def _chat_action_text(action: Any) -> str:
    for node in _walk_json(action):
        if not isinstance(node, dict):
            continue
        for renderer_key in (
            "liveChatTextMessageRenderer",
            "liveChatPaidMessageRenderer",
            "liveChatPaidStickerRenderer",
        ):
            renderer = node.get(renderer_key)
            if isinstance(renderer, dict):
                message = renderer.get("message", {})
                runs = message.get("runs", []) if isinstance(message, dict) else []
                text = "".join(str(run.get("text", "")) for run in runs if isinstance(run, dict))
                if not text:
                    text = str(renderer.get("purchaseAmountSymbol", ""))
                if text.strip():
                    return text.strip()
    return ""


def parse_replay_chat(paths: list[Path]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for path in paths:
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception:
            continue
        parsed_objects = []
        for line in lines:
            if not line.strip():
                continue
            try:
                parsed_objects.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        if not parsed_objects:
            try:
                parsed_objects = [json.loads("\n".join(lines))]
            except Exception:
                continue
        for obj in parsed_objects:
            for node in _walk_json(obj):
                if not isinstance(node, dict) or "replayChatItemAction" not in node:
                    continue
                replay = node.get("replayChatItemAction") or {}
                offset_ms = safe_float(replay.get("videoOffsetTimeMsec"), -1)
                if offset_ms < 0:
                    continue
                for action in replay.get("actions", []):
                    text = _chat_action_text(action)
                    if text:
                        messages.append({"time": offset_ms / 1000.0, "text": text})
    unique = {(round(m["time"], 2), m["text"]): m for m in messages}
    return sorted(unique.values(), key=lambda m: m["time"])


def fetch_youtube_api_chat(video_id: str) -> tuple[list[dict[str, Any]], str]:
    """Read active chat via YouTube Data API v3 when the video exposes a chat ID.

    YouTube's API does not expose archived replay chat. Completed live replays
    therefore use yt-dlp's live_chat subtitle stream as a fallback.
    """
    if not YOUTUBE_API_KEY:
        return [], "YouTube API key missing"
    try:
        from googleapiclient.discovery import build

        youtube = build(
            "youtube",
            "v3",
            developerKey=YOUTUBE_API_KEY,
            cache_discovery=False,
        )
        response = (
            youtube.videos()
            .list(part="liveStreamingDetails,snippet", id=video_id)
            .execute()
        )
        items = response.get("items", [])
        if not items:
            return [], "Video not returned by YouTube Data API"
        details = items[0].get("liveStreamingDetails", {})
        chat_id = details.get("activeLiveChatId")
        if not chat_id:
            return [], "No active API chat (replay chat fallback used)"

        messages: list[dict[str, Any]] = []
        page_token = None
        start_text = details.get("actualStartTime")
        start_dt = None
        if start_text:
            start_dt = datetime.fromisoformat(start_text.replace("Z", "+00:00"))
        for _ in range(5):
            request = youtube.liveChatMessages().list(
                liveChatId=chat_id,
                part="snippet,authorDetails",
                maxResults=2000,
                pageToken=page_token,
            )
            chat_response = request.execute()
            for item in chat_response.get("items", []):
                snippet = item.get("snippet", {})
                text = str(snippet.get("displayMessage", "")).strip()
                published = snippet.get("publishedAt")
                if not text or not published or not start_dt:
                    continue
                published_dt = datetime.fromisoformat(published.replace("Z", "+00:00"))
                offset = (published_dt - start_dt).total_seconds()
                messages.append({"time": max(0.0, offset), "text": text})
            page_token = chat_response.get("nextPageToken")
            if not page_token:
                break
        return messages, "YouTube Data API live chat"
    except Exception as exc:
        return [], f"YouTube API chat unavailable: {str(exc)[:180]}"


def _pick_active_stream_inputs(info: dict[str, Any]) -> tuple[list[str], str, bool]:
    """Choose direct FFmpeg inputs for an active YouTube HLS/DASH stream."""
    formats = info.get("formats") or []
    combined = [
        f
        for f in formats
        if f.get("url")
        and f.get("vcodec") not in (None, "none")
        and f.get("acodec") not in (None, "none")
        and safe_float(f.get("height"), 0) <= 720
    ]
    headers_source: dict[str, Any] = {}
    urls: list[str] = []
    separate = False
    if combined:
        chosen = max(
            combined,
            key=lambda f: (
                safe_float(f.get("height"), 0),
                1 if "m3u8" in str(f.get("protocol", "")) else 0,
                safe_float(f.get("tbr"), 0),
            ),
        )
        urls = [str(chosen["url"])]
        headers_source = chosen
    else:
        videos = [
            f
            for f in formats
            if f.get("url")
            and f.get("vcodec") not in (None, "none")
            and safe_float(f.get("height"), 0) <= 720
        ]
        audios = [
            f
            for f in formats
            if f.get("url") and f.get("acodec") not in (None, "none")
        ]
        if videos:
            video = max(
                videos,
                key=lambda f: (safe_float(f.get("height"), 0), safe_float(f.get("tbr"), 0)),
            )
            urls.append(str(video["url"]))
            headers_source = video
            if audios and video.get("acodec") in (None, "none"):
                audio = max(audios, key=lambda f: safe_float(f.get("abr"), 0))
                urls.append(str(audio["url"]))
                separate = True
        elif info.get("url"):
            urls = [str(info["url"])]
    if not urls:
        raise RuntimeError("yt-dlp did not expose a recordable active-live stream URL.")
    raw_headers = headers_source.get("http_headers") or info.get("http_headers") or {}
    header_text = "".join(f"{key}: {value}\r\n" for key, value in raw_headers.items())
    return urls, header_text, separate


def poll_active_live_chat(
    video_id: str,
    duration: float,
    start_epoch: float,
    stop_event: threading.Event,
) -> tuple[list[dict[str, Any]], str]:
    """Poll YouTube Data API liveChatMessages while FFmpeg records the stream."""
    if not YOUTUBE_API_KEY:
        return [], "YouTube API key missing; active chat unavailable"
    try:
        from googleapiclient.discovery import build

        youtube = build(
            "youtube", "v3", developerKey=YOUTUBE_API_KEY, cache_discovery=False
        )
        response = (
            youtube.videos()
            .list(part="liveStreamingDetails", id=video_id)
            .execute()
        )
        items = response.get("items", [])
        if not items:
            return [], "Video not returned by YouTube Data API"
        chat_id = (items[0].get("liveStreamingDetails") or {}).get("activeLiveChatId")
        if not chat_id:
            return [], "This broadcast has no active API live chat"

        messages: list[dict[str, Any]] = []
        seen: set[str] = set()
        page_token = None
        while not stop_event.is_set() and time.time() - start_epoch < duration + 5:
            chat_response = (
                youtube.liveChatMessages()
                .list(
                    liveChatId=chat_id,
                    part="snippet",
                    maxResults=2000,
                    pageToken=page_token,
                )
                .execute()
            )
            for item in chat_response.get("items", []):
                message_id = str(item.get("id") or "")
                snippet = item.get("snippet") or {}
                text = str(snippet.get("displayMessage") or "").strip()
                published = snippet.get("publishedAt")
                if not text or not published or message_id in seen:
                    continue
                seen.add(message_id)
                published_dt = datetime.fromisoformat(published.replace("Z", "+00:00"))
                relative = published_dt.timestamp() - start_epoch
                if relative >= -1.0:
                    messages.append({"time": max(0.0, relative), "text": text})
            if chat_response.get("offlineAt"):
                break
            page_token = chat_response.get("nextPageToken")
            wait_seconds = clamp(
                safe_float(chat_response.get("pollingIntervalMillis"), 5000) / 1000.0,
                1.0,
                8.0,
            )
            stop_event.wait(wait_seconds)
        return messages, "YouTube Data API active live chat"
    except Exception as exc:
        return [], f"YouTube API active chat unavailable: {str(exc)[:180]}"


def record_active_live(
    info: dict[str, Any], video_id: str, work_dir: Path
) -> tuple[Path, list[dict[str, Any]], str]:
    """Record a bounded active-live sample while polling its real-time chat."""
    urls, headers, separate = _pick_active_stream_inputs(info)
    output = work_dir / "active_live_sample.mkv"
    command = [FFMPEG, "-y", "-loglevel", "error"]
    for url in urls:
        if headers:
            command += ["-headers", headers]
        command += ["-i", url]
    if separate and len(urls) >= 2:
        command += ["-map", "0:v:0", "-map", "1:a:0"]
    command += [
        "-t",
        str(ACTIVE_SAMPLE_SECONDS),
        "-c",
        "copy",
        str(output),
    ]

    start_epoch = time.time()
    stop_event = threading.Event()
    chat_result: dict[str, Any] = {"messages": [], "status": "Active chat not started"}

    def chat_worker() -> None:
        messages, status = poll_active_live_chat(
            video_id, ACTIVE_SAMPLE_SECONDS, start_epoch, stop_event
        )
        chat_result["messages"] = messages
        chat_result["status"] = status

    thread = threading.Thread(target=chat_worker, daemon=True)
    thread.start()
    try:
        run_command(command, timeout=ACTIVE_SAMPLE_SECONDS + 120)
    finally:
        stop_event.set()
        thread.join(timeout=12)
    if not output.exists() or output.stat().st_size < 100_000:
        raise RuntimeError("FFmpeg could not record the active live stream.")
    return (
        output,
        list(chat_result.get("messages") or []),
        str(chat_result.get("status") or "Active live chat"),
    )


def _normalise_curve(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return values
    low = float(np.percentile(values, 20))
    high = float(np.percentile(values, 95))
    if high - low < 1e-8:
        return np.zeros_like(values)
    return np.clip((values - low) / (high - low), 0, 1.5)


def _window_mean(values: np.ndarray, start: int, length: int) -> float:
    if values.size == 0:
        return 0.0
    cumulative = np.concatenate(([0.0], np.cumsum(values)))
    a = max(0, min(start, values.size))
    b = max(a, min(start + length, values.size))
    if b <= a:
        return 0.0
    return float((cumulative[b] - cumulative[a]) / max(1, length))


def find_viral_moment(
    duration: float,
    energy: np.ndarray,
    chat_messages: list[dict[str, Any]],
) -> dict[str, float]:
    """Match smoothed chat velocity with RMS audio energy in 30–90 s windows."""
    timeline_length = max(1, int(math.ceil(max(duration, 1))))
    chat_curve = np.zeros(timeline_length, dtype=float)
    for message in chat_messages:
        t = safe_float(message.get("time"), -1)
        if 0 <= t < timeline_length:
            text = str(message.get("text", ""))
            chat_curve[int(t)] += 1.0 + min(0.5, len(text) / 240.0)

    # A five-second rolling chat window captures a raid/hype spike, not one message.
    if chat_curve.size:
        kernel = np.ones(5, dtype=float)
        chat_curve = np.convolve(chat_curve, kernel, mode="same")
    energy_curve = np.asarray(energy, dtype=float)
    if energy_curve.size > 2:
        energy_curve = np.convolve(energy_curve, np.ones(3) / 3.0, mode="same")

    chat_norm = _normalise_curve(chat_curve)
    audio_norm = _normalise_curve(energy_curve)

    if duration < MIN_CLIP_SECONDS:
        return {
            "start": 0.0,
            "duration": SAFE_MIN_CUT_SECONDS,
            "score": 0.0,
            "chat_peak": float(np.max(chat_norm) if chat_norm.size else 0),
            "audio_peak": float(np.max(audio_norm) if audio_norm.size else 0),
        }

    best: dict[str, float] | None = None
    for window in (30, 45, 60, 75, 90):
        if window > duration:
            continue
        for start in range(0, max(1, int(duration - window) + 1), 5):
            chat_score = _window_mean(chat_norm, start, window)
            audio_score = _window_mean(audio_norm, start, window)
            agreement = math.sqrt(max(0.0, chat_score) * max(0.0, audio_score))
            score = 0.45 * chat_score + 0.35 * audio_score + 0.20 * agreement
            candidate = {
                "start": float(start),
                "duration": float(window),
                "score": float(score),
                "chat_peak": chat_score,
                "audio_peak": audio_score,
            }
            if best is None or candidate["score"] > best["score"]:
                best = candidate

    if best is None:
        best = {
            "start": 0.0,
            "duration": min(MAX_CLIP_SECONDS, max(MIN_CLIP_SECONDS, duration)),
            "score": 0.0,
            "chat_peak": 0.0,
            "audio_peak": 0.0,
        }
    best["duration"] = min(
        MAX_CLIP_SECONDS,
        max(SAFE_MIN_CUT_SECONDS, safe_float(best["duration"], SAFE_MIN_CUT_SECONDS)),
    )
    best["start"] = min(best["start"], max(0.0, duration - best["duration"]))
    return best


def cut_clip(source: Path, start: float, duration: float, output: Path, source_duration: float) -> None:
    """Cut and always deliver a file between 30 and 90 seconds."""
    duration = min(MAX_CLIP_SECONDS, max(SAFE_MIN_CUT_SECONDS, float(duration)))
    needs_padding = source_duration < start + duration
    command = [FFMPEG, "-y", "-ss", f"{max(0, start):.3f}", "-i", str(source)]
    if needs_padding:
        pad_for = max(0.0, start + duration - source_duration) + 0.5
        command += [
            "-vf",
            f"tpad=stop_mode=clone:stop_duration={pad_for:.3f}",
            "-af",
            f"apad=whole_dur={duration:.3f}",
        ]
    command += [
        "-t",
        f"{duration:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(output),
    ]
    run_command(command)


def slice_transcript(
    segments: list[dict[str, Any]], start: float, duration: float
) -> list[dict[str, Any]]:
    end = start + duration
    clipped = []
    for segment in segments:
        seg_start = safe_float(segment.get("start"))
        seg_end = safe_float(segment.get("end"))
        overlap_start = max(start, seg_start)
        overlap_end = min(end, seg_end)
        if overlap_end > overlap_start:
            clipped.append(
                {
                    "start": overlap_start - start,
                    "end": overlap_end - start,
                    "text": str(segment.get("text", "")).strip(),
                }
            )
    return clipped


# ---------------------------------------------------------------------------
# Face tracking, crop math, captions, and compositing
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def get_face_detector():
    import mediapipe as mp

    return mp.solutions.face_detection.FaceDetection(
        model_selection=1,
        min_detection_confidence=0.45,
    )


def detect_faces(rgb: np.ndarray) -> list[dict[str, float]]:
    """Return normalized face boxes; OpenCV is a graceful server fallback."""
    detections: list[dict[str, float]] = []
    try:
        result = get_face_detector().process(np.ascontiguousarray(rgb))
        for detection in result.detections or []:
            box = detection.location_data.relative_bounding_box
            score = float(detection.score[0]) if detection.score else 0.5
            detections.append(
                {
                    "x": clamp(float(box.xmin), 0, 1),
                    "y": clamp(float(box.ymin), 0, 1),
                    "w": clamp(float(box.width), 0.01, 1),
                    "h": clamp(float(box.height), 0.01, 1),
                    "score": score,
                }
            )
    except Exception:
        try:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            found = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
            h, w = gray.shape
            for x, y, fw, fh in found:
                detections.append(
                    {
                        "x": float(x / w),
                        "y": float(y / h),
                        "w": float(fw / w),
                        "h": float(fh / h),
                        "score": 0.5,
                    }
                )
        except Exception:
            pass
    return sorted(detections, key=lambda d: d["w"] * d["h"] * d["score"], reverse=True)


def primary_face(rgb: np.ndarray) -> dict[str, float] | None:
    faces = detect_faces(rgb)
    return faces[0] if faces else None


def face_center(rgb: np.ndarray) -> tuple[float, float, dict[str, float] | None]:
    face = primary_face(rgb)
    if not face:
        return 0.5, 0.42, None
    return (
        clamp(face["x"] + face["w"] / 2, 0, 1),
        clamp(face["y"] + face["h"] / 2, 0, 1),
        face,
    )


@st.cache_data(show_spinner=False)
def track_faces(path: str, signature: str, sample_every: float = 1.0) -> dict[str, list[float]]:
    """Sample MediaPipe face centers and interpolate them during rendering."""
    del signature  # cache-busting argument
    info = probe_video(path)
    duration = info["duration"]
    times = np.arange(0, max(0.1, duration), sample_every, dtype=float)
    xs: list[float] = []
    ys: list[float] = []
    valid_x: list[float] = []
    valid_y: list[float] = []
    cap = cv2.VideoCapture(path)
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
        ok, bgr = cap.read()
        if not ok:
            xs.append(np.nan)
            ys.append(np.nan)
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x, y, face = face_center(rgb)
        xs.append(x if face else np.nan)
        ys.append(y if face else np.nan)
        if face:
            valid_x.append(x)
            valid_y.append(y)
    cap.release()

    fallback_x = float(np.median(valid_x)) if valid_x else 0.5
    fallback_y = float(np.median(valid_y)) if valid_y else 0.42
    x_arr = np.asarray(xs, dtype=float)
    y_arr = np.asarray(ys, dtype=float)
    if np.all(np.isnan(x_arr)):
        x_arr = np.full_like(times, fallback_x)
    else:
        good = ~np.isnan(x_arr)
        x_arr = np.interp(times, times[good], x_arr[good])
    if np.all(np.isnan(y_arr)):
        y_arr = np.full_like(times, fallback_y)
    else:
        good = ~np.isnan(y_arr)
        y_arr = np.interp(times, times[good], y_arr[good])
    if len(times) >= 3:
        kernel = np.array([0.25, 0.5, 0.25])
        x_arr = np.convolve(np.pad(x_arr, 1, mode="edge"), kernel, mode="valid")
        y_arr = np.convolve(np.pad(y_arr, 1, mode="edge"), kernel, mode="valid")
    return {
        "times": times.astype(float).tolist(),
        "x": np.clip(x_arr, 0, 1).astype(float).tolist(),
        "y": np.clip(y_arr, 0, 1).astype(float).tolist(),
    }


def tracked_center(tracking: dict[str, list[float]] | None, t: float) -> tuple[float, float]:
    if not tracking or not tracking.get("times"):
        return 0.5, 0.42
    times = np.asarray(tracking["times"])
    x = float(np.interp(t, times, np.asarray(tracking["x"])))
    y = float(np.interp(t, times, np.asarray(tracking["y"])))
    return x, y


def crop_box(
    width: int,
    height: int,
    center_x: float = 0.5,
    center_y: float = 0.5,
    aspect: float = 9 / 16,
) -> tuple[int, int, int, int]:
    if width / max(1, height) > aspect:
        crop_h = height
        crop_w = int(round(height * aspect))
    else:
        crop_w = width
        crop_h = int(round(width / aspect))
    crop_w = min(width, max(2, crop_w))
    crop_h = min(height, max(2, crop_h))
    x = int(round(center_x * width - crop_w / 2))
    y = int(round(center_y * height - crop_h / 2))
    x = int(clamp(x, 0, width - crop_w))
    y = int(clamp(y, 0, height - crop_h))
    return x, y, crop_w, crop_h


@st.cache_resource(show_spinner=False)
def load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def build_caption_chunks(
    segments: list[dict[str, Any]], style: str
) -> list[dict[str, Any]]:
    words_per_chunk = 3 if style == "Hormozi Big Yellow" else 6
    chunks: list[dict[str, Any]] = []
    for segment in segments:
        text = str(segment.get("text", "")).strip()
        words = text.split()
        if not words:
            continue
        groups = [
            " ".join(words[i : i + words_per_chunk])
            for i in range(0, len(words), words_per_chunk)
        ]
        start = safe_float(segment.get("start"))
        end = max(start + 0.2, safe_float(segment.get("end"), start + 0.2))
        weights = [max(1, len(group)) for group in groups]
        total = sum(weights)
        cursor = start
        for index, (group, weight) in enumerate(zip(groups, weights)):
            group_end = end if index == len(groups) - 1 else cursor + (end - start) * weight / total
            chunks.append({"start": cursor, "end": group_end, "text": group})
            cursor = group_end
    return chunks


def active_caption(chunks: list[dict[str, Any]], t: float) -> str:
    for chunk in chunks:
        if safe_float(chunk["start"]) <= t < safe_float(chunk["end"]):
            return str(chunk["text"])
    return ""


def _wrapped_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
    stroke_width: int,
) -> list[str]:
    lines: list[str] = []
    for paragraph in text.splitlines() or [text]:
        words = paragraph.split()
        current = ""
        for word in words:
            trial = f"{current} {word}".strip()
            box = draw.textbbox((0, 0), trial, font=font, stroke_width=stroke_width)
            if current and box[2] - box[0] > max_width:
                lines.append(current)
                current = word
            else:
                current = trial
        if current:
            lines.append(current)
    return lines[:3]


def draw_caption(image: Image.Image, text: str, style: str) -> Image.Image:
    if not text:
        return image
    base = image.convert("RGBA")
    width, height = base.size
    settings = {
        "Hormozi Big Yellow": {"size": 72, "fill": "#FFE500", "stroke": 4, "y": 0.69},
        "MrBeast White with Black Stroke": {"size": 66, "fill": "#FFFFFF", "stroke": 8, "y": 0.73},
        "Neon Glow": {"size": 62, "fill": "#ECFEFF", "stroke": 2, "y": 0.73},
        "Simple White": {"size": 46, "fill": "#FFFFFF", "stroke": 2, "y": 0.78},
    }[style]
    display_text = text.upper() if style == "Hormozi Big Yellow" else text
    font = load_font(settings["size"], bold=True)
    scratch = ImageDraw.Draw(base)
    lines = _wrapped_lines(
        scratch,
        display_text,
        font,
        int(width * 0.88),
        int(settings["stroke"]),
    )
    if not lines:
        return base.convert("RGB")
    line_text = "\n".join(lines)
    spacing = int(settings["size"] * 0.18)
    box = scratch.multiline_textbbox(
        (0, 0),
        line_text,
        font=font,
        spacing=spacing,
        align="center",
        stroke_width=int(settings["stroke"]),
    )
    text_w, text_h = box[2] - box[0], box[3] - box[1]
    x = (width - text_w) / 2
    y = height * settings["y"] - text_h / 2

    if style == "Neon Glow":
        for blur, stroke in ((18, 10), (10, 6), (5, 3)):
            glow = Image.new("RGBA", base.size, (0, 0, 0, 0))
            glow_draw = ImageDraw.Draw(glow)
            glow_draw.multiline_text(
                (x, y),
                line_text,
                font=font,
                fill=(55, 235, 255, 150),
                stroke_width=stroke,
                stroke_fill=(80, 80, 255, 180),
                spacing=spacing,
                align="center",
            )
            base = Image.alpha_composite(base, glow.filter(ImageFilter.GaussianBlur(blur)))
    draw = ImageDraw.Draw(base)
    shadow = 3 if style != "Simple White" else 2
    draw.multiline_text(
        (x + 2, y + shadow),
        line_text,
        font=font,
        fill=(0, 0, 0, 150),
        stroke_width=int(settings["stroke"]),
        stroke_fill=(0, 0, 0, 180),
        spacing=spacing,
        align="center",
    )
    draw.multiline_text(
        (x, y),
        line_text,
        font=font,
        fill=settings["fill"],
        stroke_width=int(settings["stroke"]),
        stroke_fill="#050505",
        spacing=spacing,
        align="center",
    )
    return base.convert("RGB")


def default_face_source_box(rgb: np.ndarray) -> tuple[float, float, float]:
    """Normalized square face-cam source box: center x, center y, side."""
    h, w = rgb.shape[:2]
    face = primary_face(rgb)
    if not face:
        side = 0.34 * min(w, h) / max(w, h)
        return 0.5, 0.38, max(0.12, side)
    cx = face["x"] + face["w"] / 2
    cy = face["y"] + face["h"] / 2
    side_px = max(face["w"] * w, face["h"] * h) * 2.15
    side_px = clamp(side_px, min(w, h) * 0.15, min(w, h) * 0.85)
    return cx, cy, side_px / max(w, h)


def paste_face_overlay(
    output: Image.Image,
    source_rgb: np.ndarray,
    source_box: tuple[float, float, float] | None,
    x_norm: float,
    y_norm: float,
    diameter_norm: float,
) -> Image.Image:
    if source_box is None:
        source_box = default_face_source_box(source_rgb)
    h, w = source_rgb.shape[:2]
    cx, cy, side_norm = source_box
    side = max(12, int(side_norm * max(w, h)))
    left = int(cx * w - side / 2)
    top = int(cy * h - side / 2)
    left = int(clamp(left, 0, max(0, w - side)))
    top = int(clamp(top, 0, max(0, h - side)))
    crop = source_rgb[top : top + side, left : left + side]
    if crop.size == 0:
        return output

    diameter = int(clamp(diameter_norm, 0.12, 0.65) * output.width)
    face_image = Image.fromarray(crop).resize((diameter, diameter), Image.Resampling.LANCZOS)
    scale = 4
    mask = Image.new("L", (diameter * scale, diameter * scale), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, diameter * scale - 1, diameter * scale - 1), fill=255)
    mask = mask.resize((diameter, diameter), Image.Resampling.LANCZOS)
    center_x = int(x_norm * output.width)
    center_y = int(y_norm * output.height)
    px = int(clamp(center_x - diameter / 2, 0, output.width - diameter))
    py = int(clamp(center_y - diameter / 2, 0, output.height - diameter))

    result = output.convert("RGBA")
    border = Image.new("RGBA", result.size, (0, 0, 0, 0))
    border_draw = ImageDraw.Draw(border)
    border_draw.ellipse(
        (px - 5, py - 5, px + diameter + 5, py + diameter + 5),
        fill=(139, 92, 246, 255),
    )
    result = Image.alpha_composite(result, border)
    result.paste(face_image.convert("RGBA"), (px, py), mask)
    return result.convert("RGB")


def compose_vertical_frame(
    source_rgb: np.ndarray,
    t: float,
    *,
    mode: str,
    caption_style: str,
    caption_chunks: list[dict[str, Any]],
    crop_x: float = 0.5,
    crop_y: float = 0.5,
    tracking: dict[str, list[float]] | None = None,
    face_enabled: bool = False,
    face_x: float = 0.78,
    face_y: float = 0.20,
    face_size: float = 0.28,
    face_source_box: tuple[float, float, float] | None = None,
) -> Image.Image:
    source = Image.fromarray(source_rgb)
    width, height = source.size
    if mode == "Blur Background":
        background = ImageOps.fit(
            source,
            (OUTPUT_WIDTH, OUTPUT_HEIGHT),
            method=Image.Resampling.LANCZOS,
        ).filter(ImageFilter.GaussianBlur(34))
        background = Image.eval(background, lambda p: int(p * 0.58))
        foreground = ImageOps.contain(
            source,
            (OUTPUT_WIDTH, OUTPUT_HEIGHT),
            method=Image.Resampling.LANCZOS,
        )
        output = background.convert("RGBA")
        px = (OUTPUT_WIDTH - foreground.width) // 2
        py = (OUTPUT_HEIGHT - foreground.height) // 2
        output.paste(foreground, (px, py))
        output = output.convert("RGB")
    else:
        if mode == "Auto Face-Track":
            if tracking:
                center_x, center_y = tracked_center(tracking, t)
            else:
                center_x, center_y, _ = face_center(source_rgb)
        else:
            center_x, center_y = crop_x, crop_y
        x, y, crop_w, crop_h = crop_box(width, height, center_x, center_y)
        output = source.crop((x, y, x + crop_w, y + crop_h)).resize(
            (OUTPUT_WIDTH, OUTPUT_HEIGHT), Image.Resampling.LANCZOS
        )

    if face_enabled:
        output = paste_face_overlay(
            output,
            source_rgb,
            face_source_box,
            face_x,
            face_y,
            face_size,
        )
    caption = active_caption(caption_chunks, t)
    if caption:
        output = draw_caption(output, caption, caption_style)
    return output


def current_render_signature() -> str:
    payload = {
        "clip": file_signature(st.session_state.clip_path),
        "mode": st.session_state.reframe_mode,
        "crop_x": st.session_state.crop_center_x,
        "crop_y": st.session_state.crop_center_y,
        "face": st.session_state.face_overlay,
        "face_x": st.session_state.face_x,
        "face_y": st.session_state.face_y,
        "face_size": st.session_state.face_size,
        "face_box": st.session_state.face_source_box,
        "captions": st.session_state.caption_style,
        "segments": st.session_state.clip_segments,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def render_final_video() -> Path:
    """Render the vertical master with MoviePy; FFmpeg handles encoding."""
    try:
        from moviepy import VideoClip, VideoFileClip
    except ImportError:
        from moviepy.editor import VideoClip, VideoFileClip

    clip_path = st.session_state.clip_path
    if not clip_path:
        raise RuntimeError("Create a clip first.")
    work_dir = Path(st.session_state.work_dir)
    output_path = work_dir / "final_vertical.mp4"
    mode = st.session_state.reframe_mode
    tracking = None
    if mode == "Auto Face-Track":
        tracking = track_faces(clip_path, file_signature(clip_path))

    chunks = build_caption_chunks(
        st.session_state.clip_segments, st.session_state.caption_style
    )
    face_box = st.session_state.face_source_box
    if st.session_state.face_overlay and face_box is None:
        midpoint = read_video_frame(clip_path, safe_float(st.session_state.clip_duration) / 2)
        face_box = default_face_source_box(midpoint)
        st.session_state.face_source_box = face_box

    clip = VideoFileClip(str(clip_path))
    duration = float(clip.duration or 0)
    if duration < MIN_CLIP_SECONDS:
        clip.close()
        raise RuntimeError(
            f"The cut is only {duration:.2f}s. The app requires at least 30 seconds."
        )
    duration = min(duration, MAX_CLIP_SECONDS)
    fps = min(30.0, max(1.0, float(clip.fps or 30.0)))

    def make_frame(t: float) -> np.ndarray:
        source_frame = clip.get_frame(min(max(0, t), max(0, duration - 1 / fps)))
        image = compose_vertical_frame(
            source_frame,
            t,
            mode=mode,
            caption_style=st.session_state.caption_style,
            caption_chunks=chunks,
            crop_x=st.session_state.crop_center_x,
            crop_y=st.session_state.crop_center_y,
            tracking=tracking,
            face_enabled=st.session_state.face_overlay,
            face_x=st.session_state.face_x,
            face_y=st.session_state.face_y,
            face_size=st.session_state.face_size,
            face_source_box=face_box,
        )
        return np.asarray(image)

    rendered = VideoClip(frame_function=make_frame, duration=duration)
    if clip.audio is not None:
        if hasattr(rendered, "with_audio"):
            rendered = rendered.with_audio(clip.audio.subclipped(0, duration) if hasattr(clip.audio, "subclipped") else clip.audio)
        else:
            audio = clip.audio.subclip(0, duration) if hasattr(clip.audio, "subclip") else clip.audio
            rendered = rendered.set_audio(audio)
    try:
        rendered.write_videofile(
            str(output_path),
            fps=fps,
            codec="libx264",
            audio_codec="aac",
            preset="veryfast",
            ffmpeg_params=["-crf", "20", "-movflags", "+faststart"],
            temp_audiofile=str(work_dir / "final_temp_audio.m4a"),
            remove_temp=True,
            threads=max(1, min(4, os.cpu_count() or 1)),
            logger=None,
        )
    finally:
        rendered.close()
        clip.close()
    return output_path


# ---------------------------------------------------------------------------
# Gemini metadata
# ---------------------------------------------------------------------------


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def generate_metadata(transcript: str) -> dict[str, str]:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is missing from Streamlit secrets.")
    if not transcript.strip():
        raise RuntimeError("No transcript is available for this clip.")
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel("gemini-1.5-flash")
    prompt = f"""
You are a YouTube Shorts packaging expert. Use only facts present in the transcript.
Return one valid JSON object with exactly these keys:
- title: string, maximum 90 characters, curiosity-driven but not misleading
- description: string, 2 or 3 short sentences, with a natural call to action
- hashtags: array of 4 to 6 strings, each beginning with # and without spaces

Transcript:
{transcript[:14000]}
"""
    response = model.generate_content(
        prompt,
        generation_config={
            "temperature": 0.8,
            "response_mime_type": "application/json",
        },
    )
    data = parse_json_object(response.text)
    hashtags = data.get("hashtags", [])
    if isinstance(hashtags, str):
        hashtags = hashtags.split()
    clean_tags = []
    for tag in hashtags if isinstance(hashtags, list) else []:
        tag = re.sub(r"\s+", "", str(tag))
        if not tag:
            continue
        clean_tags.append(tag if tag.startswith("#") else f"#{tag}")
    return {
        "title": str(data.get("title", "")).strip()[:100],
        "description": str(data.get("description", "")).strip()[:5000],
        "hashtags": " ".join(clean_tags[:6]),
    }


# ---------------------------------------------------------------------------
# YouTube OAuth2 upload and Supabase records
# ---------------------------------------------------------------------------


def oauth_redirect_uri() -> str:
    explicit = os.environ.get("APP_BASE_URL")
    if explicit:
        return explicit.rstrip("/")
    space_host = os.environ.get("SPACE_HOST")
    if space_host:
        host = space_host.removeprefix("https://").removeprefix("http://").rstrip("/")
        return f"https://{host}"
    return "http://localhost:8501"


OAUTH_STORE = Path(tempfile.gettempdir()) / "viral_clipper_oauth"
PERSIST_KEYS = [
    "work_dir",
    "source_path",
    "source_url",
    "video_id",
    "source_title",
    "clip_path",
    "analysis_id",
    "clip_start",
    "clip_duration",
    "viral_score",
    "chat_peak",
    "audio_peak",
    "chat_source",
    "chat_message_count",
    "transcript_segments",
    "clip_segments",
    "transcript_text",
    "reframe_mode",
    "crop_center_x",
    "crop_center_y",
    "face_overlay",
    "face_x",
    "face_y",
    "face_size",
    "face_source_box",
    "caption_style",
    "final_path",
    "render_signature",
    "meta_title",
    "meta_description",
    "meta_hashtags",
]


def build_oauth_flow(state: str | None = None):
    from google_auth_oauthlib.flow import Flow

    if not (YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET):
        raise RuntimeError("YouTube OAuth client secrets are missing.")
    redirect_uri = oauth_redirect_uri()
    client_config = {
        "web": {
            "client_id": YOUTUBE_CLIENT_ID,
            "client_secret": YOUTUBE_CLIENT_SECRET,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": [redirect_uri],
        }
    }
    return Flow.from_client_config(
        client_config,
        scopes=OAUTH_SCOPES,
        state=state,
        redirect_uri=redirect_uri,
    )


def credentials_to_dict(credentials) -> dict[str, Any]:
    return {
        "token": credentials.token,
        "refresh_token": credentials.refresh_token,
        "token_uri": credentials.token_uri,
        "client_id": credentials.client_id,
        "client_secret": credentials.client_secret,
        "scopes": list(credentials.scopes or OAUTH_SCOPES),
    }


def handle_oauth_callback() -> None:
    """Finish OAuth after Google redirects back to the Space."""
    try:
        code = st.query_params.get("code")
        state = st.query_params.get("state")
    except Exception:
        return
    if not code or not state:
        return
    if not re.fullmatch(r"[A-Za-z0-9_-]{8,256}", str(state)):
        st.error("Invalid OAuth state. Start the YouTube connection again.")
        return
    state_file = OAUTH_STORE / f"{state}.json"
    if not state_file.exists():
        st.error("OAuth state expired or is invalid. Start the YouTube connection again.")
        return
    try:
        saved = json.loads(state_file.read_text(encoding="utf-8"))
        if oauth_redirect_uri().startswith("http://localhost"):
            os.environ["OAUTHLIB_INSECURE_TRANSPORT"] = "1"
        flow = build_oauth_flow(state=state)
        flow.fetch_token(code=str(code))
        st.session_state.youtube_credentials = credentials_to_dict(flow.credentials)
        for key, value in (saved.get("session") or {}).items():
            if key in PERSIST_KEYS:
                st.session_state[key] = value
        state_file.unlink(missing_ok=True)
        try:
            st.query_params.clear()
        except Exception:
            pass
        st.success("YouTube connected. Your clip and editor settings were restored.")
    except Exception as exc:
        st.error(f"YouTube OAuth failed: {exc}")


def begin_youtube_oauth() -> str:
    if not (YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET):
        raise RuntimeError("Add YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET to secrets.")
    OAUTH_STORE.mkdir(parents=True, exist_ok=True)
    # Remove stale state files after one day.
    for old in OAUTH_STORE.glob("*.json"):
        if time.time() - old.stat().st_mtime > 86400:
            old.unlink(missing_ok=True)
    flow = build_oauth_flow()
    auth_url, state = flow.authorization_url(
        access_type="offline",
        include_granted_scopes="true",
        prompt="consent",
    )
    snapshot = {key: st.session_state.get(key) for key in PERSIST_KEYS}
    (OAUTH_STORE / f"{state}.json").write_text(
        json.dumps({"created_at": time.time(), "session": snapshot}, default=str),
        encoding="utf-8",
    )
    return auth_url


def youtube_service():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    info = st.session_state.youtube_credentials
    if not info:
        raise RuntimeError("Connect YouTube first.")
    credentials = Credentials(
        token=info.get("token"),
        refresh_token=info.get("refresh_token"),
        token_uri=info.get("token_uri") or "https://oauth2.googleapis.com/token",
        client_id=info.get("client_id") or YOUTUBE_CLIENT_ID,
        client_secret=info.get("client_secret") or YOUTUBE_CLIENT_SECRET,
        scopes=info.get("scopes") or OAUTH_SCOPES,
    )
    if credentials.expired and credentials.refresh_token:
        credentials.refresh(Request())
        st.session_state.youtube_credentials = credentials_to_dict(credentials)
    return build("youtube", "v3", credentials=credentials, cache_discovery=False)


def upload_to_youtube(
    video_path: Path,
    title: str,
    description: str,
    hashtags: str,
    privacy: str,
    progress_bar,
) -> dict[str, str]:
    from googleapiclient.http import MediaFileUpload

    youtube = youtube_service()
    tags = [tag.lstrip("#") for tag in hashtags.split() if tag.strip()]
    body = {
        "snippet": {
            "title": title[:100],
            "description": description[:5000],
            "tags": tags[:15],
            "categoryId": "22",
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(
        str(video_path),
        mimetype="video/mp4",
        chunksize=8 * 1024 * 1024,
        resumable=True,
    )
    request = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media,
        notifySubscribers=False,
    )
    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            progress_bar.progress(min(1.0, float(status.progress())))
    progress_bar.progress(1.0)
    video_id = str(response["id"])
    return {
        "video_id": video_id,
        "youtube_url": f"https://www.youtube.com/watch?v={video_id}",
    }


def save_upload_record(record: dict[str, Any]) -> None:
    if supabase is None:
        raise RuntimeError("Supabase is not configured.")
    supabase.table(UPLOADS_TABLE).insert(record).execute()


def fetch_uploads() -> list[dict[str, Any]]:
    if supabase is None:
        return []
    response = (
        supabase.table(UPLOADS_TABLE)
        .select("*")
        .order("created_at", desc=True)
        .limit(50)
        .execute()
    )
    return list(response.data or [])


# ---------------------------------------------------------------------------
# OAuth callback must run before rendering the tabs.
# ---------------------------------------------------------------------------

handle_oauth_callback()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## 🎬 Clipper setup")
    whisper_model = st.selectbox(
        "Whisper model",
        ["tiny", "base", "small"],
        index=1,
        help="tiny is fastest; small is more accurate but slower on CPU.",
    )
    st.caption("Completed replays are analyzed in full. Active broadcasts are sampled for 3 minutes.")
    with st.expander("Secrets status", expanded=False):
        secret_values = {
            "GEMINI_API_KEY": GEMINI_API_KEY,
            "SUPABASE_URL": SUPABASE_URL,
            "SUPABASE_KEY": SUPABASE_KEY,
            "YOUTUBE_API_KEY": YOUTUBE_API_KEY,
            "YOUTUBE_CLIENT_ID": YOUTUBE_CLIENT_ID,
            "YOUTUBE_CLIENT_SECRET": YOUTUBE_CLIENT_SECRET,
        }
        for name, value in secret_values.items():
            st.write(("✅ " if value else "⚠️ ") + name)
        if SUPABASE_INIT_ERROR:
            st.error(SUPABASE_INIT_ERROR)
    with st.expander("OAuth redirect URI", expanded=False):
        st.code(oauth_redirect_uri())
        st.caption("Add this exact URI to the OAuth Web client in Google Cloud Console.")
    with st.expander("Supabase table SQL", expanded=False):
        st.code(
            """create table if not exists public.uploads (
  id bigint generated by default as identity primary key,
  created_at timestamptz not null default now(),
  video_id text not null,
  youtube_url text,
  title text,
  description text,
  hashtags text,
  duration_seconds double precision,
  viral_score double precision,
  clip_start double precision,
  source_url text,
  transcript text
);

-- Add policies appropriate for your app. For a private prototype:
alter table public.uploads enable row level security;
create policy "anon read uploads" on public.uploads
  for select to anon using (true);
create policy "anon insert uploads" on public.uploads
  for insert to anon with check (true);""",
            language="sql",
        )
    st.caption("Only upload videos you own or have permission to publish.")


st.markdown(
    """
    <div class="hero">
      <h1><span class="gradient-text">Viral Live Clipper</span> 🎬</h1>
      <p>Find the hype moment. Reframe it. Caption it. Publish it.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_link, tab_studio, tab_publish = st.tabs(
    ["1 · Paste Link", "2 · Studio Editor", "3 · Preview & Upload"]
)


# ---------------------------------------------------------------------------
# Tab 1 — Paste Link
# ---------------------------------------------------------------------------

with tab_link:
    st.markdown("### Paste a YouTube LIVE URL")
    st.markdown(
        '<p class="muted">The detector combines a five-second live-chat velocity spike '
        "with RMS audio energy. Every exported clip is 30–90 seconds.</p>",
        unsafe_allow_html=True,
    )
    url = st.text_input(
        "YouTube LIVE URL",
        placeholder="https://www.youtube.com/watch?v=... or https://youtube.com/live/...",
        label_visibility="collapsed",
    )
    analyze = st.button("Analyze & Cut", type="primary", width="stretch")

    if analyze:
        video_id = extract_video_id(url)
        if not video_id:
            st.error("Enter a valid YouTube watch, youtu.be, Shorts, or /live/ URL.")
        else:
            work_dir = Path(tempfile.gettempdir()) / "viral_clipper_runs" / uuid.uuid4().hex
            work_dir.mkdir(parents=True, exist_ok=True)
            try:
                with st.status("Analyzing stream…", expanded=True) as status:
                    st.write("⬇️ Reading YouTube stream with yt-dlp…")
                    source, source_title, replay_chat_files, stream_info = (
                        download_live_replay(url, work_dir)
                    )
                    if source is None:
                        st.write(
                            "🔴 Active broadcast detected — recording a 3-minute "
                            "sample while polling YouTube Data API live chat…"
                        )
                        source, api_messages, chat_source = record_active_live(
                            stream_info, video_id, work_dir
                        )
                        replay_messages = []
                    else:
                        st.write("💬 Reading archived chat and measuring audio energy…")
                        api_messages, api_status = fetch_youtube_api_chat(video_id)
                        replay_messages = parse_replay_chat(replay_chat_files)
                        if api_messages and replay_messages:
                            chat_source = "YouTube Data API + replay chat"
                        elif api_messages:
                            chat_source = "YouTube Data API"
                        elif replay_messages:
                            chat_source = "yt-dlp archived live chat"
                        else:
                            chat_source = api_status

                    source_info = probe_video(source)
                    if source_info["duration"] <= 0:
                        raise RuntimeError("The downloaded video has no readable duration.")

                    st.write("🎙️ Transcribing with openai-whisper…")
                    audio_path = extract_audio(source, work_dir)
                    segments = transcribe_audio(audio_path, whisper_model)
                    transcript_text = " ".join(s["text"] for s in segments).strip()

                    all_messages = api_messages + replay_messages
                    unique_messages = {
                        (round(safe_float(m.get("time")), 2), str(m.get("text", ""))): m
                        for m in all_messages
                    }
                    chat_messages = sorted(
                        unique_messages.values(), key=lambda m: safe_float(m.get("time"))
                    )
                    energy = audio_energy_by_second(audio_path)
                    moment = find_viral_moment(
                        source_info["duration"], energy, chat_messages
                    )

                    st.write(
                        f"✂️ Cutting {moment['duration']:.2f}s at "
                        f"{format_time(moment['start'])}…"
                    )
                    clip_path = work_dir / "viral_cut.mp4"
                    cut_clip(
                        source,
                        moment["start"],
                        moment["duration"],
                        clip_path,
                        source_info["duration"],
                    )
                    clip_info = probe_video(clip_path)
                    if clip_info["duration"] < MIN_CLIP_SECONDS:
                        raise RuntimeError(
                            f"FFmpeg produced {clip_info['duration']:.2f}s; refusing a sub-30s clip."
                        )

                    clip_segments = slice_transcript(
                        segments, moment["start"], moment["duration"]
                    )
                    analysis_id = uuid.uuid4().hex
                    apply_state(
                        {
                            "work_dir": str(work_dir),
                            "source_path": str(source),
                            "source_url": url,
                            "video_id": video_id,
                            "source_title": source_title,
                            "clip_path": str(clip_path),
                            "analysis_id": analysis_id,
                            "clip_start": moment["start"],
                            "clip_duration": clip_info["duration"],
                            "viral_score": moment["score"],
                            "chat_peak": moment["chat_peak"],
                            "audio_peak": moment["audio_peak"],
                            "chat_source": chat_source,
                            "chat_message_count": len(chat_messages),
                            "transcript_segments": segments,
                            "clip_segments": clip_segments,
                            "transcript_text": transcript_text,
                            "preview_time": 0.0,
                            "final_path": None,
                            "render_signature": "",
                            "face_source_box": None,
                            "metadata_for": "",
                            "meta_title": "",
                            "meta_description": "",
                            "meta_hashtags": "",
                            "last_upload": None,
                        }
                    )
                    status.update(label="Viral clip ready", state="complete", expanded=False)
                st.success(
                    f"Cut {st.session_state.clip_duration:.2f}s from "
                    f"{format_time(moment['start'])}. Open **Studio Editor** next."
                )
            except Exception as exc:
                st.error(str(exc))

    if st.session_state.clip_path and Path(st.session_state.clip_path).exists():
        st.markdown("#### Selected moment")
        metric_cols = st.columns(5)
        metric_cols[0].metric("Clip length", f"{st.session_state.clip_duration:.2f}s")
        metric_cols[1].metric("Starts at", format_time(st.session_state.clip_start))
        metric_cols[2].metric("Viral score", f"{st.session_state.viral_score:.3f}")
        metric_cols[3].metric("Chat messages", f"{st.session_state.chat_message_count:,}")
        metric_cols[4].metric("Chat source", "Replay" if "replay" in st.session_state.chat_source.lower() else "API")
        st.video(st.session_state.clip_path)
        with st.expander("Transcript and detection details"):
            st.caption(st.session_state.chat_source)
            st.write(
                " ".join(s["text"] for s in st.session_state.clip_segments)
                or "No speech was transcribed in this window."
            )
            st.json(
                {
                    "chat_activity_score": round(st.session_state.chat_peak, 4),
                    "audio_energy_score": round(st.session_state.audio_peak, 4),
                    "minimum_duration_enforced": MIN_CLIP_SECONDS,
                    "maximum_duration_enforced": MAX_CLIP_SECONDS,
                }
            )


# ---------------------------------------------------------------------------
# Tab 2 — Studio Editor
# ---------------------------------------------------------------------------

with tab_studio:
    if not st.session_state.clip_path or not Path(st.session_state.clip_path).exists():
        st.info("Paste a YouTube LIVE URL in **Paste Link** and select **Analyze & Cut** first.")
    else:
        clip_path = st.session_state.clip_path
        clip_info = probe_video(clip_path)
        clip_duration = min(MAX_CLIP_SECONDS, max(MIN_CLIP_SECONDS, clip_info["duration"]))
        st.session_state.clip_duration = clip_info["duration"]
        st.markdown("### Studio Editor")
        st.markdown(
            f'<span class="pill">9:16 · 720×1280</span>'
            f'<span class="pill">{clip_info["duration"]:.2f} seconds</span>'
            f'<span class="pill">{st.session_state.caption_style}</span>',
            unsafe_allow_html=True,
        )

        controls, preview_column = st.columns([1.05, 1], gap="large")
        with controls:
            st.markdown("#### Reframe")
            mode = st.radio(
                "Reframe mode",
                REFRAME_MODES,
                index=REFRAME_MODES.index(st.session_state.reframe_mode)
                if st.session_state.reframe_mode in REFRAME_MODES
                else 0,
                horizontal=True,
                label_visibility="collapsed",
            )
            st.session_state.reframe_mode = mode
            if mode == "Auto Face-Track":
                st.caption("MediaPipe samples the speaker and smoothly follows their face.")
            elif mode == "Blur Background":
                st.caption("The complete 16:9 image stays visible over a blurred vertical fill.")
            else:
                st.caption("Drag the purple 9:16 window over the original frame.")

            st.markdown("#### Streamer face-cam")
            face_enabled = st.toggle(
                "Add circular face overlay",
                value=bool(st.session_state.face_overlay),
                help="ON adds the draggable circle. OFF removes it from the final render.",
            )
            st.session_state.face_overlay = face_enabled
            if face_enabled:
                st.session_state.face_size = st.slider(
                    "Circle size",
                    min_value=0.15,
                    max_value=0.55,
                    value=float(st.session_state.face_size),
                    step=0.01,
                    format="%.2f",
                )
                st.caption("Drag the FACE circle in the vertical preview to reposition it.")
                if st.button("Re-detect face source"):
                    frame = read_video_frame(
                        clip_path, min(st.session_state.preview_time, clip_duration)
                    )
                    st.session_state.face_source_box = default_face_source_box(frame)
                    st.rerun()

            st.markdown("#### Captions")
            st.session_state.caption_style = st.selectbox(
                "Caption style",
                CAPTION_STYLES,
                index=CAPTION_STYLES.index(st.session_state.caption_style)
                if st.session_state.caption_style in CAPTION_STYLES
                else 0,
            )
            st.session_state.preview_time = st.slider(
                "Preview frame",
                min_value=0.0,
                max_value=float(max(0.1, clip_duration - 0.05)),
                value=float(clamp(st.session_state.preview_time, 0, max(0.1, clip_duration - 0.05))),
                step=0.25,
                format="%.2fs",
            )
            st.caption("Caption text comes from the Whisper segments inside the selected cut.")

            if mode == "Manual Drag":
                source_frame = read_video_frame(clip_path, st.session_state.preview_time)
                source_image = Image.fromarray(source_frame)
                x, y, crop_w, crop_h = crop_box(
                    source_image.width,
                    source_image.height,
                    st.session_state.crop_center_x,
                    st.session_state.crop_center_y,
                )
                st.markdown("##### Drag crop window")
                crop_value = drag_surface(
                    source_image,
                    "crop",
                    crop={"x": x, "y": y, "w": crop_w, "h": crop_h},
                    key="crop_drag_surface",
                )
                if crop_value and crop_value.get("kind") == "crop":
                    nonce = str(crop_value.get("nonce", ""))
                    if nonce and nonce != st.session_state.crop_nonce:
                        st.session_state.crop_nonce = nonce
                        st.session_state.crop_center_x = clamp(
                            safe_float(crop_value.get("x")) + safe_float(crop_value.get("w")) / 2,
                            0,
                            1,
                        )
                        st.session_state.crop_center_y = clamp(
                            safe_float(crop_value.get("y")) + safe_float(crop_value.get("h")) / 2,
                            0,
                            1,
                        )
                        st.rerun()
                st.caption(
                    f"Crop center: {st.session_state.crop_center_x:.1%} × "
                    f"{st.session_state.crop_center_y:.1%}"
                )

        # Build a fast still preview; final rendering uses all frames.
        preview_frame = read_video_frame(clip_path, st.session_state.preview_time)
        if st.session_state.face_overlay and st.session_state.face_source_box is None:
            st.session_state.face_source_box = default_face_source_box(preview_frame)
        preview_chunks = build_caption_chunks(
            st.session_state.clip_segments, st.session_state.caption_style
        )
        preview_tracking = None
        if mode == "Auto Face-Track":
            # The still preview detects the current face; final render uses the full track.
            preview_tracking = None
        preview_image = compose_vertical_frame(
            preview_frame,
            st.session_state.preview_time,
            mode=mode,
            caption_style=st.session_state.caption_style,
            caption_chunks=preview_chunks,
            crop_x=st.session_state.crop_center_x,
            crop_y=st.session_state.crop_center_y,
            tracking=preview_tracking,
            face_enabled=st.session_state.face_overlay,
            face_x=st.session_state.face_x,
            face_y=st.session_state.face_y,
            face_size=st.session_state.face_size,
            face_source_box=st.session_state.face_source_box,
        )

        with preview_column:
            st.markdown("#### Vertical 9:16 preview")
            if st.session_state.face_overlay:
                face_value = drag_surface(
                    preview_image,
                    "overlay",
                    face={
                        "x": st.session_state.face_x,
                        "y": st.session_state.face_y,
                        "d": st.session_state.face_size,
                    },
                    face_enabled=True,
                    key="face_drag_surface",
                )
                if face_value and face_value.get("kind") == "overlay":
                    nonce = str(face_value.get("nonce", ""))
                    if nonce and nonce != st.session_state.face_nonce:
                        st.session_state.face_nonce = nonce
                        st.session_state.face_x = clamp(safe_float(face_value.get("x"), 0.78), 0, 1)
                        st.session_state.face_y = clamp(safe_float(face_value.get("y"), 0.20), 0, 1)
                        st.rerun()
            else:
                st.image(preview_image, width="stretch")
            st.caption("Still preview with the current crop, face-cam, and caption settings.")

        st.divider()
        render_col, status_col = st.columns([1, 2])
        with render_col:
            render_clicked = st.button(
                "Render Final Video", type="primary", width="stretch"
            )
        if render_clicked:
            try:
                with st.spinner("Rendering vertical master with MoviePy + FFmpeg…"):
                    final_path = render_final_video()
                    st.session_state.final_path = str(final_path)
                    st.session_state.render_signature = current_render_signature()
                st.success("Final 9:16 video rendered. Continue to **Preview & Upload**.")
            except Exception as exc:
                st.error(f"Render failed: {exc}")
        with status_col:
            if (
                st.session_state.final_path
                and Path(st.session_state.final_path).exists()
                and st.session_state.render_signature == current_render_signature()
            ):
                st.success("Final render is current.")
            elif st.session_state.final_path:
                st.warning("Settings changed after the last render. Render again before upload.")
            else:
                st.info("Render the final video before uploading.")


# ---------------------------------------------------------------------------
# Tab 3 — Preview & Upload
# ---------------------------------------------------------------------------

with tab_publish:
    st.markdown("### Preview & Upload")
    if not st.session_state.clip_path or not Path(st.session_state.clip_path).exists():
        st.info("Create and render a clip before publishing.")
    else:
        final_is_current = (
            st.session_state.final_path
            and Path(st.session_state.final_path).exists()
            and st.session_state.render_signature == current_render_signature()
        )
        left, right = st.columns([1, 1.2], gap="large")
        with left:
            st.markdown("#### Final video")
            if final_is_current:
                st.video(st.session_state.final_path)
                st.caption(
                    f"{st.session_state.clip_duration:.2f}s · 720×1280 · "
                    f"{st.session_state.caption_style}"
                )
                st.download_button(
                    "Download MP4",
                    data=Path(st.session_state.final_path).read_bytes(),
                    file_name="viral_clip.mp4",
                    mime="video/mp4",
                    width="stretch",
                )
            else:
                st.warning("Render a current final video in **Studio Editor** first.")
                st.image(preview_image if "preview_image" in locals() else read_video_frame(st.session_state.clip_path, 0), width="stretch")

        with right:
            st.markdown("#### Gemini packaging")
            clip_transcript = " ".join(
                s["text"] for s in st.session_state.clip_segments
            ).strip()
            if (
                final_is_current
                and GEMINI_API_KEY
                and clip_transcript
                and st.session_state.metadata_for != st.session_state.analysis_id
            ):
                try:
                    with st.spinner("Gemini 1.5 Flash is writing title, description, and hashtags…"):
                        generated = generate_metadata(clip_transcript)
                    st.session_state.meta_title = generated["title"]
                    st.session_state.meta_description = generated["description"]
                    st.session_state.meta_hashtags = generated["hashtags"]
                    st.session_state.metadata_for = st.session_state.analysis_id
                except Exception as exc:
                    st.warning(f"Automatic metadata generation failed: {exc}")
                    st.session_state.metadata_for = st.session_state.analysis_id

            regenerate = st.button("Regenerate with Gemini 1.5 Flash")
            if regenerate:
                try:
                    with st.spinner("Generating metadata…"):
                        generated = generate_metadata(clip_transcript)
                    st.session_state.meta_title = generated["title"]
                    st.session_state.meta_description = generated["description"]
                    st.session_state.meta_hashtags = generated["hashtags"]
                    st.session_state.metadata_for = st.session_state.analysis_id
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

            title = st.text_input("Viral title", key="meta_title", max_chars=100)
            description = st.text_area(
                "Description", key="meta_description", height=150, max_chars=5000
            )
            hashtags = st.text_input(
                "Hashtags",
                key="meta_hashtags",
                help="Space-separated; # is optional.",
            )
            privacy = st.selectbox(
                "YouTube visibility",
                ["private", "unlisted", "public"],
                index=0,
                help="Private is the safe default. Change it when you are ready to publish.",
            )

        st.divider()
        st.markdown("#### YouTube connection & upload")
        if not (YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET):
            st.warning("Add YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET to Streamlit secrets.")
        elif not st.session_state.youtube_credentials:
            try:
                auth_url = begin_youtube_oauth()
                st.link_button("Connect YouTube", auth_url, width="stretch")
                st.caption(
                    "After Google redirects back, your editor session is restored. "
                    "The OAuth redirect URI must match the one shown in the sidebar."
                )
            except Exception as exc:
                st.error(str(exc))
        else:
            st.success("YouTube account connected for this session.")
            if st.button("Disconnect YouTube"):
                st.session_state.youtube_credentials = None
                st.rerun()

        upload_disabled = not (
            final_is_current
            and st.session_state.youtube_credentials
            and title.strip()
            and st.session_state.final_path
        )
        if st.button(
            "Approve & Upload to YouTube",
            type="primary",
            disabled=upload_disabled,
            width="stretch",
        ):
            progress = st.progress(0.0, text="Uploading to YouTube…")
            try:
                upload = upload_to_youtube(
                    Path(st.session_state.final_path),
                    title.strip(),
                    description.strip(),
                    hashtags.strip(),
                    privacy,
                    progress,
                )
                record = {
                    "video_id": upload["video_id"],
                    "youtube_url": upload["youtube_url"],
                    "title": title.strip(),
                    "description": description.strip(),
                    "hashtags": hashtags.strip(),
                    "duration_seconds": round(float(st.session_state.clip_duration), 3),
                    "viral_score": float(st.session_state.viral_score),
                    "clip_start": float(st.session_state.clip_start),
                    "source_url": st.session_state.source_url,
                    "transcript": clip_transcript,
                }
                st.session_state.last_upload = upload
                if supabase is not None:
                    try:
                        save_upload_record(record)
                        st.success("Upload record saved to Supabase.")
                    except Exception as db_exc:
                        st.warning(
                            f"YouTube upload succeeded, but Supabase insert failed: {db_exc}"
                        )
                else:
                    st.warning("YouTube upload succeeded; Supabase is not configured.")
                st.success(f"Uploaded: {upload['youtube_url']}")
                st.balloons()
            except Exception as exc:
                st.error(f"Upload failed: {exc}")

        if st.session_state.last_upload:
            st.markdown(
                f"<div class='panel'>Latest upload: "
                f"<a href='{html.escape(st.session_state.last_upload['youtube_url'])}' "
                f"target='_blank'>{html.escape(st.session_state.last_upload['youtube_url'])}</a></div>",
                unsafe_allow_html=True,
            )

    st.divider()
    st.markdown("#### My Uploads")
    if supabase is None:
        st.info("Configure SUPABASE_URL and SUPABASE_KEY to fetch your upload history.")
    else:
        refresh = st.button("Refresh My Uploads")
        try:
            uploads = fetch_uploads()
            if not uploads:
                st.caption("No uploads found in the Supabase `uploads` table yet.")
            else:
                display_rows = []
                for row in uploads:
                    display_rows.append(
                        {
                            "created_at": row.get("created_at"),
                            "title": row.get("title"),
                            "duration_seconds": row.get("duration_seconds"),
                            "viral_score": row.get("viral_score"),
                            "youtube_url": row.get("youtube_url"),
                        }
                    )
                st.dataframe(
                    pd.DataFrame(display_rows),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "youtube_url": st.column_config.LinkColumn("YouTube"),
                        "viral_score": st.column_config.NumberColumn(format="%.3f"),
                        "duration_seconds": st.column_config.NumberColumn(format="%.2f s"),
                    },
                )
        except Exception as exc:
            st.error(f"Could not fetch Supabase uploads: {exc}")
            st.caption("Create the table with the SQL in the sidebar, then refresh.")


st.markdown(
    '<p class="muted" style="text-align:center;margin-top:2rem">'
    "Viral Live Clipper · Streamlit · yt-dlp · Whisper · MediaPipe · MoviePy · FFmpeg"
    "</p>",
    unsafe_allow_html=True,
)