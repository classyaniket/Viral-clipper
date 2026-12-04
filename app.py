"""Viral Clipper: short-form video creation with bounded video downloads."""
import json
import math
import re
import subprocess
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import librosa
import numpy as np
import streamlit as st
import yt_dlp
from streamlit_option_menu import option_menu

st.set_page_config(page_title="Viral Clipper", page_icon="✂️", layout="wide")
st.markdown('''<style>
.stApp {background:#0E1117;color:#fff} .block-container {padding-top:2rem;padding-bottom:8rem;max-width:1100px}
.card {background:#1E1E2E;border:1px solid #343446;border-radius:20px;padding:1.3rem;margin:.7rem 0}
.hero {font-size:2.5rem;font-weight:800;letter-spacing:-.04em} .muted {color:#b9b9ca}
div.stButton > button {border-radius:12px;font-weight:700;min-height:3rem} .stProgress > div > div > div {background:#FF3B5C}
/* The option menu's component iframe is kept at the bottom of the viewport. */
div[data-testid="stElementContainer"]:has(iframe[title="streamlit_option_menu.option_menu"]) {position:fixed;bottom:0;left:0;right:0;z-index:999;background:#1E1E2E;padding:5px 10px;box-shadow:0 -5px 20px #0008}
</style>''', unsafe_allow_html=True)

KEYWORDS = ("laughing", "laugh", "lol", "omg", "unbelievable", "amazing", "🔥")
STYLES = ["Hormozi Big Yellow Bold", "MrBeast White with Black Stroke", "Neon Glow", "Simple White"]


def secret(name):
    try:
        return st.secrets[name]
    except (KeyError, FileNotFoundError):
        raise ValueError(f"Missing {name} in Streamlit secrets. Add it in your deployment settings.")


def run(args):
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:] or "Media processing failed")
    return result.stdout


def valid_url(url):
    parsed = urlparse(url)
    return parsed.scheme in ("https", "http") and (parsed.hostname or "").lower() in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}


def info_for(url):
    if not valid_url(url):
        raise ValueError("Please enter a valid YouTube link.")
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "noplaylist": True, "skip_download": True}) as ydl:
        return ydl.extract_info(url, download=False)


@st.cache_resource
def whisper_model():
    from faster_whisper import WhisperModel
    return WhisperModel("base", device="cpu", compute_type="int8")


def youtube_read():
    from googleapiclient.discovery import build
    return build("youtube", "v3", developerKey=secret("YOUTUBE_API_KEY"), cache_discovery=False)


def social_signals(info):
    """Return timestamped hype. Comments without timestamps cannot locate a moment."""
    signals, warnings = [], []
    try:
        api = youtube_read()
        if info.get("is_live") or info.get("was_live") or info.get("live_status") in ("is_live", "post_live", "was_live"):
            # Data API exposes active chat only, not historical replay or video offsets.
            response = api.videos().list(part="liveStreamingDetails", id=info["id"]).execute()
            chat_id = (response.get("items") or [{}])[0].get("liveStreamingDetails", {}).get("activeLiveChatId")
            if chat_id:
                chat = api.liveChatMessages().list(liveChatId=chat_id, part="snippet", maxResults=200).execute()
                start = (response.get("items") or [{}])[0].get("liveStreamingDetails", {}).get("actualStartTime")
                for item in chat.get("items", []):
                    snippet = item.get("snippet", {})
                    text = snippet.get("displayMessage", "")
                    if start and any(k in text.lower() for k in KEYWORDS):
                        a = datetime.fromisoformat(start.replace("Z", "+00:00"))
                        b = datetime.fromisoformat(snippet["publishedAt"].replace("Z", "+00:00"))
                        signals.append((max(0, (b-a).total_seconds()), text))
            else:
                warnings.append("YouTube Data API does not expose historical live-chat replay. Audio analysis will be used instead.")
        else:
            page = None
            for _ in range(3):
                response = api.commentThreads().list(part="snippet", videoId=info["id"], maxResults=100, pageToken=page, textFormat="plainText").execute()
                for item in response.get("items", []):
                    text = item["snippet"]["topLevelComment"]["snippet"].get("textDisplay", "")
                    if any(k in text.lower() for k in KEYWORDS):
                        for match in re.finditer(r"(?<!\d)(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?!\d)", text):
                            h, m, s = match.groups()
                            if int(m) < 60 and int(s) < 60:
                                signals.append((int(h or 0)*3600+int(m)*60+int(s), text))
                page = response.get("nextPageToken")
                if not page:
                    break
            if not signals:
                warnings.append("No timestamped hype comments found; using audio and speech instead.")
    except Exception as exc:
        warnings.append(f"Social signals unavailable: {exc}")
    return signals, warnings


def analyze(url, status, progress):
    info = info_for(url)
    duration = info.get("duration")
    if info.get("is_live") or not duration:
        raise ValueError("An ongoing live stream has no fixed end and cannot be analyzed safely. Please use its archived replay once processing is complete.")
    if duration < 30:
        raise ValueError("Video must be at least 30 seconds long.")
    work = Path(tempfile.mkdtemp(prefix="viral-clipper-"))
    status.write("🔊 Audio nikal raha hu... (audio only)")
    run(["yt-dlp", "--no-playlist", "--no-progress", "-x", "--audio-format", "wav", "-o", str(work / "audio.%(ext)s"), url])
    progress.progress(20)
    status.write("📊 Top 10 loudest moments dhoondh raha hu...")
    # Stream the audio through ffmpeg at a low sample rate; 1-second RMS blocks.
    import soundfile as sf
    audio_path = work / "analysis.wav"
    run(["ffmpeg", "-y", "-i", str(work / "audio.wav"), "-ac", "1", "-ar", "8000", str(audio_path)])
    energies = []
    with sf.SoundFile(str(audio_path)) as f:
        for block in f.blocks(blocksize=8000, dtype="float32"):
            energies.append(float(librosa.feature.rms(y=block, frame_length=2048, hop_length=512).mean()) if len(block) >= 2048 else float(np.sqrt(np.mean(block**2))))
    if not energies:
        raise ValueError("No audio was found in this video.")
    peaks = []
    for index in np.argsort(energies)[::-1]:
        if all(abs(int(index)-p) >= 30 for p in peaks):
            peaks.append(int(index))
        if len(peaks) == 10:
            break
    progress.progress(35)
    status.write("💬 Chat / comments ke hype signals check kar raha hu...")
    signals, warnings = social_signals(info)
    for warning in warnings:
        status.write("ℹ️ " + warning)
    # Rank and de-duplicate windows around loud peaks and timestamped reactions.
    max_energy = max(energies) or 1
    points = list(peaks) + [int(t) for t, _ in signals if t < duration]
    def initial_score(t):
        return energies[min(max(0, t), len(energies)-1)] / max_energy + min(3, sum(abs(s-t) <= 60 for s, _ in signals))
    candidates = []
    for point in sorted(points, key=initial_score, reverse=True):
        start = max(0, min(float(duration)-min(120, duration), point-60))
        if all(abs(start-c) >= 30 for c in candidates):
            candidates.append(start)
        if len(candidates) == 5:
            break
    status.write(f"🎙️ Sirf {len(candidates)} candidate windows transcribe kar raha hu...")
    scored = []
    model = whisper_model()
    for i, start in enumerate(candidates):
        window = work / f"window-{i}.wav"
        run(["ffmpeg", "-y", "-ss", str(start), "-i", str(audio_path), "-t", "120", str(window)])
        segments, _ = model.transcribe(str(window), vad_filter=True)
        segments = [{"start": float(s.start), "end": float(s.end), "text": s.text.strip()} for s in segments]
        # Center a 60-second clip on the strongest audio/social point in the window.
        end_window = min(duration, start + 120)
        relevant = [p for p in points if start <= p < end_window]
        center = max(relevant, key=initial_score) if relevant else start + 30
        length = min(60.0, float(duration))
        clip_start = max(0.0, min(float(duration)-length, center-length/2))
        transcript = [{"start": max(0., start+s["start"]-clip_start), "end": min(length, start+s["end"]-clip_start), "text": s["text"]} for s in segments if start+s["end"] > clip_start and start+s["start"] < clip_start+length]
        words = " ".join(s["text"] for s in transcript).lower()
        score = initial_score(int(center)) + sum(words.count(k) for k in KEYWORDS) * .5
        scored.append({"start": clip_start, "duration": length, "segments": transcript, "score": score})
        progress.progress(35 + int(40*(i+1)/len(candidates)))
    scored.sort(key=lambda c: c["score"], reverse=True)
    status.write("🔥 Viral moments rank ho gaye!")
    return {"url": url, "title": info.get("title", "Viral clip"), "candidates": scored, "work": str(work), "index": 0}


def cut(project, index, status=None):
    candidate = project["candidates"][index]
    start, end = candidate["start"], candidate["start"]+candidate["duration"]
    output = str(Path(project["work"]) / f"clip-{index}.mp4")
    if status:
        status.write("✂️ Clip cut kar raha hu... (selected section only)")
    run(["yt-dlp", "--no-playlist", "--no-progress", "--force-keyframes-at-cuts", "--download-sections", f"*{start:.3f}-{end:.3f}", "--merge-output-format", "mp4", "-f", "bv*+ba/b", "-o", output, project["url"]])
    project["index"] = index
    project["clip"] = output
    project.pop("final", None)
    return project


def generate_metadata(project):
    import google.generativeai as genai
    genai.configure(api_key=secret("GEMINI_API_KEY"))
    text = " ".join(s["text"] for s in project["candidates"][project["index"]]["segments"])
    response = genai.GenerativeModel("gemini-1.5-flash").generate_content("Return JSON only with titles (array of 3), description (string), hashtags (array of 10). Create accurate, engaging YouTube Shorts metadata from this transcript; do not invent facts. Transcript: " + (text or project["title"]))
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", response.text.strip())
    result = json.loads(raw)
    return result


def face_center(path):
    import cv2
    import mediapipe as mp
    cap = cv2.VideoCapture(path)
    centers = []
    try:
        with mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as detector:
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            for frame in np.linspace(0, max(0, frames-1), min(12, max(1, frames)), dtype=int):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
                ok, image = cap.read()
                if not ok: continue
                found = detector.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                if found.detections:
                    box = found.detections[0].location_data.relative_bounding_box
                    centers.append(box.xmin + box.width/2)
    finally:
        cap.release()
    return float(np.clip(np.median(centers), 0, 1)) if centers else .5


def render(project, mode, x_pos, overlay, overlay_x, overlay_y, overlay_size, style):
    from moviepy.editor import VideoFileClip, CompositeVideoClip, ImageClip, vfx
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
    source = VideoFileClip(project["clip"])
    opened = [source]
    try:
        W, H = 540, 960
        if mode == "Blur Background Fill":
            import cv2
            bg = source.resize(height=H)
            if bg.w < W: bg = source.resize(width=W)
            bg = bg.crop(x_center=bg.w/2, y_center=bg.h/2, width=W, height=H).fl_image(lambda frame: cv2.GaussianBlur(frame, (51, 51), 0))
            fg = source.resize(width=W)
            if fg.h > H: fg = source.resize(height=H)
            layers = [bg, fg.set_position("center")]
        else:
            center = face_center(project["clip"]) if mode == "Auto Face-Track" else x_pos / 100
            desired_width = min(source.w, source.h * 9 / 16)
            cx = max(desired_width/2, min(source.w-desired_width/2, source.w*center))
            base = source.crop(x_center=cx, width=desired_width, height=source.h).resize((W, H))
            layers = [base]
        if overlay:
            size = int(W*overlay_size/100)
            center = face_center(project["clip"])
            side = min(source.w, source.h) * .45
            cx = max(side/2, min(source.w-side/2, source.w*center))
            face = source.crop(x_center=cx, y1=0, width=side, height=side).resize((size, size))
            yy, xx = np.ogrid[:size, :size]
            mask = ((xx-size/2)**2+(yy-size/2)**2 <= (size/2)**2).astype(float)
            face = face.set_mask(ImageClip(mask, ismask=True).set_duration(source.duration)).set_position((int((W-size)*overlay_x/100), int((H-size)*overlay_y/100)))
            layers.append(face)
        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        try: font = ImageFont.truetype(font_path, 32)
        except OSError: font = ImageFont.load_default()
        for seg in project["candidates"][project["index"]]["segments"]:
            if seg["end"] <= seg["start"]: continue
            # Build caption images with Pillow, avoiding an ImageMagick dependency.
            image = Image.new("RGBA", (W, 180), (0, 0, 0, 0))
            draw = ImageDraw.Draw(image)
            words, lines, line = seg["text"].split(), [], ""
            for word in words:
                test = (line + " " + word).strip()
                if draw.textbbox((0, 0), test, font=font)[2] > W-50 and line:
                    lines.append(line); line = word
                else: line = test
            if line: lines.append(line)
            text = "\n".join(lines[:3])
            color = "#FFE500" if style == STYLES[0] else "white"
            if style == STYLES[2]:
                glow = Image.new("RGBA", image.size); gd = ImageDraw.Draw(glow)
                gd.multiline_text((W/2, 12), text, font=font, fill="#00FFFF", anchor="ma", align="center", stroke_width=5, stroke_fill="#FF00FF")
                image = Image.alpha_composite(image, glow.filter(ImageFilter.GaussianBlur(9)))
                draw = ImageDraw.Draw(image)
            draw.multiline_text((W/2, 12), text, font=font, fill=color, anchor="ma", align="center", stroke_width=2 if style != STYLES[3] else 1, stroke_fill="black")
            layers.append(ImageClip(np.array(image)).set_start(seg["start"]).set_duration(seg["end"]-seg["start"]).set_position((0, 700)))
        final = CompositeVideoClip(layers, size=(W,H)).set_duration(source.duration)
        opened.append(final)
        output = str(Path(project["work"]) / "final.mp4")
        final.write_videofile(output, codec="libx264", audio_codec="aac", fps=source.fps or 30, threads=2, logger=None)
        return output
    finally:
        for clip in reversed(opened): clip.close()


def storage():
    from supabase import create_client
    return create_client(secret("SUPABASE_URL"), secret("SUPABASE_KEY"))


def save_clip(path, title):
    client = storage()
    name = f"{uuid.uuid4().hex}.mp4"
    with open(path, "rb") as video:
        client.storage.from_("clips").upload(name, video, {"content-type": "video/mp4"})
    url = client.storage.from_("clips").get_public_url(name)
    try:
        client.table("clips").insert({"title": title, "clip_url": url, "created_at": datetime.now(timezone.utc).isoformat()}).execute()
    except Exception:
        # Avoid leaving an orphaned upload if inserting the row fails.
        client.storage.from_("clips").remove([name])
        raise
    return url


def upload_youtube(path, title, description):
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload
    creds = Credentials(token=None, refresh_token=secret("YOUTUBE_REFRESH_TOKEN"), token_uri="https://oauth2.googleapis.com/token", client_id=secret("YOUTUBE_CLIENT_ID"), client_secret=secret("YOUTUBE_CLIENT_SECRET"), scopes=["https://www.googleapis.com/auth/youtube.upload", "https://www.googleapis.com/auth/youtube.readonly"])
    youtube = build("youtube", "v3", credentials=creds, cache_discovery=False)
    request = youtube.videos().insert(part="snippet,status", body={"snippet": {"title": title, "description": description, "categoryId": "22"}, "status": {"privacyStatus": "private"}}, media_body=MediaFileUpload(path, mimetype="video/mp4", resumable=True))
    response = None
    while response is None:
        _, response = request.next_chunk()
    return response["id"]


st.markdown('<div class="hero">✂️ Viral Clipper</div><div class="muted">Turn long videos into scroll-stopping moments.</div>', unsafe_allow_html=True)
# The component itself is moved to the bottom using CSS; selection survives reruns.
page = option_menu(None, ["🏠 Home", "✂️ Studio", "📼 My Clips", "ℹ️ Info"], orientation="horizontal", styles={"container": {"background-color": "#1E1E2E", "padding": "0"}, "nav-link": {"color": "white", "font-size": "14px", "text-align": "center", "margin": "0"}, "nav-link-selected": {"background-color": "#FF3B5C"}})
project = st.session_state.get("project")

if page == "🏠 Home":
    st.markdown('<div class="card"><h3>✨ Find your next viral moment</h3><span class="muted">Paste a YouTube video or completed live replay below.</span></div>', unsafe_allow_html=True)
    url = st.text_input("YouTube link", placeholder="https://www.youtube.com/watch?v=...")
    if st.button("🔥 Analyze & Cut Viral Moment", type="primary", use_container_width=True):
        try:
            with st.status("Preparing your clip...", expanded=True) as status:
                progress = st.progress(0)
                project = analyze(url, status, progress)
                project = cut(project, 0, status)
                st.session_state.project = project
                st.session_state.pop("metadata", None)
                progress.progress(100)
                status.update(label="✅ Clip ready! Open Studio to edit.", state="complete")
        except Exception as exc:
            st.error(f"Could not create clip: {exc}")
    if project:
        st.success(f"Ready: {project['title']} — open ✂️ Studio.")

elif page == "✂️ Studio":
    if not project:
        st.info("First analyze a YouTube link on Home.")
    else:
        st.subheader("✂️ Your editing studio")
        st.video(project["clip"])
        candidate = project["candidates"][project["index"]]
        st.caption(f"Moment {project['index']+1} of {len(project['candidates'])} • {candidate['duration']:.0f} seconds • starts at {candidate['start']:.0f}s")
        if len(project["candidates"]) > 1 and st.button("🔁 Re-cut", use_container_width=True):
            try:
                with st.status("✂️ Clip cut kar raha hu...", expanded=True) as status:
                    st.session_state.project = cut(project, (project["index"]+1) % len(project["candidates"]), status)
                    st.session_state.pop("metadata", None)
                    status.update(label="✅ New moment ready", state="complete")
                st.rerun()
            except Exception as exc: st.error(str(exc))
        mode = st.selectbox("📱 Reframe to 9:16", ["Auto Face-Track", "Manual Drag", "Blur Background Fill"])
        if mode == "Auto Face-Track": st.caption("Uses sampled MediaPipe face positions to select a stable crop; it does not track movement frame by frame.")
        x_pos = st.slider("Horizontal crop position", 0, 100, 50) if mode == "Manual Drag" else 50
        if mode == "Manual Drag": st.caption("Drag the slider to position the crop.")
        overlay = st.toggle("🎭 Streamer overlay — ADD / CANCEL", value=False)
        overlay_x = overlay_y = 50; overlay_size = 25
        if overlay:
            st.caption("Drag sliders to position the circular overlay; it uses the detected face from the source video.")
            overlay_size = st.slider("Overlay size", 10, 60, 25)
            overlay_x = st.slider("Overlay horizontal position", 0, 100, 50)
            overlay_y = st.slider("Overlay vertical position", 0, 100, 10)
        style = st.selectbox("💬 Caption style", STYLES)
        colors = ["#FFE500", "#FFFFFF", "#00FFFF", "#FFFFFF"]
        st.markdown(f'<div class="card" style="text-align:center;background:#171721;color:{colors[STYLES.index(style)]};font-size:26px;font-weight:800;text-shadow:2px 2px 3px #000">{style} ✨</div>', unsafe_allow_html=True)
        st.caption("Style sample updates instantly. Render to preview the actual video and captions.")
        settings = (mode, x_pos, overlay, overlay_x, overlay_y, overlay_size, style, project["index"])
        if st.button("🎬 Render final clip", type="primary", use_container_width=True):
            try:
                with st.spinner("Rendering your vertical clip..."):
                    project["final"] = render(project, mode, x_pos, overlay, overlay_x, overlay_y, overlay_size, style)
                    project["render_settings"] = settings
                st.success("Final clip ready!")
            except Exception as exc: st.error(f"Render failed: {exc}")
        final = project.get("final") if project.get("render_settings") == settings else None
        if final:
            st.video(final)
            with open(final, "rb") as f: st.download_button("⬇️ Download final MP4", f.read(), "viral-clip.mp4", "video/mp4")
            if st.button("☁️ Save to My Clips"):
                try:
                    with st.spinner("Saving to Supabase..."): save_clip(final, project["title"])
                    st.success("Saved to My Clips!")
                except Exception as exc: st.error(f"Save failed: {exc}")
        st.divider()
        st.subheader("✨ Viral metadata & upload")
        if st.button("Generate titles, description & hashtags"):
            try:
                with st.spinner("Gemini metadata bana raha hai..."): st.session_state.metadata = generate_metadata(project)
            except Exception as exc: st.error(f"Metadata generation failed: {exc}")
        metadata = st.session_state.get("metadata")
        if metadata:
            titles = metadata.get("titles", [])[:3]
            titles = (titles + [""]*3)[:3]
            edited_titles = [st.text_input(f"Title {i+1}", str(titles[i]), key=f"title-{i}-{project['index']}") for i in range(3)]
            chosen = st.selectbox("Title to upload", [0,1,2], format_func=lambda i: f"Title {i+1}")
            desc = st.text_area("SEO description", str(metadata.get("description", "")), height=150, key=f"desc-{project['index']}")
            tags = st.text_input("Hashtags", " ".join(metadata.get("hashtags", [])), key=f"tags-{project['index']}")
            st.caption("YouTube uploads are private by default. Approving uploads the rendered clip immediately.")
            if st.button("🚀 Approve & Upload", type="primary", disabled=not bool(final), use_container_width=True):
                if not edited_titles[chosen].strip(): st.error("Please enter a title.")
                else:
                    try:
                        with st.spinner("Uploading to YouTube..."):
                            video_id = upload_youtube(final, edited_titles[chosen], desc + "\n\n" + tags)
                        st.success(f"YouTube upload complete: https://youtu.be/{video_id}")
                        try:
                            save_clip(final, edited_titles[chosen])
                            st.success("Also saved to My Clips.")
                        except Exception as exc:
                            st.warning(f"YouTube upload succeeded, but Supabase save failed: {exc}. Save separately; do not upload again.")
                    except Exception as exc: st.error(f"YouTube upload failed: {exc}")
        elif not final:
            st.caption("Render the clip before uploading.")

elif page == "📼 My Clips":
    st.subheader("📼 My Clips")
    try:
        clips = storage().table("clips").select("title,clip_url,created_at").order("created_at", desc=True).execute().data
        if not clips: st.info("No saved clips yet. Render and save one from Studio.")
        for clip in clips:
            st.markdown("---")
            st.markdown(f"**{clip.get('title', 'Untitled')}**")
            st.caption(str(clip.get("created_at", "")))
            st.video(clip["clip_url"])
            st.link_button("⬇️ Download / open MP4", clip["clip_url"])
    except Exception as exc: st.error(f"Could not load clips: {exc}")

else:
    st.subheader("ℹ️ How it works")
    st.markdown('''
    1. Paste a YouTube video or completed live replay and analyze it.
    2. We download audio only, identify loud moments, and transcribe up to five two-minute windows. Only the selected video section is downloaded.
    3. Reframe, add captions, render, and save or upload your 30–90 second clip.

    **Setup:** Add `GEMINI_API_KEY`, `SUPABASE_URL`, `SUPABASE_KEY`, `YOUTUBE_API_KEY`, `YOUTUBE_CLIENT_ID`, `YOUTUBE_CLIENT_SECRET`, and `YOUTUBE_REFRESH_TOKEN` to Streamlit secrets. Set up a public Supabase Storage bucket named `clips` and a table `clips` with `title`, `clip_url`, and `created_at` columns. Configure storage and table policies appropriate to your deployment. The Supabase key needs permission to read and write both.

    YouTube's Data API does not provide historical live-chat replay; for completed streams we fall back to audio and transcript signals. Active streams are not processed until archived. Normal video comments only provide useful timing when users include timestamps. Gemini 1.5 Flash must be available to your API key. The app requires ffmpeg and can be resource-intensive. Use content you have permission to edit and upload.
    ''')
