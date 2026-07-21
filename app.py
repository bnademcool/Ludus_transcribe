import streamlit as st
import os
import subprocess
from datetime import datetime
from datetime import date
from faster_whisper import WhisperModel
from openai import OpenAI

# Page setup
st.set_page_config(page_title="Local Video Splitter & Transcriber", layout="wide")
st.title("🎥 Local Video Splitter & AI Transcriber")

# LM Studio connection settings
default_lm_url = os.getenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1")
default_lm_token = os.getenv("LM_STUDIO_API_TOKEN", "")

st.sidebar.header("LM Studio Settings")
lm_base_url = st.sidebar.text_input("LM Studio Base URL", value=default_lm_url)
lm_api_token = st.sidebar.text_input("LM Studio API Token", value=default_lm_token, type="password")

# Normalize URL so users can paste either host:port or host:port/v1
lm_base_url = lm_base_url.rstrip("/")
if lm_base_url and not lm_base_url.endswith("/v1"):
    lm_base_url = f"{lm_base_url}/v1"

# Initialize directories
UPLOAD_DIR = "uploaded_videos"
SPLIT_DIR = "split_segments"
HISTORY_DIR = "transcript_history"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(SPLIT_DIR, exist_ok=True)
os.makedirs(HISTORY_DIR, exist_ok=True)


def save_transcript_history(segment_name, transcript_text):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    segment_base = os.path.splitext(segment_name)[0]
    base_name = f"{timestamp}_{segment_base}_transcript"

    txt_path = os.path.join(HISTORY_DIR, f"{base_name}.txt")
    md_path = os.path.join(HISTORY_DIR, f"{base_name}.md")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(transcript_text)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(transcript_text)

    return txt_path, md_path


def parse_history_file_datetime(file_name):
    # Expected format: YYYYMMDD_HHMMSS_<segment>_transcript.md
    prefix = file_name.split("_", 2)
    if len(prefix) < 2:
        return None

    timestamp_raw = f"{prefix[0]}_{prefix[1]}"
    try:
        return datetime.strptime(timestamp_raw, "%Y%m%d_%H%M%S")
    except ValueError:
        return None

transcribe_tab, history_tab = st.tabs(["Transcribe", "History"])

with transcribe_tab:
    # 1. VIDEO UPLOAD
    uploaded_file = st.sidebar.file_uploader("Upload a Video File", type=["mp4", "mkv", "mov", "avi"])

    if uploaded_file:
        video_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
        with open(video_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.sidebar.success(f"Loaded: {uploaded_file.name}")

        # 2. SPLITTING CONTROL
        st.header("Step 1: Chunk Video into Portions")
        split_minutes = st.selectbox("Choose chunk duration (minutes):", [10, 20, 30])

        if st.button("Split Video"):
            with st.spinner("Splitting video using FFmpeg..."):
                # Clear previous splits
                for f in os.listdir(SPLIT_DIR):
                    os.remove(os.path.join(SPLIT_DIR, f))

                # FFmpeg segment command: cuts video without re-encoding (very fast)
                segment_time = split_minutes * 60
                output_pattern = os.path.join(SPLIT_DIR, "part_%03d.mp4")

                cmd = [
                    "ffmpeg", "-i", video_path,
                    "-c", "copy", "-map", "0",
                    "-segment_time", str(segment_time),
                    "-f", "segment", "-reset_timestamps", "1",
                    output_pattern
                ]

                subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                st.success(f"Video successfully split into {split_minutes}-minute chunks!")

        # 3. SEGMENT SELECTION
        segments = sorted([f for f in os.listdir(SPLIT_DIR) if f.endswith(".mp4")])

        if segments:
            st.header("Step 2: Select a Segment to Process")
            selected_segment = st.selectbox("Choose a chunk to transcribe:", segments)
            segment_path = os.path.join(SPLIT_DIR, selected_segment)

            # Audio extraction for Whisper
            audio_path = os.path.join(SPLIT_DIR, "temp_audio.wav")

            if st.button("Extract Audio & Transcribe"):
                # Extract clean audio track for Whisper
                with st.spinner("Extracting audio..."):
                    if os.path.exists(audio_path):
                        os.remove(audio_path)
                    subprocess.run([
                        "ffmpeg", "-i", segment_path,
                        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
                        audio_path
                    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                # Local Transcription with Faster-Whisper
                st.header("Step 3: Transcribing Offline")
                with st.spinner("Transcribing audio locally using Whisper (this runs 100% offline)..."):
                    # "base" or "small" are great speed/accuracy compromises for local machines
                    model = WhisperModel("base", device="cpu", compute_type="int8")
                    segments_generator, info = model.transcribe(audio_path, beam_size=5)

                    transcript_text = ""
                    progress_bar = st.progress(0.0)

                    # Format transcript with timestamps
                    for segment in segments_generator:
                        timestamp = f"[{int(segment.start // 60):02d}:{int(segment.start % 60):02d}]"
                        line = f"{timestamp} {segment.text}\n"
                        transcript_text += line
                        st.text(line.strip())

                    st.session_state['raw_transcript'] = transcript_text
                    st.success("Transcription complete!")

            # 4. POST-PROCESSING WITH LM STUDIO
            if 'raw_transcript' in st.session_state:
                st.header("Step 4: Refine & Polish with LM Studio LLM")
                prompt_instruction = st.text_area(
                    "AI Instructions:",
                    value="Clean up the grammar of this transcript. Remove filler words (like 'um', 'uh', 'like') and organize the text into clean, readable paragraphs with logical headings. Do not change the meaning."
                )

                model_options = []
                model_error = None
                lm_api_key_for_request = lm_api_token.strip() or "no-key-provided"

                if lm_base_url:
                    try:
                        model_client = OpenAI(base_url=lm_base_url, api_key=lm_api_key_for_request)
                        model_options = [m.id for m in model_client.models.list().data]
                    except Exception as e:
                        model_error = str(e)

                if model_options:
                    selected_model = st.selectbox("LM Studio Model", model_options)
                else:
                    selected_model = st.text_input("LM Studio Model", value="local-model")
                    if model_error:
                        st.warning(f"Could not fetch models from LM Studio: {model_error}")
                        if not lm_api_token:
                            st.info("If LM Studio auth is enabled, paste a valid API token in the sidebar. If auth is disabled, this can be ignored.")

                if st.button("Process with LM Studio"):
                    with st.spinner("Sending transcript to local LM Studio..."):
                        try:
                            # Connect to LM Studio's local OpenAI-compatible endpoint
                            client = OpenAI(base_url=lm_base_url, api_key=lm_api_key_for_request)

                            response = client.chat.completions.create(
                                model=selected_model,
                                messages=[
                                    {"role": "system", "content": "You are an expert editor who cleans up raw audio transcripts."},
                                    {"role": "user", "content": f"{prompt_instruction}\n\nTranscript:\n{st.session_state['raw_transcript']}"}
                                ],
                                temperature=0.3
                            )

                            cleaned_transcript = response.choices[0].message.content
                            save_transcript_history(selected_segment, cleaned_transcript)

                            st.subheader("Polished Transcript from LM Studio:")
                            st.write(cleaned_transcript)

                            # Download Button
                            st.download_button(
                                label="Download Polished Transcript (.txt)",
                                data=cleaned_transcript,
                                file_name=f"{selected_segment}_transcript.txt",
                                mime="text/plain"
                            )

                            st.download_button(
                                label="Download Polished Transcript (.md)",
                                data=cleaned_transcript,
                                file_name=f"{selected_segment}_transcript.md",
                                mime="text/markdown"
                            )

                        except Exception as e:
                            st.error(f"Could not process with LM Studio at {lm_base_url}. Error details: {e}")

with history_tab:
    st.header("Transcript History")
    history_files = sorted([f for f in os.listdir(HISTORY_DIR) if f.endswith(".md")], reverse=True)

    if not history_files:
        st.info("No saved transcripts yet. Process one in the Transcribe tab to see it here.")
    else:
        history_records = []
        for file_name in history_files:
            parsed_dt = parse_history_file_datetime(file_name)
            history_records.append({"file": file_name, "dt": parsed_dt})

        search_query = st.text_input("Search by filename", placeholder="Type part of a transcript file name")

        valid_dates = sorted({record["dt"].date() for record in history_records if record["dt"] is not None})
        if valid_dates:
            default_start = min(valid_dates)
            default_end = max(valid_dates)
            selected_range = st.date_input(
                "Filter by date range",
                value=(default_start, default_end),
                min_value=default_start,
                max_value=default_end
            )

            if isinstance(selected_range, tuple) and len(selected_range) == 2:
                selected_start_date, selected_end_date = selected_range
            else:
                selected_start_date = selected_range
                selected_end_date = selected_range
        else:
            selected_start_date = date.min
            selected_end_date = date.max

        filtered_history_files = []
        query = search_query.strip().lower()
        for record in history_records:
            file_name = record["file"]
            file_dt = record["dt"]
            file_date = file_dt.date() if file_dt else None

            matches_text = query in file_name.lower() if query else True
            matches_date = (
                True
                if file_date is None
                else selected_start_date <= file_date <= selected_end_date
            )

            if matches_text and matches_date:
                filtered_history_files.append(file_name)

        st.caption(f"Showing {len(filtered_history_files)} of {len(history_files)} transcripts")

        if not filtered_history_files:
            st.warning("No transcripts match the current filters.")
            st.stop()

        selected_history = st.selectbox("Choose a previous transcript:", filtered_history_files)
        history_path = os.path.join(HISTORY_DIR, selected_history)

        with open(history_path, "r", encoding="utf-8") as f:
            history_content = f.read()

        st.subheader("Preview")
        st.text_area("Saved transcript content", value=history_content, height=360)

        st.download_button(
            label="Download Selected History (.md)",
            data=history_content,
            file_name=selected_history,
            mime="text/markdown"
        )