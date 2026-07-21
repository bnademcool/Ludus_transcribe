# Ludus Transcribe

A local-first Streamlit app to:
- Upload a video
- Split it into chunks with FFmpeg
- Transcribe selected chunks offline with Faster-Whisper
- Optionally polish transcripts using LM Studio via its OpenAI-compatible API
- Save transcript history and download `.txt` / `.md` results

## Repository

GitHub: https://github.com/bnademcool/Ludus_transcribe

## Features

- Local video chunking with FFmpeg
- Offline speech-to-text using Faster-Whisper
- LM Studio integration for cleanup and formatting
- Transcript history with search and date filtering
- Download polished transcripts

## Requirements

- Python 3.10+
- FFmpeg installed and available on PATH
- LM Studio (optional, only needed for transcript polishing)

## 1) Install FFmpeg

### Ubuntu/Debian

```bash
sudo apt update
sudo apt install -y ffmpeg
```

### Verify

```bash
ffmpeg -version
```

## 2) Install LM Studio (Optional but recommended)

1. Download and install LM Studio from:
   - https://lmstudio.ai/download
2. Open LM Studio.
3. Download any chat model you want to use for transcript cleanup.
4. Start the local server in LM Studio:
   - Go to the local server/OpenAI compatibility section.
   - Start server on port `1234`.

### Standard LM Studio API URL used by this app

`http://127.0.0.1:1234/v1`

If your LM Studio server uses another host/port, update it in the app sidebar or with an environment variable.

## 3) Setup Python Environment

From project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 4) Run the App

```bash
streamlit run app.py
```

Then open the local URL shown by Streamlit (usually `http://localhost:8501`).

## 5) LM Studio Settings in the App

In the sidebar:

- **LM Studio Base URL**: `http://127.0.0.1:1234/v1`
- **LM Studio API Token**:
  - Leave empty if auth is disabled in LM Studio.
  - If auth is enabled, paste your LM Studio token.

The app will try to fetch available models automatically. If it cannot, enter the model name manually.

## 6) Optional Environment Variables

You can preconfigure defaults:

```bash
export LM_STUDIO_BASE_URL="http://127.0.0.1:1234/v1"
export LM_STUDIO_API_TOKEN=""
```

## How to Use

1. Upload a video in the sidebar.
2. Click **Split Video** and choose chunk duration.
3. Select a split segment.
4. Click **Extract Audio & Transcribe**.
5. Review raw transcript output.
6. Enter cleanup instructions and click **Process with LM Studio**.
7. Download polished transcript as `.txt` or `.md`.

## Troubleshooting

- FFmpeg errors:
  - Ensure `ffmpeg -version` works in your terminal.
- LM Studio connection errors:
  - Confirm LM Studio server is running.
  - Confirm base URL is `http://127.0.0.1:1234/v1`.
  - Confirm selected model is loaded/available in LM Studio.
- Slow transcription:
  - Current app uses `WhisperModel("base", device="cpu", compute_type="int8")`.
  - Using a GPU-capable environment can speed this up.

## Notes

- Uploaded videos, split segments, and transcript history are generated locally.
- By default, runtime-generated folders are ignored in Git via `.gitignore`.

## License

Add your preferred license file (for example, MIT) before public sharing.
