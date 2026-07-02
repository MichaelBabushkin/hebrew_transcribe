# Hebrew Transcriber 🎤

Press the mic, speak Hebrew, get a punctuated transcript. A private, offline
desktop app for macOS and Windows.

## Features

🎙️ **Mic-first** — one button: press, speak, press again, read the transcript
🔒 **Fully offline** — audio never leaves your machine; after the one-time model
download the app makes zero network requests (verified via `local_files_only`)
🖥️ **Cross-platform** — macOS and Windows
✍️ **Punctuation included** — the model emits commas and periods natively
📂 **File mode too** — transcribe existing recordings (WAV, MP3, M4A, FLAC, OGG, OPUS, WEBM, MP4, AIFF)
⚡ **Lean** — no torch dependency; GPU (CUDA) used automatically when present

## Installation

Requires Python 3.9+.

```bash
pip3 install -r requirements.txt
```

## How to Run

- **macOS**: double-click `run_transcriber.command`
- **Windows**: double-click `run_transcriber.bat`
- **Any platform**: `python3 app.py`

## How to Use

1. Launch the app — the model loads in the background (first ever run downloads
   ~1.5 GB; every run after that is fully offline)
2. Press the **mic button** and speak Hebrew
3. Press again to stop — the transcript appears with punctuation
4. **Copy** or **Save** the result, or press the mic to record again
5. For existing recordings, use **"Transcribe an audio file…"**

> macOS will ask for microphone permission on first recording — approve it once.

## Command-Line Version

```bash
python3 transcribe.py your_audio.mp3
```

Transcribes the file and saves the output to `transcript.txt`.

## Privacy / Offline Guarantee

- The model (`ivrit-ai/whisper-large-v3-turbo-ct2`) is loaded with
  `local_files_only=True` — once cached, loading never touches the network
- Audio is processed in memory on your machine; nothing is uploaded anywhere
- The only network access ever made is the one-time model download from
  Hugging Face on first run

## System Requirements

- Python 3.9 or higher
- 4 GB RAM minimum (8 GB recommended)
- GPU optional (NVIDIA CUDA) for faster processing; Apple Silicon CPUs
  transcribe faster than real-time as-is
- macOS or Windows (Linux works too)

## Troubleshooting

**"No module named 'flet'" / "'sounddevice'"**
- Run: `pip3 install -r requirements.txt`
- Make sure `pip3` matches your `python3` (`python3 -m pip install -r requirements.txt`)

**Mic button does nothing / microphone error**
- macOS: System Settings → Privacy & Security → Microphone → allow your terminal/Python
- Windows: Settings → Privacy → Microphone → allow desktop apps

**Slow transcription**
- The first ever run downloads the model (~1.5 GB)
- CPU-only machines run slower than GPU, but Apple Silicon handles it well

## Credits

Powered by:
- [ivrit-ai Hebrew Whisper model](https://huggingface.co/ivrit-ai/whisper-large-v3-turbo-ct2) — top of the [Hebrew Transcription Leaderboard](https://huggingface.co/spaces/ivrit-ai/hebrew-transcription-leaderboard)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) for optimized offline inference
- [Flet](https://flet.dev) for the cross-platform UI
