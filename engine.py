#!/usr/bin/env python3
"""
Shared Hebrew transcription engine.

Offline-first: once the model has been downloaded (one time), loading and
transcription never touch the network. No torch dependency — device detection
is done via ctranslate2, which faster-whisper already requires.
"""

import ctranslate2
from faster_whisper import WhisperModel

MODEL_NAME = "ivrit-ai/whisper-large-v3-turbo-ct2"

# 16 kHz mono is what Whisper expects for raw audio arrays
SAMPLE_RATE = 16000


def pick_device():
    """Pick the best available device without importing torch."""
    if ctranslate2.get_cuda_device_count() > 0:
        return "cuda", "float16"
    return "cpu", "int8"


def load_model(on_status=None):
    """
    Load the Whisper model, preferring the local cache (no network).
    Falls back to a one-time download if the model isn't cached yet.

    Args:
        on_status: optional callback(str) for progress messages.

    Returns:
        WhisperModel ready for transcription.
    """
    def status(msg):
        if on_status:
            on_status(msg)

    device, compute_type = pick_device()
    status(f"Loading Hebrew model ({device}, {compute_type})…")

    try:
        # local_files_only guarantees zero network access when cached
        return WhisperModel(
            MODEL_NAME,
            device=device,
            compute_type=compute_type,
            local_files_only=True,
        )
    except Exception:
        status("One-time model download (~1.5 GB)… the app is fully offline after this")
        return WhisperModel(MODEL_NAME, device=device, compute_type=compute_type)


def transcribe(model, audio, on_progress=None):
    """
    Transcribe Hebrew audio.

    Args:
        model: loaded WhisperModel.
        audio: file path (str) or 16 kHz mono float32 numpy array.
        on_progress: optional callback(segment_count) called per segment.

    Returns:
        str: full transcription (the model emits punctuation natively).
    """
    segments, _info = model.transcribe(
        audio,
        language="he",
        beam_size=5,
        vad_filter=True,
    )

    parts = []
    for count, segment in enumerate(segments, start=1):
        parts.append(segment.text.strip())
        if on_progress:
            on_progress(count)

    return " ".join(parts).strip()
