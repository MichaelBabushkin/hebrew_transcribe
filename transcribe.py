#!/usr/bin/env python3
"""
Hebrew Audio Transcription — command-line version.

Transcribes Hebrew audio files using the ivrit-ai/whisper-large-v3-turbo-ct2
model, fully offline once the model is cached. No torch required.

Installation:
    pip install faster-whisper

Usage:
    python3 transcribe.py <audio_file_path>

Example:
    python3 transcribe.py my_audio.wav
    python3 transcribe.py recordings/lecture.mp3

Supported audio formats: WAV, MP3, M4A, FLAC, OGG, and more
"""

import sys
from pathlib import Path

import engine


def validate_audio_file(file_path):
    """Validate that the audio file exists and has a supported format."""
    audio_path = Path(file_path)

    if not audio_path.exists():
        print(f"✗ Error: File not found: {file_path}")
        sys.exit(1)

    if not audio_path.is_file():
        print(f"✗ Error: Path is not a file: {file_path}")
        sys.exit(1)

    supported_formats = {'.wav', '.mp3', '.m4a', '.flac', '.ogg', '.opus', '.webm', '.mp4', '.aiff'}
    if audio_path.suffix.lower() not in supported_formats:
        print(f"⚠ Warning: File format '{audio_path.suffix}' may not be supported.")
        print(f"Supported formats: {', '.join(sorted(supported_formats))}")
        print("Attempting to transcribe anyway...")

    print(f"✓ Audio file validated: {audio_path.name}")
    return audio_path


def save_transcription(transcription, output_file="transcript.txt"):
    """Save the transcription to a UTF-8 text file."""
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(transcription)
        print(f"✓ Transcription saved to: {output_file}")
    except Exception as e:
        print(f"✗ Error saving transcription: {e}")
        sys.exit(1)


def main():
    print("=" * 60)
    print("Hebrew Audio Transcription (offline)")
    print("=" * 60)

    if len(sys.argv) != 2:
        print("\n✗ Error: Incorrect usage")
        print("\nUsage: python3 transcribe.py <audio_file_path>")
        print("\nExample:")
        print("  python3 transcribe.py my_audio.wav")
        print("  python3 transcribe.py recordings/lecture.mp3")
        sys.exit(1)

    audio_path = validate_audio_file(sys.argv[1])

    try:
        model = engine.load_model(on_status=print)
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        sys.exit(1)

    print(f"\n🎤 Transcribing: {audio_path.name} — please wait")
    try:
        transcription = engine.transcribe(
            model,
            str(audio_path),
            on_progress=lambda n: print(f"  Processed {n} segments...") if n % 10 == 0 else None,
        )
    except Exception as e:
        print(f"✗ Error during transcription: {e}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("TRANSCRIPTION:")
    print("=" * 60)
    print(transcription)
    print("=" * 60)

    save_transcription(transcription)
    print("\n✓ All done!")


if __name__ == "__main__":
    main()
