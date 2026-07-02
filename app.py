#!/usr/bin/env python3
"""
Hebrew Transcriber — mic-first desktop app.

Press the mic, speak Hebrew, press again — get a punctuated transcript.
Fully offline after the one-time model download. Works on macOS and Windows.

Installation:
    pip install -r requirements.txt

Usage:
    python3 app.py
"""

import threading
import time
import traceback

import flet as ft
import numpy as np
import sounddevice as sd

import engine


class Recorder:
    """Microphone recorder capturing 16 kHz mono float32 audio."""

    def __init__(self):
        self._chunks = []
        self._stream = None

    def start(self):
        self._chunks = []
        self._stream = sd.InputStream(
            samplerate=engine.SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()

    def _callback(self, indata, frames, time_info, status):
        self._chunks.append(indata.copy())

    def stop(self):
        """Stop recording and return the captured audio as a 1-D float32 array."""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if not self._chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(self._chunks)[:, 0]


class TranscriberApp:
    IDLE, LOADING, RECORDING, TRANSCRIBING = range(4)

    def __init__(self, page: ft.Page):
        self.page = page
        self.model = None
        self.state = self.IDLE
        self.recorder = Recorder()
        self.record_started_at = 0.0

        page.title = "Hebrew Transcriber"
        page.window.width = 560
        page.window.height = 760
        page.window.min_width = 460
        page.window.min_height = 600
        page.padding = 0
        page.bgcolor = "#f8fafc"

        self.build_ui()
        # Warm the model in the background so the first recording is instant
        page.run_thread(self.preload_model)

    # ---------- UI ----------

    def build_ui(self):
        self.mic_icon = ft.Icon(ft.Icons.MIC, size=56, color=ft.Colors.WHITE)
        self.mic_button = ft.Container(
            content=self.mic_icon,
            width=120,
            height=120,
            border_radius=60,
            bgcolor="#4f46e5",
            alignment=ft.alignment.center,
            ink=True,
            on_click=self.on_mic_click,
            tooltip="Press and speak Hebrew",
            shadow=ft.BoxShadow(blur_radius=18, color="#c7d2fe"),
        )

        self.status_text = ft.Text(
            "Loading model…", size=15, color="#64748b", text_align=ft.TextAlign.CENTER
        )
        self.timer_text = ft.Text("", size=22, weight=ft.FontWeight.BOLD, color="#dc2626")
        self.spinner = ft.ProgressRing(width=18, height=18, stroke_width=2, visible=True)

        self.transcript = ft.TextField(
            multiline=True,
            min_lines=8,
            expand=True,
            rtl=True,
            text_size=18,
            hint_text="התמלול יופיע כאן…",
            border_radius=12,
            border_color="#e2e8f0",
            bgcolor=ft.Colors.WHITE,
        )

        self.copy_btn = ft.OutlinedButton(
            "Copy", icon=ft.Icons.COPY, on_click=self.on_copy, disabled=True
        )
        self.save_btn = ft.OutlinedButton(
            "Save", icon=ft.Icons.SAVE_ALT, on_click=self.on_save, disabled=True
        )
        self.clear_btn = ft.OutlinedButton(
            "Clear", icon=ft.Icons.DELETE_OUTLINE, on_click=self.on_clear, disabled=True
        )
        self.file_btn = ft.TextButton(
            "Transcribe an audio file…", icon=ft.Icons.AUDIO_FILE, on_click=self.on_pick_file
        )

        self.open_picker = ft.FilePicker(on_result=self.on_file_picked)
        self.save_picker = ft.FilePicker(on_result=self.on_save_path_picked)
        self.page.overlay.extend([self.open_picker, self.save_picker])

        self.page.add(
            ft.Container(
                padding=ft.padding.symmetric(horizontal=28, vertical=24),
                expand=True,
                content=ft.Column(
                    horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                    spacing=14,
                    controls=[
                        ft.Text(
                            "🎤 Hebrew Transcriber",
                            size=24,
                            weight=ft.FontWeight.BOLD,
                            color="#1e293b",
                        ),
                        self.mic_button,
                        self.timer_text,
                        ft.Row(
                            alignment=ft.MainAxisAlignment.CENTER,
                            spacing=8,
                            controls=[self.spinner, self.status_text],
                        ),
                        self.transcript,
                        ft.Row(
                            alignment=ft.MainAxisAlignment.CENTER,
                            spacing=10,
                            controls=[self.copy_btn, self.save_btn, self.clear_btn],
                        ),
                        self.file_btn,
                    ],
                ),
            )
        )

    def set_status(self, message, spinning=False, color="#64748b"):
        self.status_text.value = message
        self.status_text.color = color
        self.spinner.visible = spinning
        self.page.update()

    def set_mic_style(self, recording):
        if recording:
            self.mic_button.bgcolor = "#dc2626"
            self.mic_icon.name = ft.Icons.STOP
            self.mic_button.tooltip = "Press to stop"
        else:
            self.mic_button.bgcolor = "#4f46e5"
            self.mic_icon.name = ft.Icons.MIC
            self.mic_button.tooltip = "Press and speak Hebrew"
        self.page.update()

    # ---------- Model ----------

    def preload_model(self):
        self.state = self.LOADING
        try:
            self.model = engine.load_model(
                on_status=lambda m: self.set_status(m, spinning=True)
            )
            self.set_status("Ready — press the mic and speak", color="#16a34a")
        except Exception as exc:
            traceback.print_exc()
            self.set_status(f"Model failed to load: {exc}", color="#dc2626")
        finally:
            self.state = self.IDLE

    # ---------- Recording ----------

    def on_mic_click(self, e):
        if self.state == self.RECORDING:
            self.stop_and_transcribe()
        elif self.state == self.IDLE and self.model is not None:
            self.start_recording()
        elif self.model is None:
            self.set_status("Model is still loading — one moment…", spinning=True)

    def start_recording(self):
        try:
            self.recorder.start()
        except Exception as exc:
            traceback.print_exc()
            self.set_status(f"Microphone error: {exc}", color="#dc2626")
            return
        self.state = self.RECORDING
        self.record_started_at = time.time()
        self.set_mic_style(recording=True)
        self.set_status("Recording — press again to stop", color="#dc2626")
        self.page.run_thread(self.tick_timer)

    def tick_timer(self):
        while self.state == self.RECORDING:
            elapsed = int(time.time() - self.record_started_at)
            self.timer_text.value = f"{elapsed // 60}:{elapsed % 60:02d}"
            self.page.update()
            time.sleep(0.5)
        self.timer_text.value = ""
        self.page.update()

    def stop_and_transcribe(self):
        audio = self.recorder.stop()
        self.state = self.TRANSCRIBING
        self.set_mic_style(recording=False)

        if audio.size < engine.SAMPLE_RATE // 2:  # under half a second
            self.state = self.IDLE
            self.set_status("Recording too short — try again", color="#d97706")
            return

        self.page.run_thread(lambda: self.run_transcription(audio))

    # ---------- Transcription ----------

    def run_transcription(self, audio):
        self.set_status("Transcribing…", spinning=True)
        try:
            text = engine.transcribe(
                self.model,
                audio,
                on_progress=lambda n: self.set_status(
                    f"Transcribing… {n} segment{'s' if n > 1 else ''}", spinning=True
                ),
            )
            if not text:
                self.set_status("No speech detected — try again", color="#d97706")
            else:
                self.transcript.value = text
                for btn in (self.copy_btn, self.save_btn, self.clear_btn):
                    btn.disabled = False
                self.set_status("Done — press the mic to record again", color="#16a34a")
        except Exception as exc:
            traceback.print_exc()
            self.set_status(f"Transcription failed: {exc}", color="#dc2626")
        finally:
            self.state = self.IDLE
            self.page.update()

    # ---------- File mode ----------

    def on_pick_file(self, e):
        if self.state in (self.RECORDING, self.TRANSCRIBING):
            return
        self.open_picker.pick_files(
            allow_multiple=False,
            allowed_extensions=[
                "wav", "mp3", "m4a", "flac", "ogg", "opus", "webm", "mp4", "aiff"
            ],
        )

    def on_file_picked(self, e: ft.FilePickerResultEvent):
        if not e.files:
            return
        path = e.files[0].path
        if self.model is None:
            self.set_status("Model is still loading — one moment…", spinning=True)
            return
        self.state = self.TRANSCRIBING
        self.page.run_thread(lambda: self.run_transcription(path))

    # ---------- Actions ----------

    def on_copy(self, e):
        if self.transcript.value:
            self.page.set_clipboard(self.transcript.value)
            self.set_status("Copied to clipboard ✓", color="#16a34a")

    def on_save(self, e):
        if self.transcript.value:
            self.save_picker.save_file(
                file_name="transcript.txt", allowed_extensions=["txt"]
            )

    def on_save_path_picked(self, e: ft.FilePickerResultEvent):
        if not e.path:
            return
        try:
            with open(e.path, "w", encoding="utf-8") as f:
                f.write(self.transcript.value or "")
            self.set_status("Saved ✓", color="#16a34a")
        except Exception as exc:
            self.set_status(f"Save failed: {exc}", color="#dc2626")

    def on_clear(self, e):
        self.transcript.value = ""
        for btn in (self.copy_btn, self.save_btn, self.clear_btn):
            btn.disabled = True
        self.set_status("Ready — press the mic and speak", color="#16a34a")


def main(page: ft.Page):
    TranscriberApp(page)


if __name__ == "__main__":
    ft.app(target=main)
