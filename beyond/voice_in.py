"""Microphone capture, wake-word detection, and Whisper transcription for Beyond."""

from __future__ import annotations

import collections
import difflib
import queue
import re
import time
from typing import Any, Callable

import keyboard
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

try:
    from beyond.text import is_wake
except ImportError:
    def is_wake(text: str, wake_word: str = "beyond") -> bool:
        """Return True if ``text`` contains a fuzzy match for ``wake_word``."""
        target = wake_word.lower().strip()
        if not target:
            return False
        words = re.findall(r"[a-z]+", text.lower())
        cands = words + [a + b for a, b in zip(words, words[1:])]
        return any(difflib.SequenceMatcher(None, w, target).ratio() >= 0.85 for w in cands)


def rms(x: np.ndarray) -> float:
    """Compute the root-mean-square amplitude of an audio array."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(arr))))


def drain(q: queue.Queue[Any]) -> None:
    """Discard all currently queued items without blocking."""
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            break


def beep(sample_rate: int = 16000) -> None:
    """Play a short 880 Hz acknowledgement tone."""
    t = np.linspace(0, 0.12, int(sample_rate * 0.12), False)
    tone = (0.25 * np.sin(2 * np.pi * 880 * t)).astype("float32")
    sd.play(tone, sample_rate)
    sd.wait()


def calibrate(sample_rate: int = 16000, configured_rms: float | None = None) -> float:
    """Return configured RMS threshold or measure ambient mic noise for 1 second."""
    if configured_rms is not None and configured_rms > 0:
        return float(configured_rms)

    print("Calibrating mic, stay quiet for a second...")
    try:
        rec = sd.rec(sample_rate, samplerate=sample_rate, channels=1, dtype="float32")
        sd.wait()
    except Exception as exc:
        raise RuntimeError(f"Audio input calibration failed: {exc}") from exc

    samples = rec[:, 0] if getattr(rec, "ndim", 1) > 1 else rec
    return max(0.012, rms(samples) * 3)


def transcribe(
    model: Any,
    audio: np.ndarray | None,
    sample_rate: int = 16000,
    beam: int = 1,
    **kw: Any,
) -> str:
    """Transcribe ``audio`` using ``model`` if at least 0.4s long."""
    if audio is None or len(audio) < sample_rate * 0.4:
        return ""
    if model is None:
        raise RuntimeError("STT model is not loaded")
    segs, _ = model.transcribe(audio, vad_filter=True, beam_size=beam, **kw)
    return " ".join(s.text.strip() for s in segs).strip()


def record_held(
    q: queue.Queue[np.ndarray],
    hotkey: str,
    is_pressed_fn: Callable[[str], bool] | None = None,
) -> np.ndarray | None:
    """Record audio blocks from ``q`` while ``hotkey`` remains pressed."""
    pressed = is_pressed_fn or keyboard.is_pressed
    drain(q)
    blocks: list[np.ndarray] = []
    while pressed(hotkey):
        try:
            blocks.append(q.get(timeout=0.1))
        except queue.Empty:
            pass
    drain(q)
    return np.concatenate(blocks) if blocks else None


def collect_until_silence(
    q: queue.Queue[np.ndarray],
    speech_rms: float,
    max_duration: float = 15.0,
    no_speech_timeout: float = 5.0,
    silence_blocks: int = 12,
) -> np.ndarray | None:
    """Collect speech after wake detection until silence hysteresis or timeout."""
    blocks: list[np.ndarray] = []
    heard = False
    quiet = 0
    start = time.monotonic()

    while time.monotonic() - start < max_duration:
        try:
            blk = q.get(timeout=0.2)
        except queue.Empty:
            if not heard and time.monotonic() - start > no_speech_timeout:
                return None
            continue

        blocks.append(blk)
        if rms(blk) > speech_rms:
            heard = True
            quiet = 0
        else:
            quiet += 1

        if heard and quiet >= silence_blocks:
            break
        if not heard and time.monotonic() - start > no_speech_timeout:
            return None

    return np.concatenate(blocks) if heard else None


class SpeechInput:
    """Push-to-talk and wake-word audio capture with Whisper transcription."""

    def __init__(
        self,
        stt_size: str = "small.en",
        wake_word: str = "beyond",
        wake_enabled: bool = True,
        hotkey: str = "f9",
        sample_rate: int = 16000,
        speech_rms: float | None = None,
        stt_model: Any = None,
        wake_model: Any = None,
    ) -> None:
        self.stt_size = stt_size
        self.wake_word = wake_word
        self.wake_enabled = wake_enabled
        self.hotkey = hotkey
        self.sample_rate = sample_rate
        self.speech_rms: float | None = (
            float(speech_rms) if speech_rms is not None and speech_rms > 0 else None
        )
        self.stt_model = stt_model
        self.wake_model = wake_model

    def load_models(self) -> None:
        """Load faster-whisper models for main STT and optional wake-word detection."""
        if self.stt_model is None:
            self.stt_model = WhisperModel(self.stt_size, device="cpu", compute_type="int8")
        if self.wake_enabled and self.wake_model is None:
            self.wake_model = WhisperModel("tiny.en", device="cpu", compute_type="int8")

    def calibrate(self) -> float:
        """Calibrate or return the configured speech RMS threshold."""
        self.speech_rms = calibrate(self.sample_rate, configured_rms=self.speech_rms)
        return self.speech_rms

    def listen_once(self) -> tuple[np.ndarray | None, str]:
        """Wait for push-to-talk or wake word, then return ``(audio, trigger)``."""
        threshold = self.speech_rms if self.speech_rms is not None else self.calibrate()

        q: queue.Queue[np.ndarray] = queue.Queue()
        ring: collections.deque[np.ndarray] = collections.deque(maxlen=25)
        last_check: float | None = None

        def on_audio(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            arr = indata[:, 0] if getattr(indata, "ndim", 1) > 1 else indata
            q.put(arr.copy())

        try:
            stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=max(1, self.sample_rate // 10),
                callback=on_audio,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to open audio input device: {exc}") from exc

        try:
            with stream:
                while True:
                    try:
                        blk = q.get(timeout=0.1)
                    except queue.Empty:
                        blk = None

                    if keyboard.is_pressed(self.hotkey):
                        return record_held(q, self.hotkey), "hotkey"

                    if blk is None or not self.wake_enabled:
                        continue

                    ring.append(blk)
                    now = time.monotonic()
                    if (
                        len(ring) >= 10
                        and (last_check is None or now - last_check > 0.8)
                        and rms(np.concatenate(list(ring)[-6:])) > threshold
                    ):
                        last_check = now
                        if self.wake_model is not None:
                            prompt = f"Hey {self.wake_word.capitalize()}."
                            heard = transcribe(
                                self.wake_model,
                                np.concatenate(list(ring)),
                                sample_rate=self.sample_rate,
                                language="en",
                                initial_prompt=prompt,
                            )
                            if is_wake(heard, self.wake_word):
                                beep(self.sample_rate)
                                drain(q)
                                return collect_until_silence(q, speech_rms=threshold), "wake"
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Audio input stream failed: {exc}") from exc

    def listen_text(self) -> str:
        """Capture one utterance and transcribe it with the loaded STT model."""
        if self.stt_model is None:
            raise RuntimeError("STT model is not loaded; call load_models() first.")
        audio, _ = self.listen_once()
        text = transcribe(
            self.stt_model,
            audio,
            sample_rate=self.sample_rate,
            beam=3,
            language="en",
        )
        if text:
            print(f"You: {text}")
        return text
