"""Microphone capture, wake-word detection, and Whisper transcription for Beyond."""

from __future__ import annotations

import collections
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

import keyboard
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

from beyond.core.events import EventBus
from beyond.core.text import is_wake, strip_wake_prefix
from beyond.core.types import Audio
from beyond.ports import STT
from beyond.vad import VoiceActivityDetector, rms
from beyond.voice_barge import BargeInGate, create_aec, drain
from beyond.voice_partial import PartialEmitter

__all__ = [
    "BargeInGate", "SpeechInput", "beep", "calibrate", "collect_until_silence",
    "create_aec", "drain", "record_held", "rms", "transcribe",
]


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


_SILENCE_HALLUCINATIONS = frozenset({
    "and", "the", "you", "bye", "so", "but", "or", "um", "uh", "hmm", "hm",
    "oh", "ah", "thank you", "thanks", "thanks for watching",
})


def _is_hallucination(text: str) -> bool:
    """Return True for obvious Whisper silence hallucinations (e.g. 'Bye. Bye. Bye.', 'and')."""
    tokens = re.findall(r"[a-z0-9']+", text.lower())
    if not tokens:
        return True
    phrase = " ".join(tokens)
    if phrase in _SILENCE_HALLUCINATIONS:
        return True
    if len(tokens) >= 3 and len(set(tokens)) == 1:
        return True
    if len(tokens) >= 6 and len(set(tokens)) <= 2 and tokens[0] == tokens[2] == tokens[4]:
        return True
    return False


def transcribe(
    model: Any, audio: np.ndarray | None, sample_rate: int = 16000, beam: int = 1, **kw: Any
) -> str:
    """Transcribe ``audio`` using ``model`` if at least 0.4s long."""
    if audio is None or len(audio) < sample_rate * 0.4:
        return ""
    if model is None:
        raise RuntimeError("STT model is not loaded")
    segs, _ = model.transcribe(
        audio, vad_filter=True, beam_size=beam,
        condition_on_previous_text=False, no_speech_threshold=0.6, **kw,
    )
    kept = [
        s.text.strip()
        for s in segs
        if getattr(s, "no_speech_prob", 0.0) <= 0.55
        and getattr(s, "avg_logprob", 0.0) >= -1.0
        and s.text.strip()
    ]
    text = " ".join(kept).strip()
    return "" if _is_hallucination(text) else text


def record_held(
    q: queue.Queue[np.ndarray],
    hotkey: str,
    is_pressed_fn: Callable[[str], bool] | None = None,
    on_blocks: Callable[[list[np.ndarray]], Any] | None = None,
) -> np.ndarray | None:
    """Record audio blocks from ``q`` while ``hotkey`` remains pressed."""
    pressed = is_pressed_fn or keyboard.is_pressed
    drain(q)
    blocks: list[np.ndarray] = []
    while pressed(hotkey):
        try:
            blocks.append(q.get(timeout=0.1))
            if on_blocks is not None:
                on_blocks(blocks)
        except queue.Empty:
            pass
    drain(q)
    return np.concatenate(blocks) if blocks else None


def collect_until_silence(
    q: queue.Queue[np.ndarray], speech_rms: float, max_duration: float = 15.0,
    no_speech_timeout: float = 5.0, silence_blocks: int = 12, vad: VoiceActivityDetector | None = None,
    on_blocks: Callable[[list[np.ndarray]], Any] | None = None,
) -> np.ndarray | None:
    """Collect speech after wake detection until silence hysteresis or timeout."""
    if vad is not None:
        vad.reset()
    blocks: list[np.ndarray] = []
    heard, quiet, start = False, 0, time.monotonic()

    while time.monotonic() - start < max_duration:
        try:
            blk = q.get(timeout=0.2)
        except queue.Empty:
            if not heard and time.monotonic() - start > no_speech_timeout:
                return None
            continue
        blocks.append(blk)
        is_active = vad.is_speech(blk, rms_threshold=speech_rms)[0] if vad is not None else rms(blk) > speech_rms
        if is_active:
            heard, quiet = True, 0
        else:
            quiet += 1
        if heard and on_blocks is not None:
            on_blocks(blocks)
        if heard and quiet >= silence_blocks:
            break
        if not heard and time.monotonic() - start > no_speech_timeout:
            return None
    return np.concatenate(blocks) if heard else None


class SpeechInput:
    """Push-to-talk and wake-word audio capture with Whisper transcription."""

    def __init__(
        self, stt_size: str = "small.en", wake_word: str = "beyond", wake_enabled: bool = True,
        hotkey: str = "f9", sample_rate: int = 16000, speech_rms: float | None = None,
        stt_model: Any = None, wake_model: Any = None, on_state: Callable[[str], None] | None = None,
        vad_model_path: Path | None = None, vad_threshold: float = 0.5,
        vad: VoiceActivityDetector | None = None, on_level: Callable[[float], None] | None = None,
        stt: STT | None = None, aec: Any = None, aec_enabled: bool = True,
        barge_in_enabled: bool = True, barge_in_threshold: float = 0.85,
        barge_in_guard_s: float = 0.35, barge_in_min_blocks: int = 2,
        on_barge_in: Callable[[], None] | None = None, speaker: Any = None,
        require_aec: bool = True, on_partial: Callable[[str], None] | None = None,
        bus: EventBus | None = None, partial_interval_s: float = 0.6,
    ) -> None:
        self.stt_size, self.wake_word, self.wake_enabled = stt_size, wake_word, wake_enabled
        self.hotkey, self.sample_rate = hotkey, sample_rate
        self.speech_rms: float | None = float(speech_rms) if speech_rms is not None and speech_rms > 0 else None
        self.stt_model, self.wake_model, self.stt = stt_model, wake_model, stt
        self.on_state, self.on_level = on_state, on_level
        self._muted = threading.Event()
        self.vad: VoiceActivityDetector = vad or VoiceActivityDetector(model_path=vad_model_path, threshold=vad_threshold, sample_rate=sample_rate)
        self.aec = aec if aec is not None else (create_aec(sample_rate) if aec_enabled else None)
        self.barge_in_gate = BargeInGate(
            self.vad, self.aec, on_barge_in=on_barge_in, speaker=speaker,
            barge_in_enabled=barge_in_enabled, require_aec=require_aec,
            vad_threshold=barge_in_threshold, guard_window_s=barge_in_guard_s, min_speech_blocks=barge_in_min_blocks,
        )
        self.partial_emitter = PartialEmitter(
            lambda a: self._transcribe_audio(a, beam=1),
            on_partial=on_partial, bus=bus, interval_s=partial_interval_s, min_samples=int(sample_rate * 0.4),
        )

    def set_muted(self, muted: bool) -> None:
        """Pause or resume microphone capture (Mic Mute, distinct from DND)."""
        if muted:
            self._muted.set()
            self._emit_state("idle")
        else:
            self._muted.clear()

    def is_muted(self) -> bool:
        """Return True when Mic Mute is active."""
        return self._muted.is_set()

    def set_speaking(self, speaking: bool) -> None:
        """Notify the barge-in gate whether TTS playback is currently active."""
        self.barge_in_gate.notify_tts_start() if speaking else self.barge_in_gate.notify_tts_stop()

    def _emit_state(self, state: str) -> None:
        if self.on_state is not None:
            try:
                self.on_state(state)
            except Exception:
                pass

    def _open_stream(self, q: queue.Queue[np.ndarray]) -> sd.InputStream:
        def on_audio(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            arr = indata[:, 0] if getattr(indata, "ndim", 1) > 1 else indata
            copied = arr.copy()
            q.put(copied)
            if self.on_level is not None:
                try:
                    self.on_level(min(1.0, rms(copied) * 10.0))
                except Exception:
                    pass

        try:
            return sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32", blocksize=max(1, self.sample_rate // 10), callback=on_audio)
        except Exception as exc:
            raise RuntimeError(f"Failed to open audio input device: {exc}") from exc

    def _collect_followup(self, no_speech_timeout: float = 5.0) -> np.ndarray | None:
        if self._muted.is_set():
            return None
        threshold = self.speech_rms if self.speech_rms is not None else self.calibrate()
        q: queue.Queue[np.ndarray] = queue.Queue()
        stream = self._open_stream(q)
        self.partial_emitter.reset()
        self._emit_state("listening")
        try:
            with stream:
                return collect_until_silence(
                    q, speech_rms=threshold, no_speech_timeout=no_speech_timeout,
                    vad=self.vad, on_blocks=self.partial_emitter.maybe_emit,
                )
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Audio input stream failed: {exc}") from exc
        finally:
            self._emit_state("idle")

    def load_models(self) -> None:
        """Load faster-whisper models for main STT and optional wake-word detection."""
        if self.stt is None and self.stt_model is None:
            self.stt_model = WhisperModel(self.stt_size, device="cpu", compute_type="int8")
        if self.wake_enabled and self.wake_model is None:
            self.wake_model = WhisperModel("tiny.en", device="cpu", compute_type="int8")

    def calibrate(self) -> float:
        """Calibrate or return the configured speech RMS threshold."""
        self.speech_rms = calibrate(self.sample_rate, configured_rms=self.speech_rms)
        return self.speech_rms

    def _capture_wake(
        self, ring: collections.deque[np.ndarray], q: queue.Queue[np.ndarray], threshold: float
    ) -> np.ndarray | None:
        if self.wake_model is None:
            return None
        heard = transcribe(
            self.wake_model, np.concatenate(list(ring)),
            sample_rate=self.sample_rate, language="en",
        )
        if not is_wake(heard, self.wake_word):
            return None
        self._emit_state("listening")
        queued: list[np.ndarray] = []
        while True:
            try:
                queued.append(q.get_nowait())
            except queue.Empty:
                break
        captured = list(ring) + queued
        tail = captured[-6:]
        if tail and self.vad.is_speech(np.concatenate(tail), rms_threshold=threshold)[0]:
            self.partial_emitter.reset()
            trailing = collect_until_silence(
                q, speech_rms=threshold, no_speech_timeout=1.2, vad=self.vad, on_blocks=self.partial_emitter.maybe_emit,
            )
            if trailing is not None:
                captured.append(trailing)
        return np.concatenate(captured)

    def listen_once(self) -> tuple[np.ndarray | None, str]:
        """Wait for push-to-talk or wake word, then return ``(audio, trigger)``."""
        threshold = self.speech_rms if self.speech_rms is not None else self.calibrate()
        q: queue.Queue[np.ndarray] = queue.Queue()
        ring: collections.deque[np.ndarray] = collections.deque(maxlen=25)
        last_check: float | None = None
        stream = self._open_stream(q)

        try:
            with stream:
                while True:
                    try:
                        blk = q.get(timeout=0.1)
                    except queue.Empty:
                        blk = None
                    if self._muted.is_set():
                        continue
                    if keyboard.is_pressed(self.hotkey):
                        self._emit_state("listening")
                        beep(self.sample_rate)
                        self.partial_emitter.reset()
                        return record_held(q, self.hotkey, on_blocks=self.partial_emitter.maybe_emit), "hotkey"
                    if blk is not None and self.barge_in_gate.is_active():
                        self.barge_in_gate.process_block(blk, speech_rms=threshold)
                    if blk is None or not self.wake_enabled:
                        continue
                    ring.append(blk)
                    now = time.monotonic()
                    if len(ring) >= 10 and (last_check is None or now - last_check > 0.8) and self.vad.is_speech(np.concatenate(list(ring)[-6:]), rms_threshold=threshold)[0]:
                        last_check = now
                        captured = self._capture_wake(ring, q, threshold)
                        if captured is not None:
                            return captured, "wake"
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Audio input stream failed: {exc}") from exc
        finally:
            self._emit_state("idle")

    def _transcribe_audio(self, audio: np.ndarray | None, *, beam: int = 3) -> str:
        if self.stt is not None:
            payload = Audio(samples=audio, sample_rate=self.sample_rate) if audio is not None else None
            return self.stt.transcribe(payload, language="en")
        if self.stt_model is None and beam == 1:
            return ""
        return transcribe(self.stt_model, audio, sample_rate=self.sample_rate, beam=beam, language="en")

    def listen_text(self) -> str:
        """Capture one utterance and transcribe it with the configured STT backend."""
        if self.stt is None and self.stt_model is None:
            raise RuntimeError("STT model is not loaded; call load_models() first.")
        audio, trigger = self.listen_once()
        text = self._transcribe_audio(audio)
        final = text if trigger != "wake" else strip_wake_prefix(text, self.wake_word)
        if trigger == "wake" and not final:
            beep(self.sample_rate)
            final = self.listen_followup(no_speech_timeout=5.0)
        self.partial_emitter.emit_final(final)
        return final

    def listen_followup(self, no_speech_timeout: float = 6.0) -> str:
        """Open a brief follow-up listening window without wake word or hotkey."""
        if self.stt is None and self.stt_model is None:
            raise RuntimeError("STT model is not loaded; call load_models() first.")
        follow = self._collect_followup(no_speech_timeout=no_speech_timeout)
        return strip_wake_prefix(self._transcribe_audio(follow), self.wake_word) if follow is not None else ""
