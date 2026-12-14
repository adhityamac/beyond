"""Speech synthesis and playback pipeline for Beyond."""

from __future__ import annotations

import asyncio
import concurrent.futures
import queue
import subprocess  # noqa: F401 - kept for monkeypatching in tests
import threading
from pathlib import Path
from typing import Callable, Iterable

import edge_tts  # noqa: F401 - kept for monkeypatching in tests
import miniaudio  # noqa: F401 - kept for monkeypatching in tests
import numpy as np
import sounddevice as sd  # noqa: F401 - kept for monkeypatching in tests

from beyond.voice_stream import SentenceSplitter, split_sentences
from beyond.voice_synth import (
    AudioData,
    _default_play,
    _default_stop,
    clean_for_speech,
    run_speaker_event_loop,
    synth_edge_sync,
    synthesize_local_neural,
    synthesize_sapi,
)

__all__ = [
    "AudioData",
    "SentenceSplitter",
    "Speaker",
    "split_sentences",
    "synthesize_local_neural",
    "synthesize_sapi",
]

_VALID_TTS_ENGINES = ("auto", "local", "edge", "sapi")


class Speaker:
    """Overlapped TTS synthesis and audio playback with generation-counter interrupts."""

    def __init__(
        self,
        voice: str = "en-GB-RyanNeural",
        tts_rate: str = "+5%",
        name: str = "Beyond",
        synth_fn: Callable[[str], AudioData | None] | None = None,
        play_fn: Callable[[np.ndarray, int], None] | None = None,
        stop_fn: Callable[[], None] | None = None,
        tts_engine: str = "auto",
        local_tts_model: Path | None = None,
        local_tts_voices: Path | None = None,
    ) -> None:
        if tts_engine not in _VALID_TTS_ENGINES:
            raise ValueError(
                f"Invalid tts_engine {tts_engine!r}; expected one of {_VALID_TTS_ENGINES}"
            )
        self.voice = voice
        self.tts_rate = tts_rate
        self.name = name
        self.tts_engine = tts_engine
        self.local_tts_model = Path(local_tts_model) if local_tts_model is not None else None
        self.local_tts_voices = Path(local_tts_voices) if local_tts_voices is not None else None
        self._synth_fn = synth_fn
        self._play_fn = play_fn or _default_play
        self._stop_fn = stop_fn or _default_stop

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._gen_id = 0
        self._pending = 0
        self._closed = False
        self._active_future: concurrent.futures.Future[bytes] | None = None

        self._text_q: queue.Queue[tuple[int, str] | None] = queue.Queue()
        self._audio_q: queue.Queue[tuple[int, AudioData | None] | None] = queue.Queue()

        self._loop = asyncio.new_event_loop()
        self._loop_ready = threading.Event()
        self._loop_thread = threading.Thread(
            target=run_speaker_event_loop,
            args=(self._loop, self._loop_ready),
            name="speaker-asyncio",
            daemon=True,
        )
        self._loop_thread.start()
        self._loop_ready.wait(timeout=5.0)

        self._synth_thread = threading.Thread(
            target=self._synth_loop, name="speaker-synth", daemon=True
        )
        self._play_thread = threading.Thread(
            target=self._play_loop, name="speaker-play", daemon=True
        )
        self._synth_thread.start()
        self._play_thread.start()

    def _is_closed(self) -> bool:
        with self._lock:
            return self._closed

    def current_generation(self) -> int:
        """Return the active speech generation ID."""
        with self._lock:
            return self._gen_id

    def is_interrupted(self, gen_id: int) -> bool:
        """Return True if an interrupt occurred since ``gen_id`` was captured."""
        with self._lock:
            return gen_id != self._gen_id

    def _enqueue(self, text: str, gen: int) -> bool:
        """Queue ``text`` only if ``gen`` is still active and speaker is open."""
        with self._cond:
            if self._closed or gen != self._gen_id:
                return False
            self._pending += 1
            self._text_q.put((gen, text))
            return True

    def say(self, text: str) -> int:
        """Queue ``text`` for synthesis and playback under the current generation."""
        print(f"{self.name}: {text}")
        with self._cond:
            if self._closed:
                return self._gen_id
            gen = self._gen_id
            self._pending += 1
            self._text_q.put((gen, text))
            return gen

    def say_stream(self, chunks: Iterable[str], *, min_chars: int = 4) -> int:
        """Stream text chunks, queuing each completed sentence as it arrives.

        Stops consuming/queuing immediately if ``interrupt()`` or ``close()``
        advances the generation ID. Returns the generation ID captured at start.
        """
        with self._cond:
            gen = self._gen_id
            if self._closed:
                return gen

        splitter = SentenceSplitter(min_chars=min_chars)
        for chunk in chunks:
            if self.is_interrupted(gen) or self._is_closed():
                return gen
            for sentence in splitter.feed(chunk):
                if not self._enqueue(sentence, gen):
                    return gen
                print(f"{self.name}: {sentence}")

        if self.is_interrupted(gen) or self._is_closed():
            return gen
        tail = splitter.flush()
        if tail and self._enqueue(tail, gen):
            print(f"{self.name}: {tail}")
        return gen

    def interrupt(self) -> None:
        """Invalidate queued/playing audio and advance the generation counter."""
        with self._cond:
            self._gen_id += 1
            active_fut = self._active_future
            self._cond.notify_all()
        if active_fut is not None:
            active_fut.cancel()
        self._stop_fn()

    def wait_idle(self, timeout: float | None = None) -> bool:
        """Block until all queued speech finishes or is skipped, or ``timeout`` expires."""
        with self._cond:
            if self._pending == 0:
                return True
            return self._cond.wait_for(lambda: self._pending == 0, timeout=timeout)

    def close(self) -> None:
        """Stop worker threads and the persistent asyncio event loop cleanly."""
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._gen_id += 1
            active_fut = self._active_future
            self._cond.notify_all()

        if active_fut is not None:
            active_fut.cancel()
        try:
            self._stop_fn()
        except Exception:
            pass

        self._text_q.put(None)
        current = threading.current_thread()
        if current is not self._synth_thread:
            self._synth_thread.join(timeout=2.0)

        self._audio_q.put(None)
        if current is not self._play_thread:
            self._play_thread.join(timeout=2.0)

        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if current is not self._loop_thread:
            self._loop_thread.join(timeout=2.0)

    def __enter__(self) -> Speaker:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _done(self) -> None:
        with self._cond:
            self._pending = max(0, self._pending - 1)
            if self._pending == 0:
                self._cond.notify_all()

    def _set_active_future(self, fut: concurrent.futures.Future[bytes] | None) -> None:
        with self._lock:
            self._active_future = fut

    def _is_stale(self, gen: int) -> bool:
        return self.is_interrupted(gen) or self._is_closed()

    def _default_synth(self, text: str, gen: int) -> AudioData | None:
        cleaned = clean_for_speech(text)
        if not cleaned or self._is_stale(gen):
            return None
        if self.tts_engine == "sapi":
            return synthesize_sapi(cleaned)

        if self.tts_engine in ("local", "auto") and (
            self.tts_engine == "local" or self.local_tts_model is not None
        ):
            try:
                audio = synthesize_local_neural(
                    cleaned, model_path=self.local_tts_model, voices_path=self.local_tts_voices
                )
            except Exception as exc:
                print(f"[local tts error] {exc}")
                audio = None
            if self._is_stale(gen):
                return None
            if audio is not None:
                return audio

        if self.tts_engine in ("edge", "auto"):
            audio, cancelled = synth_edge_sync(
                cleaned, self.voice, self.tts_rate, self._loop,
                lambda: self._is_stale(gen), self._set_active_future,
            )
            if cancelled or self._is_stale(gen):
                return None
            if audio is not None:
                return audio

        return None if self._is_stale(gen) else synthesize_sapi(cleaned)

    def _synth_loop(self) -> None:
        while True:
            item = self._text_q.get()
            if item is None:
                break
            gen, text = item
            if self.is_interrupted(gen) or self._is_closed():
                self._done()
                continue

            audio: AudioData | None = None
            try:
                if self._synth_fn is not None:
                    audio = self._synth_fn(text)
                else:
                    audio = self._default_synth(text, gen)
            except Exception as exc:
                print(f"[tts error] {exc}")
                audio = None

            if self.is_interrupted(gen) or self._is_closed():
                self._done()
                continue
            self._audio_q.put((gen, audio))

    def _play_loop(self) -> None:
        while True:
            item = self._audio_q.get()
            if item is None:
                break
            gen, audio = item
            try:
                if audio is not None and not self.is_interrupted(gen) and not self._is_closed():
                    self._play_fn(*audio)
            except Exception as exc:
                print(f"[tts play error] {exc}")
            finally:
                self._done()
