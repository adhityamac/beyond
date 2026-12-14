"""Speech synthesis and playback pipeline for Beyond."""

from __future__ import annotations

import asyncio
import concurrent.futures
import queue
import threading
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
import numpy as np
import sounddevice as sd  # noqa: F401 - kept for monkeypatching in tests

from beyond.core.text import clean_for_speech
from beyond.ports import TTS
from beyond.tts_synth import (
    AudioData,
    decode_edge_mp3,
    fetch_edge_audio,
    synthesize_local_neural,
    synthesize_sapi,
)
from beyond.core.text import clean_for_speech
from beyond.voice_stream import SentenceSplitter, split_sentences

__all__ = [
    "AudioData",
    "SentenceSplitter",
    "Speaker",
    "split_sentences",
    "synthesize_local_neural",
    "synthesize_sapi",
]

_VALID_TTS_ENGINES = ("auto", "local", "edge", "sapi")


def _default_play(audio: np.ndarray, sample_rate: int) -> None:
    sd.play(audio, sample_rate)
    sd.wait()


def _default_stop() -> None:
    try:
        sd.stop()
    except Exception:
        pass
class Speaker:
    """Overlapped TTS synthesis and audio playback with generation-counter interrupts."""

    def __init__(
        self, voice: str = "en-GB-RyanNeural", tts_rate: str = "+5%", name: str = "Beyond",
        synth_fn: Callable[[str], AudioData | None] | None = None,
        play_fn: Callable[[np.ndarray, int], None] | None = None,
        stop_fn: Callable[[], None] | None = None, tts_engine: str = "auto",
        local_tts_model: Path | None = None, local_tts_voices: Path | None = None,
        tts_backends: Sequence[TTS] | None = None,
    ) -> None:
        if tts_engine not in _VALID_TTS_ENGINES:
            raise ValueError(f"Invalid tts_engine {tts_engine!r}; expected one of {_VALID_TTS_ENGINES}")
        self.voice = voice
        self.tts_rate = tts_rate
        self.name = name
        self.tts_engine = tts_engine
        self.local_tts_model = Path(local_tts_model) if local_tts_model is not None else None
        self.local_tts_voices = Path(local_tts_voices) if local_tts_voices is not None else None
        self._synth_fn = synth_fn
        self._play_fn = play_fn or _default_play
        self._stop_fn = stop_fn or _default_stop
        self._backends: list[TTS] | None = list(tts_backends) if tts_backends is not None else None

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
        self._loop_thread = threading.Thread(target=self._run_event_loop, name="speaker-asyncio", daemon=True)
        self._loop_thread.start()
        self._loop_ready.wait(timeout=5.0)
        self._synth_thread = threading.Thread(target=self._synth_loop, name="speaker-synth", daemon=True)
        self._play_thread = threading.Thread(target=self._play_loop, name="speaker-play", daemon=True)
        self._synth_thread.start()
        self._play_thread.start()

    def _run_event_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.call_soon(self._loop_ready.set)
        try:
            self._loop.run_forever()
        finally:
            pending_tasks = asyncio.all_tasks(self._loop)
            for task in pending_tasks:
                task.cancel()
            if pending_tasks:
                self._loop.run_until_complete(asyncio.gather(*pending_tasks, return_exceptions=True))
            self._loop.close()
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
        """Stream text chunks, queuing each completed sentence as it arrives."""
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

    def _cancel_inflight(self, active_fut: concurrent.futures.Future[bytes] | None) -> None:
        if active_fut is not None:
            active_fut.cancel()
        for backend in self._backends or ():
            cancel_fn = getattr(backend, "cancel", None)
            if callable(cancel_fn):
                try:
                    cancel_fn()
                except Exception:
                    pass

    def interrupt(self) -> None:
        """Invalidate queued/playing audio and advance the generation counter."""
        with self._cond:
            self._gen_id += 1
            active_fut = self._active_future
            self._cond.notify_all()
        self._cancel_inflight(active_fut)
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

        self._cancel_inflight(active_fut)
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

    def _synth_edge(self, cleaned: str, gen: int) -> tuple[AudioData | None, bool]:
        try:
            fut = asyncio.run_coroutine_threadsafe(
                fetch_edge_audio(cleaned, self.voice, self.tts_rate), self._loop
            )
            with self._lock:
                if gen != self._gen_id or self._closed:
                    fut.cancel()
                    return None, True
                self._active_future = fut
            try:
                mp3_bytes = fut.result()
            finally:
                with self._lock:
                    if self._active_future is fut:
                        self._active_future = None
            if self.is_interrupted(gen) or self._is_closed():
                return None, True
            if not mp3_bytes:
                raise RuntimeError("edge-tts returned empty audio")
            return decode_edge_mp3(mp3_bytes), False
        except concurrent.futures.CancelledError:
            return None, True
        except Exception as exc:
            if self.is_interrupted(gen) or self._is_closed():
                return None, True
            print(f"[tts error] {exc}; falling back to SAPI")
            return None, False

    def _synth_via_backends(self, cleaned: str, gen: int) -> AudioData | None:
        assert self._backends is not None
        for backend in self._backends:
            if self.is_interrupted(gen) or self._is_closed():
                return None
            try:
                if not backend.available():
                    continue
                audio = backend.synth(cleaned)
            except Exception as exc:
                print(f"[tts error] {getattr(backend, 'name', 'tts')}: {exc}")
                continue
            if self.is_interrupted(gen) or self._is_closed():
                return None
            if audio is not None:
                return np.asarray(audio.samples), int(audio.sample_rate)
        return None

    def _default_synth(self, text: str, gen: int) -> AudioData | None:
        cleaned = clean_for_speech(text)
        if not cleaned or self.is_interrupted(gen) or self._is_closed():
            return None
        if self._backends is not None:
            return self._synth_via_backends(cleaned, gen)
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
            if self.is_interrupted(gen) or self._is_closed():
                return None
            if audio is not None:
                return audio
        if self.tts_engine in ("edge", "auto"):
            audio, cancelled = self._synth_edge(cleaned, gen)
            if cancelled or self.is_interrupted(gen) or self._is_closed():
                return None
            if audio is not None:
                return audio
        return None if (self.is_interrupted(gen) or self._is_closed()) else synthesize_sapi(cleaned)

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
                audio = self._synth_fn(text) if self._synth_fn is not None else self._default_synth(text, gen)
            except Exception as exc:
                print(f"[tts error] {exc}")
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
