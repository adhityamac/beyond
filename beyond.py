"""
beyond.py - Beyond, a local English voice assistant for Windows (phase 1: voice core).

Say "Beyond" or hold F9 and talk. Esc interrupts. Replies stream from Ollama and are
spoken sentence by sentence while the model is still writing.

Setup:
  pip install ollama faster-whisper sounddevice numpy keyboard edge-tts miniaudio
  python beyond.py            # voice mode
  python beyond.py --text     # type instead of talk (good for testing the model and tools)

Model: uses your "qwen35-abl-32k" variant if installed, else any installed Qwen 3.5.
To force one (PowerShell):  $env:BEYOND_MODEL = "name-from-ollama-list"
"""
import asyncio
import collections
import datetime
import difflib
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from urllib.parse import quote_plus

import edge_tts
import keyboard
import miniaudio
import numpy as np
import ollama
import sounddevice as sd
from faster_whisper import WhisperModel

# ---------------------------- config ----------------------------
NAME = "Beyond"
DEFAULT_MODEL = "qwen35-abl-32k"      # your 32K variant that fits 100% on the GPU
MODEL = os.environ.get("BEYOND_MODEL", "")  # optional override
NUM_CTX = 32768           # must match your Modelfile so Ollama doesn't reload the model
KEEP_ALIVE = "20m"        # unload from VRAM after 20 idle minutes
MAX_HISTORY = 20
HOTKEY = "f9"             # hold to talk
WAKE_ENABLED = True       # say "Beyond" to wake it
VOICE = "en-GB-RyanNeural"  # also: en-US-GuyNeural, en-US-AriaNeural, en-GB-SoniaNeural
TTS_RATE = "+5%"
STT_SIZE = "small.en"     # English-only Whisper; try "medium.en" or "distil-large-v3" for accuracy
SR = 16000
SPEECH_RMS = None         # mic loudness threshold; None = auto-calibrate at start
MEMORY_FILE = Path(__file__).with_name("memory.json")

APPS = {  # only whitelisted apps can be launched
    "notepad": "notepad", "calculator": "calc", "paint": "mspaint",
    "file explorer": "explorer", "chrome": "chrome", "edge": "msedge",
    "vscode": "code", "spotify": "spotify",
}
GREETING = f"{NAME} online. What do you need?"

STATE = {"tools": True, "think_off": True}
stt = wake_stt = None
speaker = None


# ---------------------------- memory ----------------------------
def load_memory() -> list[str]:
    try:
        return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return []


# ---------------------------- tools -----------------------------
# Ollama builds each tool's schema from the signature and docstring.
def open_app(name: str) -> str:
    """Open an application on this PC.

    Args:
        name: Name of the app, for example notepad, calculator, chrome or vscode.
    """
    target = APPS.get(name.lower().strip())
    if not target:
        return f"Unknown app {name}. Known apps: {', '.join(APPS)}."
    subprocess.Popen(f'start "" {target}', shell=True)
    return f"Opened {name}."


def search_web(query: str) -> str:
    """Search the web in the user's browser.

    Args:
        query: What to search for.
    """
    webbrowser.open(f"https://www.google.com/search?q={quote_plus(query)}")
    return f"Opened search results for {query}."


def remember(fact: str) -> str:
    """Save a fact about the user to long-term memory.

    Args:
        fact: A short fact, for example "The user's favourite editor is VS Code".
    """
    facts = load_memory()
    facts.append(fact)
    MEMORY_FILE.write_text(json.dumps(facts, indent=2, ensure_ascii=False), encoding="utf-8")
    return "Saved."


TOOLS = {f.__name__: f for f in (open_app, search_web, remember)}


# ------------------------- text helpers -------------------------
SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+|\n+")
EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]")


def pop_sentences(text: str, final: bool = False) -> tuple[list[str], str]:
    """Split off finished sentences; return (sentences, unfinished remainder)."""
    parts = SENT_SPLIT.split(text)
    if final:
        return [p.strip() for p in parts if p.strip()], ""
    return [p.strip() for p in parts[:-1] if p.strip()], parts[-1]


def visible_text(buf: str) -> str:
    """Hide <think>...</think> blocks (and half-arrived tags) from what gets spoken."""
    t = re.sub(r"<think>.*?</think>", "", buf, flags=re.S)
    if "</think>" in t:
        t = t.split("</think>", 1)[1]
    i = t.find("<think>")
    if i != -1:
        t = t[:i]
    m = re.search(r"<[^>]{0,7}$", t)
    return t[:m.start()] if m else t


def clean_for_speech(s: str) -> str:
    s = re.sub(r"https?://\S+", "", s)
    s = EMOJI.sub("", s)
    s = re.sub(r"[*_`#>~|]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def is_wake(text: str) -> bool:
    words = re.findall(r"[a-z]+", text.lower())
    cands = words + [a + b for a, b in zip(words, words[1:])]
    return any(difflib.SequenceMatcher(None, w, "beyond").ratio() >= 0.85 for w in cands)


# ---------------------------- voice out -------------------------
async def _edge(text: str) -> bytes:
    buf = bytearray()
    async for chunk in edge_tts.Communicate(text, VOICE, rate=TTS_RATE).stream():
        if chunk["type"] == "audio":
            buf += chunk["data"]
    return bytes(buf)


def synth(text: str):
    text = clean_for_speech(text)
    if not text:
        return None
    try:
        dec = miniaudio.decode(asyncio.run(_edge(text)),
                               output_format=miniaudio.SampleFormat.SIGNED16,
                               nchannels=1, sample_rate=24000)
        return np.frombuffer(dec.samples, dtype=np.int16), dec.sample_rate
    except Exception as e:  # no internet, service hiccup, etc.
        print(f"[tts error] {e}")
        return None


class Speaker:
    """Text goes in per sentence; a synth thread and a play thread overlap so speech starts fast."""

    def __init__(self):
        self.text_q, self.audio_q = queue.Queue(), queue.Queue()
        self.cancel = threading.Event()
        self.pending, self.lock = 0, threading.Lock()
        threading.Thread(target=self._synth_loop, daemon=True).start()
        threading.Thread(target=self._play_loop, daemon=True).start()

    def say(self, text: str) -> None:
        print(f"{NAME}: {text}")
        with self.lock:
            self.pending += 1
        self.text_q.put(text)

    def _done(self) -> None:
        with self.lock:
            self.pending -= 1

    def _synth_loop(self) -> None:
        while True:
            text = self.text_q.get()
            if self.cancel.is_set():
                self._done()
            else:
                self.audio_q.put(synth(text))

    def _play_loop(self) -> None:
        while True:
            audio = self.audio_q.get()
            if audio is not None and not self.cancel.is_set():
                sd.play(*audio)
                sd.wait()
            self._done()

    def interrupt(self) -> None:
        self.cancel.set()
        sd.stop()

    def wait_idle(self) -> None:
        while self.pending > 0:
            time.sleep(0.05)
        self.cancel.clear()


# ---------------------------- voice in --------------------------
def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def drain(q: queue.Queue) -> None:
    while not q.empty():
        q.get_nowait()


def beep() -> None:
    t = np.linspace(0, 0.12, int(SR * 0.12), False)
    sd.play((0.25 * np.sin(2 * np.pi * 880 * t)).astype("float32"), SR)
    sd.wait()


def calibrate() -> None:
    global SPEECH_RMS
    if SPEECH_RMS:
        return
    print("Calibrating mic, stay quiet for a second...")
    rec = sd.rec(SR, samplerate=SR, channels=1, dtype="float32")
    sd.wait()
    SPEECH_RMS = max(0.012, rms(rec[:, 0]) * 3)


def transcribe(model, audio, beam: int = 1, **kw) -> str:
    if audio is None or len(audio) < SR * 0.4:
        return ""
    segs, _ = model.transcribe(audio, vad_filter=True, beam_size=beam, **kw)
    return " ".join(s.text.strip() for s in segs).strip()


def record_held(q: queue.Queue):
    drain(q)
    blocks = []
    while keyboard.is_pressed(HOTKEY):
        try:
            blocks.append(q.get(timeout=0.1))
        except queue.Empty:
            pass
    drain(q)
    return np.concatenate(blocks) if blocks else None


def collect_until_silence(q: queue.Queue):
    blocks, heard, quiet, start = [], False, 0, time.time()
    while time.time() - start < 15:
        try:
            blk = q.get(timeout=0.2)
        except queue.Empty:
            continue
        blocks.append(blk)
        if rms(blk) > SPEECH_RMS:
            heard, quiet = True, 0
        else:
            quiet += 1
        if heard and quiet >= 12:  # about 1.2 s of silence ends the command
            break
        if not heard and time.time() - start > 5:
            return None
    return np.concatenate(blocks) if heard else None


def listen_once():
    """Wait for the hotkey or the wake word, then return (audio, how it was triggered)."""
    q: queue.Queue = queue.Queue()
    ring: collections.deque = collections.deque(maxlen=25)  # last 2.5 s
    last_check = 0.0

    def on_audio(indata, frames, time_info, status):
        q.put(indata[:, 0].copy())

    with sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                        blocksize=SR // 10, callback=on_audio):
        while True:
            try:
                blk = q.get(timeout=0.1)
            except queue.Empty:
                blk = None
            if keyboard.is_pressed(HOTKEY):
                return record_held(q), "hotkey"
            if blk is None or not WAKE_ENABLED:
                continue
            ring.append(blk)
            now = time.time()
            if (len(ring) >= 10 and now - last_check > 0.8
                    and rms(np.concatenate(list(ring)[-6:])) > SPEECH_RMS):
                last_check = now
                heard = transcribe(wake_stt, np.concatenate(list(ring)),
                                   language="en", initial_prompt="Hey Beyond.")
                if is_wake(heard):
                    beep()
                    drain(q)
                    return collect_until_silence(q), "wake"


# ---------------------------- brain -----------------------------
def system_prompt() -> str:
    facts = "\n".join(f"- {f}" for f in load_memory()) or "- (nothing yet)"
    now = datetime.datetime.now().strftime("%A, %d %B %Y, %I:%M %p")
    return (
        f"You are {NAME}, the user's personal voice assistant living on their Windows laptop. "
        "Personality: a casual, witty, loyal friend with dry humor. Plain spoken English, "
        "never corporate or stiff.\n"
        "Your replies are spoken aloud: one to three short sentences, no markdown, no lists, "
        "no emojis, never read out URLs or file paths.\n"
        "Use tools when they help and don't narrate that you're calling them. Only say you "
        "did something if a tool result confirms it. When the user shares something worth "
        "remembering, call remember.\n\n"
        f"What you know about the user:\n{facts}\n\nCurrent date and time: {now}"
    )


def llm_stream(messages):
    kw = dict(model=MODEL, messages=messages, stream=True, keep_alive=KEEP_ALIVE,
              options={"num_ctx": NUM_CTX, "temperature": 0.7})
    if STATE["tools"]:
        kw["tools"] = list(TOOLS.values())
    if STATE["think_off"]:
        kw["think"] = False
    try:
        yield from ollama.chat(**kw)
    except ollama.ResponseError as e:
        if STATE["think_off"] and "think" in str(e).lower():  # this build can't toggle thinking
            STATE["think_off"] = False
            kw.pop("think")
            yield from ollama.chat(**kw)
        else:
            raise


def think(history: list, user_text: str) -> None:
    """Stream the model's reply into the speaker, running tools as the model asks."""
    history.append({"role": "user", "content": user_text})
    messages = [{"role": "system", "content": system_prompt()}] + history[-MAX_HISTORY:]
    final_text = ""

    for _ in range(4):  # a few rounds of tool use at most
        buf, done_upto, calls = "", 0, []
        for chunk in llm_stream(messages):
            if speaker.cancel.is_set():
                break
            m = chunk.message
            if m.content:
                buf += m.content
                vis = visible_text(buf)
                sents, rest = pop_sentences(vis[done_upto:])
                for s in sents:
                    speaker.say(s)
                done_upto = len(vis) - len(rest)
            if m.tool_calls:
                calls.extend(m.tool_calls)

        vis = visible_text(buf)
        if not speaker.cancel.is_set():
            for s in pop_sentences(vis[done_upto:], final=True)[0]:
                speaker.say(s)
        final_text += vis
        if not calls or speaker.cancel.is_set():
            break

        messages.append(ollama.Message(role="assistant", content=vis, tool_calls=calls))
        for call in calls:
            fn = TOOLS.get(call.function.name)
            try:
                result = fn(**call.function.arguments) if fn else f"Unknown tool {call.function.name}."
            except Exception as e:  # a failing tool must not kill the assistant
                result = f"Tool error: {e}"
            print(f"  [tool] {call.function.name}({dict(call.function.arguments)}) -> {result}")
            messages.append({"role": "tool", "tool_name": call.function.name, "content": str(result)})

    if not final_text.strip() and not speaker.cancel.is_set():
        speaker.say("Sorry, could you say that again?")
    history.append({"role": "assistant", "content": final_text.strip() or "(no reply)"})


# ---------------------------- startup ---------------------------
def pick_model() -> str:
    names = [m.model for m in ollama.list().models]
    want = MODEL or DEFAULT_MODEL
    if want in names or f"{want}:latest" in names:
        return want
    if MODEL:
        sys.exit(f"Model '{MODEL}' not found. Installed: {names}")
    cands = [n for n in names if re.search(r"qwen3[.\-_]?5", n, re.I)]
    if not cands:
        sys.exit(f"No Qwen 3.5 model found. Installed: {names}\n"
                 "Set one with:  $env:BEYOND_MODEL = \"name\"")
    four = [n for n in cands if re.search(r"4b", n, re.I)]
    return (four or cands)[0]


def configure_model(model: str) -> None:
    try:
        caps = list(getattr(ollama.show(model), "capabilities", None) or [])
    except Exception:
        caps = []
    if caps:
        STATE["tools"] = "tools" in caps
        STATE["think_off"] = "thinking" in caps
    print(f"Model: {model}   capabilities: {caps or 'unknown'}")
    if not STATE["tools"]:
        print("WARNING: this model build has no tool-calling support, so tools are off. "
              "Chat works, but for tools use the official one:  ollama pull qwen3.5:4b")


def main() -> None:
    global MODEL, stt, wake_stt, speaker
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    text_mode = "--text" in sys.argv

    MODEL = pick_model()
    configure_model(MODEL)
    speaker = Speaker()
    keyboard.add_hotkey("esc", speaker.interrupt)
    try:
        ollama.generate(model=MODEL, keep_alive=KEEP_ALIVE)  # preload so the first reply is fast
    except Exception as e:
        print(f"(could not preload model: {e})")

    if not text_mode:
        print("Loading speech models (first run downloads them)...")
        stt = WhisperModel(STT_SIZE, device="cpu", compute_type="int8")
        wake_stt = WhisperModel("tiny.en", device="cpu", compute_type="int8")
        calibrate()

    history: list = []
    speaker.say(GREETING)
    speaker.wait_idle()
    how = f"Hold {HOTKEY.upper()}" + (f" or say '{NAME}'" if WAKE_ENABLED else "") + " to talk"
    print(f"{how}. Esc stops speech. Ctrl+C quits.")

    while True:
        if text_mode:
            text = input("You: ").strip()
        else:
            audio, _ = listen_once()
            text = transcribe(stt, audio, beam=3, language="en")
            if text:
                print(f"You: {text}")
        if not text:
            continue
        speaker.cancel.clear()  # drop any Esc pressed while idle
        think(history, text)
        speaker.wait_idle()


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nBye.")
