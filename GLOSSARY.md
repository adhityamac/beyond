# Beyond

A local-first, voice-and-HUD Windows assistant built around bounded tool execution, strict safety tiers, and low-latency speech.

## Language

### Interaction & Voice

**Turn**:
One interactive user input (spoken or typed) processed through either the **Fast-path** or the **Agent Loop** to produce a response.
_Avoid_: Request, message, prompt

**Fast-path**:
A deterministic, zero-LLM command matcher that executes safe local actions directly without invoking a language model.
_Avoid_: Shortcut, macro

**Barge-in**:
Interrupting active TTS playback—via manual hotkey/HUD action or **AEC**-gated voice detection—to immediately start a new **Turn**.
_Avoid_: Cancel, abort

**AEC (Acoustic Echo Cancellation)**:
Signal processing that subtracts Beyond's own TTS playback from microphone input so **Barge-in** does not self-trigger.
_Avoid_: Noise suppression, VAD

### Execution & Models

**Model Tier**:
A local LLM capacity slot (`fast` for everyday voice **Turns**, `heavy` for complex coding or synthesis) selected by tool group or explicit user request.
_Avoid_: Fallback, cloud model

**VRAM Profile**:
A hardware resource configuration (`standard` 6–8 GB default or `high-vram`) governing which **Model Tiers** and speech models may coexist on GPU.
_Avoid_: Preset, mode

**Background Job**:
An asynchronous, bounded task managed outside the active **Turn** that reports progress in the **Transcript Drawer** and announces completion via voice only when idle.
_Avoid_: Async task, worker, thread

### Safety & Extensions

**Tier-2 Confirmation**:
Explicit user approval required before executing any side-effecting tool or **Background Job**.
_Avoid_: Prompt, warning

**Plugin**:
A local Python or declarative extension bundle with a `manifest.toml` whose tools are gated by explicit manifest permissions.
_Avoid_: Add-on, extension, MCP server

**MCP Server**:
An external Model Context Protocol tool server connected via `stdio` or `HTTP/SSE`, whose outputs always carry `TaintSource.MCP` taint.
_Avoid_: Plugin, bridge

### Interface

**Floating Pill**:
The compact always-on-top status bar showing Beyond's live voice state, waveform, and **Mic Mute** / follow-up cues, which can be dragged anywhere on screen and expanded into the **Transcript Drawer**.
_Avoid_: Mini window, widget

**Transcript Drawer**:
The expandable, resizable PySide6 panel attached to the **Floating Pill** housing `Chat` (conversation feed and **Tier-2 Confirmation** cards), `Jobs` (**Background Job** and undo inspector), and `Settings`.
_Avoid_: Chat window, dashboard

**Mic Mute**:
Pausing all microphone capture (wake word and push-to-talk) while keeping typed **Turns** in the **Transcript Drawer** active.
_Avoid_: DND, silence

**DND (Do Not Disturb)**:
Suppressing proactive alerts and scheduled briefings while still allowing interactive voice and typed **Turns**.
_Avoid_: Mic Mute, offline

**UI Automation**:
Accessibility-tree inspection (`tier=0`) and **Tier-2 Confirmation**-gated control interaction (`tier=2`) for Windows applications.
_Avoid_: GUI macro, screen scraping
