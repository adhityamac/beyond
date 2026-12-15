"""Windows system monitoring and control tools for Beyond."""

from __future__ import annotations

import ctypes
import os
import subprocess
from typing import Any
from urllib.parse import quote

import comtypes
import psutil
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

from beyond.tools._spotify import play_spotify_query
from beyond.tools.meta import tool

_KEYEVENTF_EXTENDEDKEY = 0x0001
_KEYEVENTF_KEYUP = 0x0002

_MEDIA_VKEYS: dict[str, int] = {
    "next": 0xB0,
    "prev": 0xB1,
    "stop": 0xB2,
    "play_pause": 0xB3,
}

_MEDIA_ALIASES: dict[str, str] = {
    "play": "play_pause",
    "pause": "play_pause",
    "play/pause": "play_pause",
    "previous": "prev",
}

_VOLUME_ACTIONS = {"get", "set", "up", "down", "mute", "unmute"}
_POWER_ACTIONS = {"lock", "sleep", "restart", "shutdown"}


@tool(tier=0, group="system", timeout=10.0)
def system_status() -> str:
    """Get current CPU, RAM, battery, and active network status on this PC."""
    cpu = psutil.cpu_percent(interval=0.1)
    mem = psutil.virtual_memory()
    used_gb = mem.used / (1024**3)
    total_gb = mem.total / (1024**3)
    parts = [
        f"CPU usage is {cpu:.0f}%",
        f"RAM usage is {mem.percent:.0f}% ({used_gb:.1f} of {total_gb:.1f} GB)",
    ]

    battery = psutil.sensors_battery()
    if battery is not None:
        plug_state = "plugged in" if battery.power_plugged else "on battery"
        parts.append(f"battery is {battery.percent:.0f}% ({plug_state})")

    net_stats = psutil.net_if_stats()
    active_ifaces = [
        name
        for name, stats in net_stats.items()
        if stats.isup and "loopback" not in name.lower() and name.lower() != "lo"
    ]
    if active_ifaces:
        parts.append(f"network active on {', '.join(active_ifaces)}")
    else:
        parts.append("network is disconnected")

    return ", ".join(parts) + "."


def _get_endpoint_volume() -> Any:
    speakers = AudioUtilities.GetSpeakers()
    if speakers is None:
        raise RuntimeError("No audio output device found.")
    endpoint = getattr(speakers, "EndpointVolume", None)
    if endpoint is not None:
        return endpoint
    if hasattr(speakers, "Activate"):
        interface = speakers.Activate(
            IAudioEndpointVolume._iid_, comtypes.CLSCTX_ALL, None
        )
        return interface.QueryInterface(IAudioEndpointVolume)
    raise RuntimeError("Audio output device does not expose EndpointVolume.")


@tool(tier=1, group="system", timeout=10.0)
def volume_control(action: str, level: int | None = None) -> str:
    """Control Windows master speaker volume.

    Args:
        action: One of 'get', 'set', 'up', 'down', 'mute', or 'unmute'.
        level: Target volume percentage (0-100) for 'set', or optional step size for 'up'/'down'.
    """
    act = (action or "").lower().strip()
    if act not in _VOLUME_ACTIONS:
        return (
            f"Unknown volume action '{action}'. "
            "Use get, set, up, down, mute, or unmute."
        )

    if act == "set":
        if level is None:
            return "Please specify a volume level between 0 and 100."
        try:
            target_level = int(level)
        except (TypeError, ValueError):
            return f"Invalid volume level '{level}'. Must be an integer between 0 and 100."
        if not 0 <= target_level <= 100:
            return f"Volume level must be between 0 and 100, got {target_level}."
    elif act in ("up", "down") and level is not None:
        try:
            step = int(level)
        except (TypeError, ValueError):
            return f"Invalid volume step '{level}'."
        if not 1 <= step <= 100:
            return f"Volume step must be between 1 and 100, got {step}."
    else:
        step = 10

    comtypes.CoInitialize()
    try:
        endpoint = _get_endpoint_volume()
        if act == "get":
            pct = round(float(endpoint.GetMasterVolumeLevelScalar()) * 100)
            muted = bool(endpoint.GetMute())
            return f"Volume is at {pct}%{' (muted)' if muted else ''}."
        if act == "set":
            endpoint.SetMasterVolumeLevelScalar(target_level / 100.0, None)
            return f"Volume set to {target_level}%."
        if act == "up":
            current = float(endpoint.GetMasterVolumeLevelScalar())
            new_scalar = min(1.0, current + (step / 100.0))
            endpoint.SetMasterVolumeLevelScalar(new_scalar, None)
            return f"Volume increased to {round(new_scalar * 100)}%."
        if act == "down":
            current = float(endpoint.GetMasterVolumeLevelScalar())
            new_scalar = max(0.0, current - (step / 100.0))
            endpoint.SetMasterVolumeLevelScalar(new_scalar, None)
            return f"Volume decreased to {round(new_scalar * 100)}%."
        if act == "mute":
            endpoint.SetMute(1, None)
            return "Volume muted."
        endpoint.SetMute(0, None)
        return "Volume unmuted."
    except Exception as exc:
        return f"Could not control volume: {exc}"
    finally:
        comtypes.CoUninitialize()


@tool(tier=1, group="system", timeout=10.0)
def media_control(action: str) -> str:
    """Send a Windows media transport key event.

    Args:
        action: One of 'play_pause', 'next', 'prev', or 'stop'.
    """
    raw = (action or "").lower().strip()
    canonical = _MEDIA_ALIASES.get(raw, raw)
    vk = _MEDIA_VKEYS.get(canonical)
    if vk is None:
        return (
            f"Unknown media action '{action}'. "
            "Use play_pause, next, prev, or stop."
        )

    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return "Media control is only supported on Windows."

    try:
        windll.user32.keybd_event(vk, 0, _KEYEVENTF_EXTENDEDKEY, 0)
        windll.user32.keybd_event(
            vk, 0, _KEYEVENTF_EXTENDEDKEY | _KEYEVENTF_KEYUP, 0
        )
    except OSError as exc:
        return f"Could not send media key: {exc}"

    return f"Sent media command: {canonical}."


@tool(tier=1, group="system", timeout=10.0)
def play_spotify(query: str) -> str:
    """Open Spotify and play a song, artist, or playlist on Windows.

    Args:
        query: Song, artist, playlist name, or Spotify URI to play.
    """
    return play_spotify_query(query)


@tool(tier=1, group="system", timeout=10.0)
def brightness_control(level: int) -> str:
    """Set internal display brightness using Windows WMI/CIM.

    Args:
        level: Target brightness percentage from 0 to 100.
    """
    try:
        target = int(level)
    except (TypeError, ValueError):
        return f"Invalid brightness level '{level}'. Must be between 0 and 100."

    if not 0 <= target <= 100:
        return f"Brightness level must be between 0 and 100, got {target}."

    ps_script = (
        "$m = Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods -ErrorAction Stop; "
        "if (-not $m) { Write-Error 'No controllable brightness monitor found.'; exit 1 }; "
        f"$m | Invoke-CimMethod -MethodName WmiSetBrightness -Arguments @{{ Timeout = 1; Brightness = {target} }} -ErrorAction Stop | Out-Null"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"Brightness control failed: {exc}"

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        if detail:
            return f"Brightness control is not supported on this display ({detail})."
        return "Brightness control is not supported on this display."

    return f"Brightness set to {target}%."


@tool(tier=2, group="system", timeout=10.0)
def system_power(action: str, confirm: bool = False) -> str:
    """Lock, sleep, restart, or shut down the Windows PC.

    Args:
        action: Power action: 'lock', 'sleep', 'restart', or 'shutdown'.
        confirm: Must be True to execute 'sleep', 'restart', or 'shutdown'.
    """
    act = (action or "").lower().strip()
    if act not in _POWER_ACTIONS:
        return (
            f"Unknown power action '{action}'. "
            "Use lock, sleep, restart, or shutdown."
        )

    if act == "lock":
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return "Lock workstation is only supported on Windows."
        try:
            ok = windll.user32.LockWorkStation()
        except OSError as exc:
            return f"Could not lock workstation: {exc}"
        return "Workstation locked." if ok else "Could not lock workstation."

    if not confirm:
        return (
            f"Confirmation required before {act}. "
            f"Please ask the user to confirm and call system_power with confirm=True to {act}."
        )

    if act == "sleep":
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return "Sleep is only supported on Windows."
        try:
            windll.powrprof.SetSuspendState(0, 1, 0)
        except OSError as exc:
            return f"Could not put PC to sleep: {exc}"
        return "Putting PC to sleep."

    flag = "/r" if act == "restart" else "/s"
    try:
        subprocess.run(["shutdown", flag, "/t", "0"], check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"Could not {act} PC: {exc}"

    return "Restarting PC." if act == "restart" else "Shutting down PC."
