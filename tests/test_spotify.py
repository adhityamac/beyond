"""Tests for Spotify search-and-play and media fast-path commands."""

from __future__ import annotations

from beyond.fastpath import try_fastpath
from beyond.tools._spotify import play_spotify_query
from beyond.tools.system import media_control, play_spotify


def test_play_spotify_query_uses_uia_play_button() -> None:
    opened: list[str] = []
    focused: list[str] = []
    entered: list[bool] = []

    reply = play_spotify_query(
        "blinding lights",
        startfile_fn=opened.append,
        focus_fn=lambda title: (focused.append(title), f"Focused {title}")[1],
        uia_play_fn=lambda: True,
        send_enter_fn=lambda: (entered.append(True), True)[1],
        sleep_fn=lambda _s: None,
    )

    assert opened == ["spotify:search:blinding%20lights"]
    assert focused == ["Spotify"]
    assert entered == []
    assert reply == "Playing 'blinding lights' on Spotify."


def test_play_spotify_query_falls_back_to_click_then_enter_when_uia_missing() -> None:
    opened: list[str] = []
    clicked: list[bool] = []
    entered: list[bool] = []

    reply = play_spotify_query(
        "daft punk",
        startfile_fn=opened.append,
        focus_fn=lambda _t: "Focused",
        uia_play_fn=lambda: False,
        click_fallback_fn=lambda: (clicked.append(True), True)[1],
        send_enter_fn=lambda: (entered.append(True), True)[1],
        sleep_fn=lambda _s: None,
    )

    assert opened == ["spotify:search:daft%20punk"]
    assert clicked == [True]
    assert entered == []
    assert reply == "Playing 'daft punk' on Spotify."

    entered.clear()
    reply2 = play_spotify_query(
        "daft punk",
        startfile_fn=opened.append,
        focus_fn=lambda _t: "Focused",
        uia_play_fn=lambda: False,
        click_fallback_fn=lambda: False,
        send_enter_fn=lambda: (entered.append(True), True)[1],
        sleep_fn=lambda _s: None,
    )
    assert entered == [True]
    assert reply2 == "Playing 'daft punk' on Spotify."


def test_play_spotify_query_direct_uri_skips_search() -> None:
    opened: list[str] = []
    reply = play_spotify_query(
        "spotify:track:12345",
        startfile_fn=opened.append,
        sleep_fn=lambda _s: None,
    )
    assert opened == ["spotify:track:12345"]
    assert reply == "Playing 'spotify:track:12345' on Spotify."


def test_fastpath_music_pause_next_prev_and_spotify() -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    def fake_media(action: str) -> str:
        calls.append(("media_control", {"action": action}))
        return f"Sent media command: {action}."

    def fake_spotify(query: str) -> str:
        calls.append(("play_spotify", {"query": query}))
        return f"Playing '{query}' on Spotify."

    tools = {
        "media_control": fake_media,
        "play_spotify": fake_spotify,
    }

    r1 = try_fastpath("pause the music", tools)
    r2 = try_fastpath("next song", tools)
    r3 = try_fastpath("previous track", tools)
    r4 = try_fastpath("open spotify and play starboy", tools)
    r5 = try_fastpath("play believer on spotify", tools)

    assert r1 is not None and r1.args == {"action": "play_pause"}
    assert r2 is not None and r2.args == {"action": "next"}
    assert r3 is not None and r3.args == {"action": "prev"}
    assert r4 is not None and r4.args == {"query": "starboy"}
    assert r5 is not None and r5.args == {"query": "believer"}
    assert len(calls) == 5
    assert callable(media_control) and callable(play_spotify)
