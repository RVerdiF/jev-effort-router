"""The per-model effort ladders: real accepted sets + explicit overrides on every path.

Owner decision (2026-12-14): the effort contract is each model's **real** ladder — not a
copy of the Hermes vocabulary:

* ``opencode-go`` / ``deepseek-v4.1-flash``: accepted ``high``/``max``; overrides
  ``minimal``/``low``/``medium`` → ``high`` and ``xhigh``/``ultra`` → ``max``.
* ``commandcode`` / ``deepseek/deepseek-v4.1-flash``: accepted ``medium``/``high``/``max``;
  overrides ``minimal``/``low`` → ``medium`` and ``xhigh``/``ultra`` → ``max``.
* ``none``/``off`` stay unmapped and omitted (a disable is not turned on); any unknown string is
  omitted too.
* An undefined effort — absent answer, unusable answer or a degraded turn — is pinned to
  ``high`` (the fallback default), never left to the transport's own default.

These tests pin the table in code, the question/decider, the memo replay, the session-selection
reconciliation and the status surface.
"""

from __future__ import annotations

import json
import sqlite3

import pytest
from stubs import StubResponse, StubTransport, decision_payload, ollama_request

from effort import declared_override_target, offered_levels_for_grid, resolve_effort
from state import EFFORT_INSTRUCTIONS, EFFORT_QUESTION_ID, build_payload, rubric_instructions

GO = ("opencode-go", "deepseek-v4.1-flash")
CC = ("commandcode", "deepseek/deepseek-v4.1-flash")

TABLE = {
    GO[0]: {
        GO[1]: {
            "accepted": ["high", "max"],
            "overrides": {
                "minimal": "high",
                "low": "high",
                "medium": "high",
                "xhigh": "max",
                "ultra": "max",
            },
        }
    },
    CC[0]: {
        CC[1]: {
            "accepted": ["medium", "high", "max"],
            "overrides": {
                "minimal": "medium",
                "low": "medium",
                "xhigh": "max",
                "ultra": "max",
            },
        }
    },
}

EXPECTED = {
    GO: {
        "minimal": "high",
        "low": "high",
        "medium": "high",
        "high": "high",
        "xhigh": "max",
        "max": "max",
        "ultra": "max",
        "none": None,
        "off": None,
        "bogus": None,
        "": None,
    },
    CC: {
        "minimal": "medium",
        "low": "medium",
        "medium": "medium",
        "high": "high",
        "xhigh": "max",
        "max": "max",
        "ultra": "max",
        "none": None,
        "off": None,
        "bogus": None,
        "": None,
    },
}

PROVIDER_LEVELS = {
    GO[0]: ("high", "max"),
    CC[0]: ("medium", "high", "max"),
}

PROVIDER_MODEL = {GO[0]: GO[1], CC[0]: CC[1]}


def settings_for(config):
    from config import load_settings

    return load_settings(lambda key, default=None: (config or {}).get(key, default))


# -- 1. question / offered levels ----------------------------------------------------


@pytest.mark.parametrize("provider", [GO[0], CC[0]])
@pytest.mark.parametrize("effort_maps", [None, TABLE])
def test_offered_levels_and_question_criteria_are_the_real_ladder(provider, effort_maps):
    from grid import Entry

    model_id = PROVIDER_MODEL[provider]
    grid = (Entry(model_id, "only model"),)

    assert offered_levels_for_grid(grid, provider, effort_maps) == PROVIDER_LEVELS[provider]

    payload = build_payload(
        [{"role": "user", "content": "hello"}],
        grid,
        jev_model="jev-1.13-free",
        context_turns=2,
        provider=provider,
        levels=offered_levels_for_grid(grid, provider, effort_maps),
    )
    question = payload["questions"][EFFORT_QUESTION_ID]
    assert set(question["criteria"]) == set(PROVIDER_LEVELS[provider])
    for absent in ("low", "xhigh"):
        if absent not in PROVIDER_LEVELS[provider]:
            assert absent not in question["criteria"]
    if provider == GO[0]:
        assert "medium" not in question["criteria"]
    # The floor warning rides along whenever the lowest offered level is not `low`.
    assert "floor" in question["instructions"]
    assert "most expensive" in question["instructions"]


def test_rubric_instructions_without_levels_is_byte_identical():
    assert rubric_instructions() == EFFORT_INSTRUCTIONS
    assert rubric_instructions(("low", "medium", "high")) == EFFORT_INSTRUCTIONS
    # `medium` on commandcode is its floor — the note is driven by `levels[0] != "low"`.
    assert "floor" in rubric_instructions(("medium", "high", "max"))


# -- 2. resolve_effort: every rung maps or stays intentionally omitted --------------


@pytest.mark.parametrize("pair", [GO, CC])
@pytest.mark.parametrize("effort_maps", [None, TABLE])
def test_resolve_effort_table_never_produces_a_level_outside_accepted(pair, effort_maps):
    provider, model_id = pair
    accepted = set(TABLE[provider][model_id]["accepted"])
    expected = EXPECTED[pair]

    for level, target in expected.items():
        resolved = resolve_effort(model_id, level, provider=provider, effort_maps=effort_maps)
        assert resolved == target, (provider, level)
        if resolved is not None:
            assert resolved in accepted


def test_declared_override_target_only_names_a_mapped_accepted_target():
    assert declared_override_target(GO[1], "medium", provider=GO[0]) == "high"
    assert declared_override_target(GO[1], "xhigh", provider=GO[0]) == "max"
    assert declared_override_target(CC[1], "low", provider=CC[0]) == "medium"
    # An accepted level is verbatim, not an "override"; none/off and unknown strings have none.
    for level in ("high", "max", "none", "off", "bogus"):
        assert declared_override_target(GO[1], level, provider=GO[0]) is None
    # A declaration with no override still omits the unoffered level.
    narrowed = {GO[0]: {GO[1]: {"accepted": ["high"]}}}
    assert (
        declared_override_target(GO[1], "low", provider=GO[0], effort_maps=narrowed) is None
    )


# -- 3. deciders, fallback and memo replay apply the override ------------------------


def test_openai_compatible_decider_maps_an_unoffered_answer_by_override(monkeypatch):
    from client import JevClient
    from decider import OpenAICompatibleDecider


    monkeypatch.setenv("TEST_DECIDER_KEY", "test-key")
    settings = settings_for(
        {
            "decider": "openai_compatible",
            "decider_base_url": "https://opencode.ai/zen/go/v1",
            "decider_api_key_env": "TEST_DECIDER_KEY",
            "grid": [f"{GO[1]}: only model"],
        }
    )
    for requested, target in (("low", "high"), ("medium", "high")):
        body = {"choices": [{"message": {"content": json.dumps(
            {"effort": requested, "confidence": 0.9}
        )}}]}
        transport = StubTransport([StubResponse(body)])
        client = OpenAICompatibleDecider(settings, transport=transport)
        decision, reason = client.decide(
            [{"role": "user", "content": "hello"}],
            settings.effective(provider=GO[0]),
            provider=GO[0],
        )
        assert reason is None and decision is not None
        assert decision.effort_requested == requested
        assert decision.effort == target

    # commandcode maps low down to medium.
    cc_settings = settings_for(
        {
            "decider": "openai_compatible",
            "decider_base_url": "https://api.commandcode.ai/provider/v1",
            "decider_api_key_env": "TEST_DECIDER_KEY",
            "grid": [f"{CC[1]}: only model"],
        }
    )
    transport = StubTransport(
        [StubResponse({"choices": [{"message": {"content": json.dumps(
            {"effort": "low", "confidence": 0.9}
        )}}]})]
    )
    decision, reason = JevClient(cc_settings, transport=transport).decide(
        [{"role": "user", "content": "hello"}],
        cc_settings.effective(provider=CC[0]),
        provider=CC[0],
    )
    assert reason is None and decision is not None
    assert (decision.effort_requested, decision.effort) == ("low", "medium")


def test_low_confidence_fallback_medium_is_mapped_per_provider(monkeypatch):
    from client import JevClient

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    # A degraded turn uses the configured default (`medium`); the per-route override decides
    # where that lands: `high` on opencode-go, `medium` (verbatim) on commandcode.
    config = {
        "decider": "jev",
        "console_jev_fallback_model": "",
        "default_effort": "medium",
        "routable_providers": [GO[0], CC[0]],
    }
    for provider, model_id, expected in (
        (GO[0], GO[1], "high"),
        (CC[0], CC[1], "medium"),
    ):
        settings = settings_for(
            dict(config, grids={provider: [f"{model_id}: only model"]})
        )
        transport = StubTransport(
            [StubResponse(decision_payload("1", 0.95, "high", 0.1, grid_size=1))]
        )
        decision, reason = JevClient(settings, transport=transport).decide(
            [{"role": "user", "content": "hello"}],
            settings.effective(provider=provider),
            provider=provider,
        )
        assert reason is None and decision is not None
        assert decision.effort_requested == "medium"
        assert decision.effort == expected


def test_default_fallback_pins_high_when_the_effort_is_undefined(tmp_path, monkeypatch):
    from test_router import build, route

    monkeypatch.setenv("OPENCODE_CONSOLE_API_KEY", "test-console-key")
    config = {
        "decider": "jev_console",
        "console_jev_fallback_model": "",
        "routable_providers": [GO[0], CC[0]],
    }
    for provider, model_id in (GO, CC):
        transport = StubTransport(
            [StubResponse(decision_payload("1", 0.95, "high", 0.9, include_effort=False, grid_size=1))]
        )
        router, settings = build(tmp_path, transport, config=config)
        monkeypatch.setattr(router, "_data_dir", lambda: str(tmp_path / "audit"))
        assert settings.default_effort == "high"
        result = route(
            router,
            provider=provider,
            model=model_id,
            base_url="https://example.invalid/v1",
            turn_id=f"undefined-{provider}",
            session_id=f"undefined-{provider}",
        )
        assert result is not None
        assert result["request"]["reasoning_effort"] == "high"
        record = router.tail(settings, limit=1)[0]
        assert (record["effort_requested"], record["effort"]) == ("high", "high")


def test_memo_replay_maps_a_legacy_unoffered_level_by_override(tmp_path, monkeypatch):
    from test_effort_rubric import GO_CONFIG, _go_router
    from test_router import route
    from stubs import decision_payload as payload

    # First turn: an operator map that still offered `medium` on opencode-go.
    old_map = {GO[0]: {GO[1]: {"accepted": ["low", "medium", "high"]}}}
    transport = StubTransport(
        [StubResponse(payload(model_choice="1", model_confidence=0.95,
                              effort_choice="medium", effort_confidence=0.9, grid_size=1))]
    )
    router, settings = _go_router(tmp_path, monkeypatch, transport, dict(GO_CONFIG, effort_maps=old_map))
    first = route(router, provider=GO[0], turn_id="turn-memo-override")
    assert first is not None
    assert first["request"]["reasoning_effort"] == "medium"
    assert transport.call_count == 1

    # Between the turn's requests the map becomes the new table: the memo still carries
    # `medium`; the replay now maps it to `high` instead of dropping it.
    new_settings = settings_for(dict(GO_CONFIG, effort_maps=TABLE))
    monkeypatch.setattr(router, "_get_settings", lambda: new_settings)
    second = route(
        router,
        provider=GO[0],
        turn_id="turn-memo-override",
        session_id="session-1",
        api_call_count=1,
        api_request_id="turn-1:api:1",
    )
    assert second is not None
    assert second["request"]["reasoning_effort"] == "high"
    assert transport.call_count == 1
    record = router.tail(new_settings, limit=1)[0]
    assert record["replayed"] is True
    assert (record["effort_requested"], record["effort"]) == ("medium", "high")


def test_memo_replay_still_omits_when_no_override_is_declared(tmp_path, monkeypatch):
    from test_effort_rubric import GO_CONFIG, _go_router
    from test_router import route
    from stubs import decision_payload as payload

    old_map = {GO[0]: {GO[1]: {"accepted": ["low", "medium", "high"]}}}
    transport = StubTransport(
        [StubResponse(payload(model_choice="1", model_confidence=0.95,
                              effort_choice="medium", effort_confidence=0.9, grid_size=1))]
    )
    router, settings = _go_router(tmp_path, monkeypatch, transport, dict(GO_CONFIG, effort_maps=old_map))
    assert route(router, provider=GO[0], turn_id="turn-memo-omit") is not None

    narrowed = {GO[0]: {GO[1]: {"accepted": ["high"]}}}
    settings2 = settings_for(dict(GO_CONFIG, effort_maps=narrowed))
    monkeypatch.setattr(router, "_get_settings", lambda: settings2)
    second = route(
        router,
        provider=GO[0],
        turn_id="turn-memo-omit",
        api_call_count=1,
        api_request_id="turn-1:api:1",
    )
    assert second is not None
    assert "reasoning_effort" not in second["request"]


# -- 4. session_selection reconciliation --------------------------------------------


def _write_session_row(profile, model_id, provider, level):
    home = profile
    home.mkdir(parents=True, exist_ok=True)
    row = {
        "model": model_id,
        "provider": provider,
        "base_url": "https://example.invalid/v1",
        "api_mode": "chat_completions",
        "reasoning_config": {"enabled": True, "effort": level},
    }
    connection = sqlite3.connect(str(home / "state.db"))
    try:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS sessions ("
            "id TEXT PRIMARY KEY, source TEXT, model TEXT, model_config TEXT)"
        )
        connection.execute(
            "INSERT OR REPLACE INTO sessions (id, source, model, model_config) VALUES (?, ?, ?, ?)",
            ("session-reconcile", "webui", model_id, json.dumps(row)),
        )
        connection.commit()
    finally:
        connection.close()


@pytest.mark.parametrize(
    "provider,model_id,level,expected",
    [
        (GO[0], GO[1], "low", "high"),
        (GO[0], GO[1], "medium", "high"),
        (GO[0], GO[1], "xhigh", "max"),
        (CC[0], CC[1], "low", "medium"),
        (CC[0], CC[1], "xhigh", "max"),
    ],
)
def test_session_selection_reconciliation_lands_inside_accepted(
    tmp_path, monkeypatch, provider, model_id, level, expected
):
    """A legacy level on the session row cannot reintroduce a level outside `accepted`."""
    from test_router import build, route
    import selection

    profile = tmp_path / "profile"
    _write_session_row(profile, model_id, provider, level)
    monkeypatch.setattr(selection, "_context_home", lambda: profile)
    monkeypatch.setenv("OPENCODE_CONSOLE_API_KEY", "test-console-key")

    config = {
        "decider": "jev_console",
        "console_jev_fallback_model": "",
        "routable_providers": [provider],
        "session_selection": {"mode": "apply", "platforms": ["webui"]},
    }
    # A low-confidence effort makes the turn fail open; `apply` reconciles to the session row.
    transport = StubTransport(
        [StubResponse(decision_payload("1", 0.95, "high", 0.1, grid_size=1))]
    )
    router, settings = build(tmp_path, transport, config=config)
    monkeypatch.setattr(router, "_data_dir", lambda: str(tmp_path / "audit"))

    result = route(
        router,
        ollama_request(model=model_id),
        model=model_id,
        provider=provider,
        base_url="https://example.invalid/v1",
        api_mode="chat_completions",
        platform="webui",
        turn_id=f"reconcile-{provider}-{level}",
        session_id="session-reconcile",
    )

    assert result is not None
    assert result["request"]["reasoning_effort"] == expected
    accepted = set(TABLE[provider][model_id]["accepted"])
    assert result["request"]["reasoning_effort"] in accepted
    skip = [r for r in router.tail(settings, limit=20) if r.get("event") == "skip"][-1]
    assert skip["reconciled_effort"] == expected


# -- 5. status surface ---------------------------------------------------------------


def test_status_exposes_the_effort_contract_per_provider(tmp_path):
    from commands import _status_text
    from test_router import build
    from tools import _status

    config = {
        "decider": "jev_console",
        "console_jev_fallback_model": "",
        "routable_providers": [GO[0], CC[0]],
        "effort_maps": TABLE,
    }
    router, settings = build(tmp_path, StubTransport([]), config=config)

    payload = json.loads(_status(router, settings))
    contracts = payload["effort_contracts"]
    assert contracts[GO[0]][GO[1]] == {
        "accepted": ["high", "max"],
        "overrides": TABLE[GO[0]][GO[1]]["overrides"],
        "offered": ["high", "max"],
    }
    assert contracts[CC[0]][CC[1]] == {
        "accepted": ["medium", "high", "max"],
        "overrides": TABLE[CC[0]][CC[1]]["overrides"],
        "offered": ["medium", "high", "max"],
    }
    assert payload["fallback"]["effort"] == "high"

    text = _status_text(router, settings)
    assert (
        "  effort opencode-go/deepseek-v4.1-flash: offered=[high, max] accepted=[high, max] "
        "overrides={minimal: high, low: high, medium: high, xhigh: max, ultra: max}"
    ) in text
    assert (
        "  effort commandcode/deepseek/deepseek-v4.1-flash: offered=[medium, high, max] "
        "accepted=[medium, high, max] overrides={minimal: medium, low: medium, xhigh: max, "
        "ultra: max}"
    ) in text
