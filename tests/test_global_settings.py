"""One global settings block for every home: the merge, its retrocompatibility and its reload.

The plugin resolves each key from the active home's own block first, then the **root** home's
``config.yaml`` (the global layer, read through the published plugin API
``hermes_cli.config_effective.load_root_config``), then the built-in default. These tests pin
that contract without a Hermes runtime: a fake ``hermes_cli``/``hermes_constants`` pair over a
temp root stands in for core, and the missing core (a plain plugin install, this test process)
must leave the plugin byte-for-byte what it was before the layer existed.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from dataclasses import replace
from pathlib import Path

import pytest

from config import (
    SettingsLoader,
    SettingsSource,
    load_global_settings,
    load_settings,
    settings_signature,
)
from tools import _status

FIXTURES = Path(__file__).resolve().parent / "fixtures"
ROOT = Path(__file__).resolve().parents[1]

#: The real 13-key block the nine homes carried before the migration, verbatim from
#: ``tests/fixtures/jev_settings_legacy.json`` (the same fixture the equivalence proof uses).
LEGACY_BLOCK = json.loads((FIXTURES / "jev_settings_legacy.json").read_text(encoding="utf-8"))
LEGACY_BLOCK.pop("_comment", None)


class RootConfigUnavailable(Exception):
    """Stands in for ``hermes_cli.config_effective.RootConfigUnavailable``."""


class _FakeRoot:
    """A Hermes root home whose ``config.yaml`` holds one settings block."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.settings = None
        self.reads = 0
        self.failure: BaseException | None = None
        self.active_config = root / "profiles" / "canary" / "config.yaml"

    def load_root_config(self):
        self.reads += 1
        if self.failure is not None:
            raise self.failure
        return {"plugins": {"entries": {"jev-effort-router": {"settings": self.settings}}}}


def _install_fake_core(monkeypatch, tmp_path) -> _FakeRoot:
    """Install the two core modules the global layer reads, over a temp root."""
    fake = _FakeRoot(tmp_path / "root")
    fake.root.mkdir(parents=True, exist_ok=True)
    hermes_constants = types.ModuleType("hermes_constants")
    hermes_constants.get_default_hermes_root = lambda: fake.root
    hermes_config = types.ModuleType("hermes_cli.config")
    hermes_config.get_config_path = lambda: fake.active_config
    config_effective = types.ModuleType("hermes_cli.config_effective")
    config_effective.load_root_config = fake.load_root_config
    config_effective.RootConfigUnavailable = RootConfigUnavailable
    # The direct-file fallback parses the root config through the published ``hermes_yaml``
    # API. JSON is valid YAML, so the fake reader is ``json.loads`` over the temp file.
    hermes_yaml = types.ModuleType("hermes_yaml")
    hermes_yaml.safe_load = json.loads
    hermes_cli = types.ModuleType("hermes_cli")
    hermes_cli.__path__ = []  # type: ignore[attr-defined]
    hermes_cli.config = hermes_config
    hermes_cli.config_effective = config_effective
    for name, module in {
        "hermes_constants": hermes_constants,
        "hermes_yaml": hermes_yaml,
        "hermes_cli": hermes_cli,
        "hermes_cli.config": hermes_config,
        "hermes_cli.config_effective": config_effective,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return fake


def _write_root_config(fake: _FakeRoot, block=None) -> Path:
    """Write the root home's ``config.yaml`` with ``block`` under the plugin's settings entry."""
    path = fake.root / "config.yaml"
    document = {"plugins": {"entries": {"jev-effort-router": {"settings": block}}}}
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _reader(block):
    return lambda key, default=None: block.get(key, default)


def _without_source(settings):
    return replace(settings, source=SettingsSource())


# -- the merge ---------------------------------------------------------------------------------


def test_the_global_layer_is_the_root_config_block(monkeypatch, tmp_path):
    fake = _install_fake_core(monkeypatch, tmp_path)
    fake.settings = dict(LEGACY_BLOCK)

    settings = load_settings(_reader({}))

    assert fake.reads == 1
    assert settings.decider == "jev_console"
    assert settings.timeout_s == 3.0
    assert settings.console_api_key_env == "OPENCODE_GO_API_KEY"
    assert list(settings.routable_providers) == ["opencode-go", "commandcode", "openai-codex", "anthropic"]
    assert settings.source.global_path == str(fake.root / "config.yaml")
    assert len(settings.source.global_sha256) == 64
    assert settings.source.overrides == ()


def test_a_per_home_key_overrides_the_global_value_one_key_at_a_time(monkeypatch, tmp_path):
    fake = _install_fake_core(monkeypatch, tmp_path)
    fake.settings = dict(LEGACY_BLOCK)

    settings = load_settings(_reader({"timeout_s": 9.5}))

    assert settings.timeout_s == 9.5
    assert settings.decider == "jev_console"  # still the global answer
    assert settings.source.overrides == ("timeout_s",)


def test_a_per_home_null_is_a_declared_value_not_an_absent_key(monkeypatch, tmp_path):
    fake = _install_fake_core(monkeypatch, tmp_path)
    fake.settings = dict(LEGACY_BLOCK)

    settings = load_settings(_reader({"console_jev_fallback_model": None}))

    # A null answered by the home itself falls back to the code default, not to the global ''.
    assert settings.console_jev_fallback_model == "jev-1.13"
    assert "console_jev_fallback_model" in settings.source.overrides


def test_no_global_block_is_exactly_the_profile_only_behaviour(monkeypatch, tmp_path):
    fake = _install_fake_core(monkeypatch, tmp_path)
    fake.settings = None

    with_empty_root = load_settings(_reader(LEGACY_BLOCK))
    explicit_empty = load_settings(_reader(LEGACY_BLOCK), global_settings={})

    assert fake.reads == 1
    assert with_empty_root.source.global_path == str(fake.root / "config.yaml")
    assert with_empty_root.source.global_sha256 == ""
    assert _without_source(with_empty_root) == _without_source(explicit_empty)
    assert with_empty_root.source.overrides == explicit_empty.source.overrides


def test_moving_the_legacy_block_to_the_global_layer_changes_nothing(monkeypatch, tmp_path):
    """The migration's own proof: the same 13 keys, read from the root instead of the home."""
    fake = _install_fake_core(monkeypatch, tmp_path)
    fake.settings = dict(LEGACY_BLOCK)

    from_global = load_settings(_reader({}))
    from_profile = load_settings(_reader(LEGACY_BLOCK), global_settings={})

    assert _without_source(from_global) == _without_source(from_profile)
    for provider in ("opencode-go", "commandcode", "openai-codex", "anthropic"):
        assert from_global.grid_for(provider) == from_profile.grid_for(provider)
    assert from_global.active_commandcode_fallback().enabled
    assert from_global.session_selection.mode == "apply"


def test_the_digest_follows_the_block_and_ignores_key_order(monkeypatch, tmp_path):
    fake = _install_fake_core(monkeypatch, tmp_path)
    fake.settings = dict(LEGACY_BLOCK)
    first = load_settings(_reader({})).source.global_sha256

    fake.settings = dict(reversed(list(LEGACY_BLOCK.items())))
    reordered = load_settings(_reader({})).source.global_sha256

    fake.settings = {**LEGACY_BLOCK, "timeout_s": 4.0}
    edited = load_settings(_reader({})).source.global_sha256

    assert first == reordered
    assert edited != first


# -- the failure modes -------------------------------------------------------------------------


def test_an_unreadable_root_config_falls_back_to_the_home(monkeypatch, tmp_path):
    fake = _install_fake_core(monkeypatch, tmp_path)
    fake.failure = RootConfigUnavailable("a managed worker serving a named profile")

    settings = load_settings(_reader({"timeout_s": 7.0}))

    assert settings.timeout_s == 7.0
    assert settings.decider == "jev"
    assert settings.source.global_path == str(fake.root / "config.yaml")
    assert settings.source.global_sha256 == ""


def test_a_malformed_global_block_is_ignored(monkeypatch, tmp_path):
    fake = _install_fake_core(monkeypatch, tmp_path)
    fake.settings = "not a mapping"

    assert load_global_settings() == {}
    assert load_settings(_reader({})).decider == "jev"


# -- the managed-worker path: load_root_config refuses, the root file is still read -----------


def test_a_managed_worker_serving_a_named_profile_reads_the_root_block_from_disk(monkeypatch, tmp_path):
    """The normal kanban/gateway session: frozen snapshot + RootConfigUnavailable, empty home.

    The named profile used to fall through to the built-in defaults (decider jev, timeout 2.0).
    It must instead read the same global block the root home carries.
    """
    fake = _install_fake_core(monkeypatch, tmp_path)
    fake.failure = RootConfigUnavailable("a managed worker serving a named profile")
    root_config = _write_root_config(fake, dict(LEGACY_BLOCK))

    settings = load_settings(_reader({}))

    assert settings.decider == "jev_console"
    assert settings.timeout_s == 3.0
    assert settings.console_api_key_env == "OPENCODE_GO_API_KEY"
    assert list(settings.routable_providers) == ["opencode-go", "commandcode", "openai-codex", "anthropic"]
    assert settings.source.global_path == str(root_config)
    assert len(settings.source.global_sha256) == 64
    assert settings.source.overrides == ()
    assert settings.source.global_error == ""


def test_the_managed_worker_read_matches_the_core_read(monkeypatch, tmp_path):
    fake = _install_fake_core(monkeypatch, tmp_path)
    fake.settings = dict(LEGACY_BLOCK)
    root_config = _write_root_config(fake, dict(LEGACY_BLOCK))

    via_core = load_settings(_reader({}))
    fake.failure = RootConfigUnavailable("a managed worker serving a named profile")
    via_file = load_settings(_reader({}))

    assert _without_source(via_core) == _without_source(via_file)
    assert via_core.source.global_sha256 == via_file.source.global_sha256
    assert via_file.source.global_path == str(root_config)


def test_a_named_profile_still_overrides_a_key_read_from_the_root_file(monkeypatch, tmp_path):
    fake = _install_fake_core(monkeypatch, tmp_path)
    fake.failure = RootConfigUnavailable("a managed worker serving a named profile")
    _write_root_config(fake, dict(LEGACY_BLOCK))

    settings = load_settings(_reader({"timeout_s": 8.5}))

    assert settings.timeout_s == 8.5
    assert settings.decider == "jev_console"
    assert settings.source.overrides == ("timeout_s",)


def test_a_managed_worker_without_a_root_file_keeps_the_old_profile_only_behaviour(monkeypatch, tmp_path):
    fake = _install_fake_core(monkeypatch, tmp_path)
    fake.failure = RootConfigUnavailable("a managed worker serving a named profile")

    settings = load_settings(_reader({"timeout_s": 7.0}))

    assert settings.timeout_s == 7.0
    assert settings.source.global_sha256 == ""
    assert settings.source.global_error == ""


def test_an_unparseable_root_file_is_a_visible_error_not_silent_defaults(monkeypatch, tmp_path):
    fake = _install_fake_core(monkeypatch, tmp_path)
    fake.failure = RootConfigUnavailable("a managed worker serving a named profile")
    (fake.root / "config.yaml").write_text("plugins: [not: closed\n", encoding="utf-8")

    settings = load_settings(_reader({}))

    assert settings.source.global_sha256 == ""
    assert settings.source.global_error
    assert "could not be parsed" in settings.source.global_error

    payload = json.loads(_status(_BareRouter(), settings))
    assert payload["settings_source"]["global_sha256"] is None
    assert payload["settings_source"]["error"] == settings.source.global_error


def test_the_cli_status_shows_a_global_layer_error(monkeypatch, tmp_path):
    from commands import _status_text

    fake = _install_fake_core(monkeypatch, tmp_path)
    fake.failure = RootConfigUnavailable("a managed worker serving a named profile")
    (fake.root / "config.yaml").write_text("plugins: [not: closed\n", encoding="utf-8")

    out = _status_text(_BareRouter(), load_settings(_reader({})))

    assert "settings error:" in out
    assert "could not be parsed" in out


def test_outside_hermes_there_is_no_global_layer(monkeypatch):
    for name in ("hermes_constants", "hermes_cli", "hermes_cli.config", "hermes_cli.config_effective"):
        monkeypatch.setitem(sys.modules, name, None)

    assert load_global_settings() == {}
    assert settings_signature() == ()
    settings = load_settings(_reader({"timeout_s": 4.5}))
    assert settings.timeout_s == 4.5
    assert settings.source.global_path == ""
    assert settings.source.global_sha256 == ""
    assert settings.source.overrides == ("timeout_s",)


# -- the change token and the live reload -------------------------------------------------------


def test_the_signature_tracks_both_config_files(monkeypatch, tmp_path):
    fake = _install_fake_core(monkeypatch, tmp_path)
    root_config = fake.root / "config.yaml"
    root_config.write_text("plugins: {}\n", encoding="utf-8")
    fake.active_config.parent.mkdir(parents=True, exist_ok=True)
    fake.active_config.write_text("model: {}\n", encoding="utf-8")

    before = settings_signature()
    assert len(before) == 2
    assert before[0][0] > 0 and before[1][0] > 0

    root_config.write_text("plugins: {entries: {}}\n", encoding="utf-8")  # a different size
    assert settings_signature() != before

    fake.active_config.unlink()
    assert settings_signature()[0] == (0, 0)


def test_the_loader_reloads_only_when_the_token_changes():
    tokens = iter(["a", "a", "b", "b", "c"])
    calls = []

    def loader(_get_config):
        calls.append(1)
        return load_settings(_reader({"timeout_s": float(len(calls))}), global_settings={})

    loader_obj = SettingsLoader(_reader({}), signature=lambda: next(tokens), loader=loader)

    first = loader_obj()
    assert loader_obj() is first  # same token: the cached snapshot, no new load
    second = loader_obj()
    assert second is not first and second.timeout_s == 2.0
    assert loader_obj() is second
    assert len(calls) == 2


def test_a_failed_reload_keeps_the_previous_snapshot():
    tokens = iter(["a", "b", "b", "c"])
    fail = {"armed": False}

    def loader(_get_config):
        if fail["armed"]:
            raise RuntimeError("torn write")
        return load_settings(_reader({"timeout_s": 5.0}), global_settings={})

    loader_obj = SettingsLoader(_reader({}), signature=lambda: next(tokens), loader=loader)
    good = loader_obj()

    fail["armed"] = True
    assert loader_obj() is good  # the failing reload answers the previous snapshot
    fail["armed"] = False
    assert loader_obj() is good  # and the failure was not retried on every call

    loader_obj.invalidate()
    assert loader_obj() is not good  # an explicit invalidate always reloads


def test_a_first_load_failure_is_not_swallowed():
    def loader(_get_config):
        raise RuntimeError("no config at all")

    with pytest.raises(RuntimeError):
        SettingsLoader(_reader({}), signature=lambda: (), loader=loader)()


def test_an_exception_before_any_snapshot_exists_does_not_become_a_silent_default():
    def loader(_get_config):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        SettingsLoader(_reader({}), signature=lambda: "a", loader=loader)()


# -- the surfaces ------------------------------------------------------------------------------


def _plugin():
    name = "hermes_plugins_jev_effort_router_global_settings_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _StubContext:
    """The subset of ``PluginContext`` ``register(ctx)`` touches, over a mutable block."""

    def __init__(self, config):
        self.config = config
        self.tools = {}
        self.middleware = {}
        self.hooks = {}
        self.cli_commands = {}
        self.slash_commands = {}
        self.state = None

    def get_config(self, key, default=None):
        return self.config.get(key, default)

    def register_middleware(self, kind, callback):
        self.middleware[kind] = callback

    def register_hook(self, name, callback):
        self.hooks.setdefault(name, []).append(callback)

    def register_tool(self, *, name, toolset, schema, handler):
        self.tools[name] = {"toolset": toolset, "schema": schema, "handler": handler}

    def register_cli_command(self, **kwargs):
        self.cli_commands[kwargs.get("name")] = kwargs

    def register_command(self, name, **kwargs):
        self.slash_commands[name] = kwargs


class _BareRouter:
    """``_status`` walks these three helpers; nothing else of the router is read."""

    def tail(self, settings, limit=5):
        return []

    def count(self, settings):
        return 0

    def breaker_state(self, settings):
        return {}


def test_status_reports_the_global_source_and_the_home_overrides(monkeypatch, tmp_path):
    fake = _install_fake_core(monkeypatch, tmp_path)
    fake.settings = dict(LEGACY_BLOCK)
    settings = load_settings(_reader({"timeout_s": 6.0}))

    payload = json.loads(_status(_BareRouter(), settings))

    block = payload["settings_source"]
    assert block["global_path"] == str(fake.root / "config.yaml")
    assert block["global_sha256"] == settings.source.global_sha256
    assert block["overrides"] == ["timeout_s"]
    assert payload["timeout_s"] == 6.0


def test_a_deployment_without_a_root_config_says_nothing_about_a_source():
    payload = json.loads(_status(_BareRouter(), load_settings(_reader({}), global_settings={})))
    assert "settings_source" not in payload


def test_the_cli_status_prints_the_source_line(monkeypatch, tmp_path):
    from commands import _status_text

    fake = _install_fake_core(monkeypatch, tmp_path)
    fake.settings = dict(LEGACY_BLOCK)
    settings = load_settings(_reader({}))

    out = _status_text(_BareRouter(), settings)

    assert "settings from:  " in out
    assert str(fake.root / "config.yaml") in out
    assert settings.source.global_sha256[:12] in out


def test_register_reads_the_global_layer_without_touching_the_manifest(monkeypatch, tmp_path):
    fake = _install_fake_core(monkeypatch, tmp_path)
    fake.settings = dict(LEGACY_BLOCK)
    ctx = _StubContext(config={})

    _plugin().register(ctx)
    payload = json.loads(ctx.tools["jev_effort_router_status"]["handler"]({"recent": 1}))

    assert payload["decider"] == "jev_console"
    assert payload["timeout_s"] == 3.0
    assert payload["settings_source"]["global_path"] == str(fake.root / "config.yaml")
