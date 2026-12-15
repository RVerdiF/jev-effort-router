#!/usr/bin/env python3
"""Move the nine homes' ``jev-effort-router`` settings block into the root config.

Plugin 0.10.0 reads each key from the active home first and then from the ROOT home's
``plugins.entries.jev-effort-router.settings`` (``config.py::_read_global_layer``). Once the
root block exists, every named profile's copy of the same block is redundant — and worse, it
would shadow the global value for that profile forever. This script removes the per-home
``settings`` subtree from the named profiles, keeping everything else byte for byte (comments,
ordering, sibling keys such as ``allow_tool_override``) and backing up every file first.

The root home is never edited: its own block *is* the global block. ``apply`` refuses unless
the root block parses, is a non-empty mapping, and every profile's block is identical to it —
so the cut can only ever remove a copy of the value that stays behind.

Subcommands::

    status                       one line per home: has settings, digest, backup present
    plan                         what apply would do, with a unified diff per home
    apply     --stamp STAMP      back up (config.yaml.bak-global-config-STAMP) and edit
              [--homes a,b]     (default: every profile that still carries a block)
    rollback  --stamp STAMP      restore the backup of each home (optionally --homes a,b)
    selftest                     build a temp tree and prove plan/apply/rollback round-trip

Run it with an interpreter that can ``import ruamel.yaml`` — the Hermes runtime python (the one
``hermes`` runs under) or any environment with ruamel installed.
"""

from __future__ import annotations

import argparse
import copy
import difflib
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping

ENTRY_ID = "jev-effort-router"
BACKUP_INFIX = "config.yaml.bak-global-config-"


def _yaml():
    """The round-trip YAML implementation Hermes itself uses (ruamel)."""
    import ruamel.yaml

    parser = ruamel.yaml.YAML(typ="safe")
    parser.preserve_quotes = True
    return parser


def _load(text: str) -> dict:
    data = _yaml().load(text)
    return data if isinstance(data, dict) else {}


def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _entry(doc: Mapping[str, Any]) -> dict:
    plugins = _mapping(doc.get("plugins"))
    entries = _mapping(plugins.get("entries"))
    return _mapping(entries.get(ENTRY_ID))


def _settings(doc: Mapping[str, Any]) -> dict:
    return _mapping(_entry(doc).get("settings"))


def _digest(block: Mapping[str, Any]) -> str:
    canonical = json.dumps(block, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# -- the homes ---------------------------------------------------------------------------------

class Home:
    def __init__(self, name: str, path: Path) -> None:
        self.name = name
        self.path = path  # the home directory
        self.config = path / "config.yaml"

    def read(self) -> str:
        return self.config.read_text(encoding="utf-8-sig")

    def doc(self) -> dict:
        return _load(self.read())

    def backups(self) -> list[Path]:
        return sorted(self.path.glob(f"{BACKUP_INFIX}*"))

    def backup_for(self, stamp: str) -> Path:
        return self.path / f"{BACKUP_INFIX}{stamp}"


def discover(root: Path) -> tuple[Home, list[Home]]:
    """The root home (global) and the named profiles under ``<root>/profiles``."""
    profiles_dir = root / "profiles"
    if not profiles_dir.is_dir():
        raise SystemExit(f"no profiles directory under {root}")
    root_home = Home("default", root)
    profiles = []
    for child in sorted(profiles_dir.iterdir()):
        if child.name.startswith(".") or not child.is_dir():
            continue
        if (child / "config.yaml").is_file():
            profiles.append(Home(child.name, child))
    return root_home, profiles


# -- the surgical edit ---------------------------------------------------------------------------

def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _significant(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and not stripped.startswith("#")


def _block_end(lines: list[str], start: int, indent: int) -> int:
    """Index after the last line of the block opened at ``start`` (children are deeper)."""
    end = start + 1
    while end < len(lines):
        line = lines[end]
        if _significant(line) and _indent(line) <= indent:
            break
        end += 1
    # leave trailing blank lines outside the block: they belong to the file's layout
    while end > start + 1 and not lines[end - 1].strip():
        end -= 1
    return end


def _find_entry_line(lines: list[str]) -> tuple[int, int]:
    hits = [
        (index, _indent(line))
        for index, line in enumerate(lines)
        if line.strip() == f"{ENTRY_ID}:" and _significant(line)
    ]
    if len(hits) != 1:
        raise ValueError(f"expected exactly one '{ENTRY_ID}:' line, found {len(hits)}")
    return hits[0]


def strip_home_settings(text: str) -> tuple[str, list[str]]:
    """Remove ``plugins.entries.jev-effort-router.settings`` from one config text.

    Returns the new text and the keys removed. Everything else is kept line for line; an entry
    left with no keys is dropped, and an ``entries:`` left empty becomes ``entries: {}``.
    """
    lines = text.splitlines(keepends=True)
    entry_index, entry_indent = _find_entry_line(lines)

    settings_index = None
    for index in range(entry_index + 1, _block_end(lines, entry_index, entry_indent)):
        line = lines[index]
        if _significant(line) and line.strip() == "settings:" and _indent(line) > entry_indent:
            if settings_index is not None:
                raise ValueError("two 'settings:' blocks inside the entry")
            settings_index = index
    if settings_index is None:
        return text, []

    settings_end = _block_end(lines, settings_index, _indent(lines[settings_index]))
    removed = _load("".join(lines[settings_index:settings_end]))["settings"]
    new_lines = lines[:settings_index] + lines[settings_end:]

    # Drop the entry itself when nothing is left under it (job-search keeps allow_tool_override).
    entry_end = _block_end(new_lines, entry_index, entry_indent)
    has_children = any(_significant(line) for line in new_lines[entry_index + 1:entry_end])
    if not has_children:
        del new_lines[entry_index]
        # An `entries:` left with no children would parse as null; make the empty mapping explicit.
        # Another entry below it (``progressive-skill``) keeps the mapping and must be left alone.
        for index, line in enumerate(new_lines):
            if _significant(line) and line.strip() == "entries:" and _indent(line) == entry_indent - 2:
                children = new_lines[index + 1:]
                next_line = next((candidate for candidate in children if _significant(candidate)), None)
                if next_line is None or _indent(next_line) <= entry_indent - 2:
                    new_lines[index] = line.replace("entries:", "entries: {}")
                break
    return "".join(new_lines), sorted(removed)


def expected_after(original: dict) -> dict:
    """The document the edit must produce: the same config minus the entry's settings."""
    expected = copy.deepcopy(original)
    plugins = expected.get("plugins")
    if isinstance(plugins, dict):
        entries = plugins.get("entries")
        if isinstance(entries, dict) and isinstance(entries.get(ENTRY_ID), dict):
            entries[ENTRY_ID].pop("settings", None)
            if not entries[ENTRY_ID]:
                del entries[ENTRY_ID]
            if not entries:
                plugins["entries"] = {}
    return expected


def _unified(path: Path, before: str, after: str) -> str:
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=str(path),
            tofile=f"{path} (after)",
            n=2,
        )
    )


# -- actions -------------------------------------------------------------------------------------

def _check_preconditions(root_home: Home, profiles: Iterable[Home]) -> list[Home]:
    root_settings = _settings(root_home.doc())
    if not root_settings:
        raise SystemExit(
            f"root config {root_home.config} has no plugins.entries.{ENTRY_ID}.settings block: "
            "the global layer would be empty, refusing to remove any profile's block"
        )
    root_digest = _digest(root_settings)
    targets = []
    for home in profiles:
        doc = home.doc()
        settings = _settings(doc)
        if not settings:
            continue
        digest = _digest(settings)
        if digest != root_digest:
            raise SystemExit(
                f"{home.name}: its block differs from the root's ({digest[:12]} != {root_digest[:12]}); "
                "migrating it would change routing — resolve the difference first"
            )
        targets.append(home)
    return targets


def _atomic_write(path: Path, content: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(content, encoding="utf-8")
    shutil.copymode(path, tmp)
    os.replace(tmp, path)


def cmd_status(root_home: Home, profiles: list[Home]) -> int:
    print(f"global  {root_home.name:12} {root_home.config}")
    for home in [root_home, *profiles]:
        try:
            doc = home.doc()
        except Exception as exc:  # noqa: BLE001 - status reports, never dies
            print(f"{home.name:12} UNREADABLE: {type(exc).__name__}: {exc}")
            continue
        settings = _settings(doc)
        extra = sorted(key for key in _entry(doc) if key != "settings")
        backups = [path.name for path in home.backups()]
        print(
            f"{home.name:12} settings={'yes' if settings else 'no ':3} "
            f"keys={len(settings):2} digest={_digest(settings)[:12] or '-':12} "
            f"other_keys={extra or '-'} backups={backups or '-'}"
        )
    return 0


def cmd_plan(root_home: Home, profiles: list[Home]) -> int:
    targets = _check_preconditions(root_home, profiles)
    print(f"root block digest: {_digest(_settings(root_home.doc()))[:12]} ({root_home.config})")
    print(f"profiles to change: {[home.name for home in targets] or 'none'}")
    for home in targets:
        before = home.read()
        after, removed = strip_home_settings(before)
        assert _load(after) == expected_after(_load(before)), home.name
        print(_unified(home.config, before, after))
        print(f"-> {home.name}: remove settings ({len(removed)} keys), backup to {home.backup_for('<stamp>').name}")
    return 0


def _select(profiles: list[Home], homes: list[str] | None) -> list[Home]:
    """``homes`` selection with unknown names refused; every profile when ``None``."""
    if homes is None:
        return list(profiles)
    selected = [home for home in profiles if home.name in homes]
    unknown = sorted(set(homes) - {home.name for home in selected})
    if unknown:
        raise SystemExit(f"unknown profile(s): {', '.join(unknown)}")
    return selected


def cmd_apply(
    root_home: Home, profiles: list[Home], stamp: str, homes: list[str] | None = None
) -> int:
    if not stamp or "/" in stamp:
        raise SystemExit("--stamp is required (a filesystem-safe token, e.g. 20261215T190000Z)")
    targets = _check_preconditions(root_home, _select(profiles, homes))
    for home in targets:
        backup = home.backup_for(stamp)
        if backup.exists():
            raise SystemExit(f"{backup} already exists; refusing to overwrite a backup")
    for home in targets:
        before = home.read()
        doc_before = _load(before)
        after, removed = strip_home_settings(before)
        doc_after = _load(after)
        expected = expected_after(doc_before)
        if doc_after != expected:
            raise SystemExit(f"{home.name}: the edit did not parse to the expected document; nothing written")
        backup = home.backup_for(stamp)
        shutil.copy2(home.config, backup)
        _atomic_write(home.config, after)
        print(f"{home.name:12} removed {len(removed)} settings keys; backup {backup.name}")
    if not targets:
        print("nothing to do: no profile still carries a settings block")
    return 0


def cmd_rollback(root_home: Home, profiles: list[Home], stamp: str, homes: list[str] | None) -> int:
    if homes is not None:
        selected = [home for home in profiles if home.name in homes]
        unknown = sorted(set(homes) - {home.name for home in selected})
        if unknown:
            raise SystemExit(f"unknown profile(s): {', '.join(unknown)}")
        missing = [home.name for home in selected if not home.backup_for(stamp).is_file()]
        if missing:
            raise SystemExit(f"no backup {stamp} for: {', '.join(missing)}")
    else:
        selected = [home for home in profiles if home.backup_for(stamp).is_file()]
        if not selected:
            raise SystemExit(f"no profile carries a {BACKUP_INFIX}{stamp} backup")
    for home in selected:
        backup = home.backup_for(stamp)
        content = backup.read_text(encoding="utf-8")
        try:
            parsed = _load(content)
        except Exception as exc:  # noqa: BLE001 - a broken backup must never be restored
            raise SystemExit(f"{home.name}: backup does not parse ({type(exc).__name__})") from exc
        if not parsed:
            raise SystemExit(f"{home.name}: backup parses to an empty document; refusing")
        _atomic_write(home.config, content)
        print(f"{home.name:12} restored from {backup.name}")
    return 0


# -- selftest ------------------------------------------------------------------------------------

_SAMPLE = """\
model:
  default: deepseek-v4.1-flash
plugins:
  disabled: []
  entries:
    {entry}:
      settings:
        enabled: true
        decider: jev_console
        timeout_s: 3.0
        routable_providers: [opencode-go, commandcode]
        session_selection:
          mode: apply
kanban:
  review_dispatch: true
"""


def cmd_selftest() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "home"
        (root / "profiles").mkdir(parents=True)
        block = _SAMPLE.format(entry=ENTRY_ID)
        (root / "config.yaml").write_text(block, encoding="utf-8")
        names = ["alpha", "beta", "gamma"]
        for name in names:
            home = root / "profiles" / name
            home.mkdir()
            content = block
            if name == "beta":  # a sibling key the cut must keep
                content = block.replace(
                    "      settings:\n", "      allow_tool_override: false\n      settings:\n"
                )
            if name == "gamma":  # another entry under `entries:` keeps the mapping
                content = block.replace(
                    "kanban:", "    other-plugin:\n      allow_tool_override: false\nkanban:"
                )
            (home / "config.yaml").write_text(content, encoding="utf-8")
        # a profile that already carries no settings: must be a no-op
        (root / "profiles" / "delta").mkdir()
        (root / "profiles" / "delta" / "config.yaml").write_text(
            "model: {default: x}\n", encoding="utf-8"
        )

        root_home, profiles = discover(root)
        assert [home.name for home in profiles] == ["alpha", "beta", "delta", "gamma"]

        # plan: every target removes its settings block, beta keeps allow_tool_override
        targets = _check_preconditions(root_home, profiles)
        assert [home.name for home in targets] == ["alpha", "beta", "gamma"], targets
        beta_before = (root / "profiles" / "beta" / "config.yaml").read_text(encoding="utf-8")
        beta_after, removed = strip_home_settings(beta_before)
        assert set(removed) == {
            "enabled", "decider", "timeout_s", "routable_providers", "session_selection"
        }, removed
        assert "allow_tool_override: false" in beta_after
        assert "settings:" not in beta_after
        assert _load(beta_after) == expected_after(_load(beta_before))

        alpha_before = (root / "profiles" / "alpha" / "config.yaml").read_text(encoding="utf-8")
        alpha_after, _ = strip_home_settings(alpha_before)
        assert "entries: {}" in alpha_after, alpha_after
        assert _load(alpha_after) == expected_after(_load(alpha_before))

        gamma_before = (root / "profiles" / "gamma" / "config.yaml").read_text(encoding="utf-8")
        gamma_after, _ = strip_home_settings(gamma_before)
        assert "entries: {}" not in gamma_after, gamma_after
        assert "other-plugin:" in gamma_after
        assert _load(gamma_after) == expected_after(_load(gamma_before))
        assert _settings(_load(gamma_after)) == {}

        # canary first: cut alpha alone, prove the cut, roll alpha back, then cut the rest
        cmd_apply(root_home, profiles, "T0", ["alpha"])
        assert _settings(_load((root / "profiles" / "alpha" / "config.yaml").read_text(encoding="utf-8"))) == {}
        assert _settings(_load((root / "profiles" / "beta" / "config.yaml").read_text(encoding="utf-8")))
        cmd_rollback(root_home, profiles, "T0", ["alpha"])
        assert (root / "profiles" / "alpha" / "config.yaml").read_text(encoding="utf-8") == alpha_before

        # apply, then apply again: idempotent
        cmd_apply(root_home, profiles, "T1")
        assert (root / "profiles" / "alpha" / f"{BACKUP_INFIX}T1").is_file()
        cmd_apply(root_home, profiles, "T2")
        assert not (root / "profiles" / "alpha" / f"{BACKUP_INFIX}T2").exists()
        assert _settings(root_home.doc())  # root untouched

        # rollback one home (the canary), then all
        cmd_rollback(root_home, profiles, "T1", ["alpha"])
        assert (root / "profiles" / "alpha" / "config.yaml").read_text(encoding="utf-8") == alpha_before
        assert _settings(_load((root / "profiles" / "beta" / "config.yaml").read_text(encoding="utf-8"))) == {}
        cmd_rollback(root_home, profiles, "T1", None)
        for name in ("alpha", "beta", "gamma"):
            text = (root / "profiles" / name / "config.yaml").read_text(encoding="utf-8")
            assert _settings(_load(text)), name

        # a profile whose block drifts from the root refuses to migrate
        drifted = root / "profiles" / "gamma" / "config.yaml"
        drifted.write_text(drifted.read_text(encoding="utf-8").replace("3.0", "9.0"), encoding="utf-8")
        try:
            _check_preconditions(root_home, profiles)
        except SystemExit as exc:
            assert "differs" in str(exc), exc
        else:  # pragma: no cover - the guard must trip
            raise AssertionError("a drifted profile block was accepted")

        # no root block: refuse everything
        (root / "config.yaml").write_text("model: {}\n", encoding="utf-8")
        try:
            _check_preconditions(root_home, profiles)
        except SystemExit as exc:
            assert "no plugins.entries" in str(exc), exc
        else:  # pragma: no cover
            raise AssertionError("migrated without a root block")

    print("selftest ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", help="the Hermes root home (holds config.yaml and profiles/)")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("status", "plan", "selftest"):
        sub.add_parser(name)
    apply_parser = sub.add_parser("apply")
    apply_parser.add_argument("--stamp", required=True)
    apply_parser.add_argument("--homes", help="comma-separated profile names (default: all)")
    rollback_parser = sub.add_parser("rollback")
    rollback_parser.add_argument("--stamp", required=True)
    rollback_parser.add_argument("--homes", help="comma-separated profile names (default: all)")
    args = parser.parse_args(argv)

    if args.command == "selftest":
        return cmd_selftest()
    root = Path(args.root) if args.root else _default_root()
    root_home, profiles = discover(root)
    if args.command == "status":
        return cmd_status(root_home, profiles)
    if args.command == "plan":
        return cmd_plan(root_home, profiles)
    homes = [home.strip() for home in args.homes.split(",") if home.strip()] if args.homes else None
    if args.command == "apply":
        return cmd_apply(root_home, profiles, args.stamp, homes)
    return cmd_rollback(root_home, profiles, args.stamp, homes)


def _default_root() -> Path:
    home = os.environ.get("HERMES_HOME", "").strip()
    if home:
        path = Path(home)
        return path.parent.parent if path.parent.name == "profiles" else path
    return Path.home() / ".hermes"


if __name__ == "__main__":
    sys.exit(main())
