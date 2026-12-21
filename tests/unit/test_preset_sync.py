# tests/unit/test_preset_sync.py
"""Unit tests for reusable `heylook presets sync` and Markdown block insertion."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from heylook_llm import cli
from heylook_llm.preset_io import PresetFormatError, PresetRecord, parse_preset_markdown
from heylook_llm.providers.common.thinking_budget import LOOP_GUARD_PROFILES
from heylook_llm.preset_sync import (
    InsertRule,
    apply_insert_rules,
    load_sync_entries,
    parse_insert_rule,
)


class _SpyPresetStore:
    """In-memory PresetStore tracking prompt-only vs full updates and snapshot warms."""

    def __init__(self, initial: list[dict[str, Any]] | None = None):
        self._items: list[dict[str, Any]] = []
        self._seq = 0
        self.prompt_only_updates: list[tuple[str, str | None]] = []
        self.full_updates: list[tuple[str, PresetRecord]] = []
        self.warmed: list[tuple[str, str]] = []
        for raw in initial or []:
            self._seq += 1
            self._items.append({
                "id": raw.get("id", f"p-{self._seq}"),
                "name": raw["name"],
                "system_prompt": raw.get("system_prompt"),
                "params": dict(raw.get("params") or {}),
                "description": raw.get("description"),
            })

    def list_presets(self) -> list[dict[str, Any]]:
        return sorted(self._items, key=lambda p: p["name"])

    def create_preset(self, rec: PresetRecord) -> dict[str, Any]:
        if any(p["name"] == rec.name for p in self._items):
            raise RuntimeError(f"Duplicate name: {rec.name}")
        self._seq += 1
        row = {
            "id": f"p-{self._seq}",
            "name": rec.name,
            "system_prompt": rec.system_prompt,
            "params": dict(rec.params),
            "description": rec.description,
        }
        self._items.append(row)
        return row

    def update_preset(self, preset_id: str, rec: PresetRecord) -> dict[str, Any]:
        self.full_updates.append((preset_id, rec))
        for row in self._items:
            if row["id"] == preset_id:
                row["system_prompt"] = rec.system_prompt
                row["params"] = dict(rec.params)
                row["description"] = rec.description
                return row
        raise RuntimeError(f"Unknown preset id: {preset_id}")

    def update_preset_prompt(self, preset_id: str, system_prompt: str | None) -> dict[str, Any]:
        self.prompt_only_updates.append((preset_id, system_prompt))
        for row in self._items:
            if row["id"] == preset_id:
                row["system_prompt"] = system_prompt
                return row
        raise RuntimeError(f"Unknown preset id: {preset_id}")

    def warm_preset_snapshot(self, preset_id: str, model_id: str) -> dict[str, Any]:
        self.warmed.append((preset_id, model_id))
        return {"status": "saved", "preset_id": preset_id, "model_id": model_id, "tokens": 128}

    def by_name(self) -> dict[str, dict[str, Any]]:
        return {p["name"]: p for p in self._items}


@pytest.mark.unit
class TestInsertMarkdownRules:
    def test_marker_after_before_and_positional_insertion(self, tmp_path: Path):
        block_a = tmp_path / "a.md"
        block_b = tmp_path / "b.md"
        block_c = tmp_path / "c.md"
        block_a.write_text("Inserted A.\n", encoding="utf-8")
        block_b.write_text("Inserted B.\n", encoding="utf-8")
        block_c.write_text("Inserted C.\n", encoding="utf-8")

        base = (
            "Intro paragraph.\n\n"
            "## Rules\nFollow these rules.\n\n"
            "<!-- CUSTOM_SLOT -->\n\n"
            "## Output\nEmit plain text."
        )
        rules = [
            parse_insert_rule(f"after:^## Rules={block_a}"),
            parse_insert_rule(f"marker:<!-- CUSTOM_SLOT -->={block_b}"),
            parse_insert_rule(f"before:^## Output={block_c}"),
        ]
        composed = apply_insert_rules(base, rules, strict=True)
        assert composed == (
            "Intro paragraph.\n\n"
            "## Rules\nFollow these rules.\n\n"
            "Inserted A.\n\n"
            "Inserted B.\n\n"
            "Inserted C.\n\n"
            "## Output\nEmit plain text."
        )

    def test_strict_mode_errors_on_unmatched_anchor_and_non_strict_falls_back(self, tmp_path: Path):
        snippet = tmp_path / "extra.md"
        snippet.write_text("Extra guidance.", encoding="utf-8")

        rule = parse_insert_rule(
            str(snippet),
            default_mode="after",
            default_pattern=r"^## MissingHeading",
            default_fallback="bottom",
        )
        base = "Para 1.\n\nPara 2."
        assert apply_insert_rules(base, [rule], strict=False) == "Para 1.\n\nPara 2.\n\nExtra guidance."
        with pytest.raises(PresetFormatError, match="matched no paragraph"):
            apply_insert_rules(base, [rule], strict=True)

        marker_rule = InsertRule(mode="marker", content="Hi", source_path="x.md", pattern="<!-- NOPE -->", fallback="top")
        assert apply_insert_rules(base, [marker_rule], strict=False) == "Hi\n\nPara 1.\n\nPara 2."
        with pytest.raises(PresetFormatError, match="not found"):
            apply_insert_rules(base, [marker_rule], strict=True)


@pytest.mark.unit
class TestPresetSyncCLI:
    def test_toml_manifest_insert_only_and_prompt_only_overwrite_preserves_remote_params(self, tmp_path: Path):
        prompts_dir = tmp_path / "prompts"
        prompts_dir.mkdir()
        (prompts_dir / "alpha.md").write_text("You are Alpha.\n\n## Rules\nBe brief.\n", encoding="utf-8")
        (prompts_dir / "beta.md").write_text(
            "Notes\n\n```text\nYou are Beta from fenced block.\n```\n",
            encoding="utf-8",
        )
        snippet = tmp_path / "tone.md"
        snippet.write_text("Speak warmly and naturally.\n", encoding="utf-8")

        manifest = tmp_path / "presets.toml"
        manifest.write_text(
            'prefix = "app_"\n\n'
            '[[presets]]\n'
            'name = "alpha"\n'
            'group = "core"\n'
            'path = "prompts/alpha.md"\n'
            'description = "Primary alpha prompt"\n\n'
            '[[presets]]\n'
            'name = "beta"\n'
            'group = "extra"\n'
            'path = "prompts/beta.md"\n'
            'fenced_block_index = 0\n',
            encoding="utf-8",
        )

        # Offline --list requires no store at all
        out = io.StringIO()
        err = io.StringIO()
        rc = cli.main(["presets", "sync", str(manifest), "--list"], out=out, err=err)
        assert rc == 0
        assert "app_alpha" in out.getvalue()
        assert "app_beta" in out.getvalue()

        # Seed remote store with app_alpha carrying MLX-only layer_contrast params
        # plus an orphan app_stale preset.
        store = _SpyPresetStore(
            initial=[
                {
                    "id": "id-alpha",
                    "name": "app_alpha",
                    "system_prompt": "Old alpha prompt.",
                    "params": {"temperature": 0.7, "layer_contrast": 0.75},
                    "description": "Primary alpha prompt",
                },
                {
                    "id": "id-stale",
                    "name": "app_stale",
                    "system_prompt": "Stale.",
                    "params": {},
                },
            ]
        )

        # 1. Dry-run with --check exits 1 on drift/missing and makes zero writes.
        out = io.StringIO()
        err = io.StringIO()
        rc = cli.main(
            ["presets", "sync", str(manifest), "--diff", "--check", "--orphans"],
            store=store,
            out=out,
            err=err,
        )
        assert rc == 1
        assert "skip_existing app_alpha" in out.getvalue()
        assert "create        app_beta" in out.getvalue()
        assert "orphan        app_stale" in out.getvalue()
        assert "app_beta" not in store.by_name()

        # 2. --apply without --overwrite creates missing app_beta (sparse params={}) and leaves app_alpha untouched.
        out = io.StringIO()
        rc = cli.main(["presets", "sync", str(manifest), "--apply"], store=store, out=out, err=io.StringIO())
        assert rc == 0
        assert store.by_name()["app_beta"]["system_prompt"] == "You are Beta from fenced block."
        assert store.by_name()["app_beta"]["params"] == {}
        assert store.by_name()["app_alpha"]["system_prompt"] == "Old alpha prompt."

        # 3. --apply --overwrite with --insert-md + --insert-after updates ONLY system_prompt
        # and preserves remote layer_contrast / temperature untouched!
        out = io.StringIO()
        rc = cli.main(
            [
                "presets",
                "sync",
                str(manifest),
                "--only",
                "alpha",
                "--insert-md",
                str(snippet),
                "--insert-after",
                "^## Rules",
                "--apply",
                "--overwrite",
                "--warm-snapshot",
                "Qwen4-35B",
            ],
            store=store,
            out=out,
            err=io.StringIO(),
        )
        assert rc == 0
        assert store.full_updates == []
        assert len(store.prompt_only_updates) == 1
        updated_alpha = store.by_name()["app_alpha"]
        assert updated_alpha["system_prompt"] == "You are Alpha.\n\n## Rules\nBe brief.\n\nSpeak warmly and naturally."
        assert updated_alpha["params"] == {"temperature": 0.7, "layer_contrast": 0.75}
        assert updated_alpha["description"] == "Primary alpha prompt"
        assert store.warmed == [("id-alpha", "Qwen4-35B")]

        # 3b. Updating description via full update_preset preserves remote params.
        manifest_desc = tmp_path / "presets_desc.toml"
        manifest_desc.write_text(
            'prefix = "app_"\n\n'
            '[[presets]]\n'
            'name = "alpha"\n'
            'path = "prompts/alpha.md"\n'
            'description = "Updated alpha desc"\n',
            encoding="utf-8",
        )
        rc_desc = cli.main(
            [
                "presets",
                "sync",
                str(manifest_desc),
                "--insert-md",
                str(snippet),
                "--insert-after",
                "^## Rules",
                "--apply",
                "--overwrite",
            ],
            store=store,
            out=io.StringIO(),
            err=io.StringIO(),
        )
        assert rc_desc == 0
        assert len(store.full_updates) == 1
        assert store.by_name()["app_alpha"]["description"] == "Updated alpha desc"
        assert store.by_name()["app_alpha"]["params"] == {"temperature": 0.7, "layer_contrast": 0.75}

        # 4. Subsequent --check with the same manifest/flags is unchanged -> exit 0!
        out = io.StringIO()
        rc = cli.main(
            [
                "presets",
                "sync",
                str(manifest_desc),
                "--only",
                "alpha",
                "--insert-md",
                str(snippet),
                "--insert-after",
                "^## Rules",
                "--check",
            ],
            store=store,
            out=out,
            err=io.StringIO(),
        )
        assert rc == 0
        assert "unchanged     app_alpha" in out.getvalue()

    def test_sync_params_and_diff_shows_param_changes(self, tmp_path: Path):
        pfile = tmp_path / "character.md"
        pfile.write_text(
            "---\nname: Barry\nparams:\n  temperature: 0.9\n  layer_contrast: 0.6\n---\n\nYou are Barry.\n",
            encoding="utf-8",
        )
        store = _SpyPresetStore(
            initial=[
                {
                    "id": "id-barry",
                    "name": "th_Barry",
                    "system_prompt": "You are Barry.",
                    "params": {"temperature": 1.0},
                }
            ]
        )

        # Prompt-only sync sees unchanged (remote params left alone)
        out = io.StringIO()
        rc = cli.main(
            ["presets", "sync", str(pfile), "--prefix", "th_", "--check"],
            store=store,
            out=out,
            err=io.StringIO(),
        )
        assert rc == 0

        # --sync-params --diff surfaces param diffs and --apply --overwrite writes them
        out = io.StringIO()
        rc = cli.main(
            ["presets", "sync", str(pfile), "--prefix", "th_", "--sync-params", "--diff", "--apply", "--overwrite"],
            store=store,
            out=out,
            err=io.StringIO(),
        )
        assert rc == 0
        assert "Params:" in out.getvalue()
        assert "+ layer_contrast: 0.6" in out.getvalue()
        assert store.by_name()["th_Barry"]["params"] == {"temperature": 0.9, "layer_contrast": 0.6}

    def test_pull_updates_raw_and_frontmatter_files_and_protects_inserted_sources(self, tmp_path: Path):
        raw_md = tmp_path / "dirk.md"
        raw_md.write_text("Old Dirk.\n", encoding="utf-8")
        fm_md = tmp_path / "barry.md"
        fm_md.write_text("---\nname: barry\nparams:\n  temperature: 0.85\n---\n\nOld Barry.\n", encoding="utf-8")
        extra = tmp_path / "extra.md"
        extra.write_text("Extra block.", encoding="utf-8")

        store = _SpyPresetStore(
            initial=[
                {"id": "p1", "name": "th_dirk", "system_prompt": "Refined Dirk from heylook UI.", "params": {}},
                {"id": "p2", "name": "th_barry", "system_prompt": "Refined Barry from heylook UI.", "params": {"temperature": 0.85}},
            ]
        )

        # Pulling with --insert-md refuses to bake snippet into source files
        out = io.StringIO()
        rc = cli.main(
            ["presets", "sync", str(raw_md), "--prefix", "th_", "--insert-md", str(extra), "--pull", "--check"],
            store=store,
            out=out,
            err=io.StringIO(),
        )
        assert rc == 1
        assert "unwritable" in out.getvalue()
        assert raw_md.read_text(encoding="utf-8") == "Old Dirk.\n"

        # Clean pull updates raw .md and frontmatter .md while preserving frontmatter params
        out = io.StringIO()
        rc = cli.main(
            ["presets", "sync", str(raw_md), str(fm_md), "--prefix", "th_", "--pull", "--apply", "--diff"],
            store=store,
            out=out,
            err=io.StringIO(),
        )
        assert rc == 0
        assert raw_md.read_text(encoding="utf-8") == "Refined Dirk from heylook UI.\n"
        parsed_barry = parse_preset_markdown(fm_md.read_text(encoding="utf-8"))
        assert parsed_barry == PresetRecord(
            name="barry",
            system_prompt="Refined Barry from heylook UI.",
            params={"temperature": 0.85},
        )

    def test_sqlite_store_prompt_only_overwrite_preserves_params_e2e(self, tmp_path: Path):
        db_path = tmp_path / "presets.db"
        p1 = tmp_path / "hello.md"
        p1.write_text("---\nname: Hello\nparams:\n  temperature: 0.65\n  layer_contrast: 0.3\n---\n\nV1 prompt.\n", encoding="utf-8")

        # Initial insert creates preset with params
        rc = cli.main(
            ["presets", "sync", str(p1), "--db", str(db_path), "--apply"],
            out=io.StringIO(),
            err=io.StringIO(),
        )
        assert rc == 0

        # Rewrite file as raw prompt (no frontmatter params) and overwrite prompt-only
        p1.write_text("V2 prompt.\n", encoding="utf-8")
        manifest = tmp_path / "m.json"
        manifest.write_text(json.dumps({"presets": [{"name": "Hello", "path": "hello.md"}]}), encoding="utf-8")
        rc = cli.main(
            ["presets", "sync", str(manifest), "--db", str(db_path), "--apply", "--overwrite"],
            out=io.StringIO(),
            err=io.StringIO(),
        )
        assert rc == 0

        # Verify SQLite kept the original params intact while updating system_prompt!
        sql_store = cli._SQLitePresetStore(db_path)
        rows = sql_store.list_presets()
        assert len(rows) == 1
        assert rows[0]["system_prompt"] == "V2 prompt."
        assert rows[0]["params"] == {"temperature": 0.65, "layer_contrast": 0.3}

    def test_load_sync_entries_rejects_unknown_only_and_duplicate_targets(self, tmp_path: Path):
        (tmp_path / "a.md").write_text("Prompt A", encoding="utf-8")
        with pytest.raises(PresetFormatError, match="Unknown --only"):
            load_sync_entries([tmp_path / "a.md"], only=["nonexistent"])

        (tmp_path / "b.md").write_text("---\nname: a\n---\n\nPrompt B", encoding="utf-8")
        with pytest.raises(PresetFormatError, match="Duplicate target preset name"):
            load_sync_entries([tmp_path / "a.md", tmp_path / "b.md"])

    def test_bundled_presets_are_strictly_settings_only_and_sync_cleanly(self, tmp_path: Path):
        from heylook_llm.data.presets import bundled_presets_dir

        bdir = bundled_presets_dir()
        entries = load_sync_entries([bdir])
        assert len(entries) == 12
        names = {e.target_name for e in entries}
        assert names == {
            "vendor-default",
            "precise-code-json",
            "vision-extract-direct",
            "fast-direct-chat",
            "reasoned-concise",
            "creative-polished-fast",
            "creative-storyteller-capped",
            "creative-anti-cliche-xtc",
            "creative-dola-voice",
            "ideation-brainstorm",
            "loom-vivid-branch",
            "loom-wild-exploratory",
        }
        # Repo privacy guard: bundled presets must NEVER carry extracted system prompts.
        for e in entries:
            assert e.system_prompt is None, f"Bundled preset {e.target_name!r} must not carry a system_prompt"
            assert e.description, f"Bundled preset {e.target_name!r} must declare a description"
            if e.target_name == "vendor-default":
                assert e.params == {}, "vendor-default must stay empty-params reset"
            else:
                assert e.params, f"Bundled preset {e.target_name!r} must declare sampler params"
            # A loop guard only acts after its warmup; a thinking cap at or under
            # it closes thinking first and leaves the guard decorative.
            guard = e.params.get("thinking_loop_guard")
            budget = e.params.get("thinking_budget_tokens")
            if guard in LOOP_GUARD_PROFILES and budget is not None:
                assert budget > LOOP_GUARD_PROFILES[guard]["warmup_tokens"], (
                    f"Bundled preset {e.target_name!r} caps thinking at {budget}, "
                    f"inside the {guard} loop guard's warmup")

        db_path = tmp_path / "fresh.db"
        out = io.StringIO()
        rc = cli.main(
            ["presets", "sync", "--bundled", "--db", str(db_path), "--apply"],
            out=out,
            err=io.StringIO(),
        )
        assert rc == 0
        sql_store = cli._SQLitePresetStore(db_path)
        saved = sql_store.list_presets()
        assert {r["name"] for r in saved} == names
        by_name = {r["name"]: r for r in saved}
        assert by_name["creative-anti-cliche-xtc"]["description"]
        assert by_name["vendor-default"]["kind"] == "sampler"

        # --pull into --bundled is refused cleanly
        err = io.StringIO()
        rc_pull = cli.main(
            ["presets", "sync", "--bundled", "--pull", "--db", str(db_path)],
            out=io.StringIO(),
            err=err,
        )
        assert rc_pull == 2
        assert "read-only --bundled" in err.getvalue()

    def test_sync_params_preserves_raw_md_params_while_reset_params_clears_and_cli_roundtrips_system_media(
        self, tmp_path: Path
    ):
        db_path = tmp_path / "media_and_reset.db"
        json_preset = tmp_path / "with_media.json"
        img_block = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw=="}}
        json_preset.write_text(
            json.dumps(
                {
                    "name": "AvatarPreset",
                    "system_prompt": "V1 prompt",
                    "params": {"temperature": 0.8},
                    "system_media": [img_block],
                }
            ),
            encoding="utf-8",
        )
        rc_imp = cli.main(
            ["presets", "import", str(json_preset), "--db", str(db_path), "-y"],
            out=io.StringIO(),
            err=io.StringIO(),
        )
        assert rc_imp == 0
        sql_store = cli._SQLitePresetStore(db_path)
        row = sql_store.list_presets()[0]
        assert len(row["system_media"]) == 1
        assert row["system_media"][0]["source"]["media_type"] == "image/png"
        assert row["params"] == {"temperature": 0.8}

        # Raw .md with --sync-params updates prompt while keeping stored params & system_media
        raw_md = tmp_path / "AvatarPreset.md"
        raw_md.write_text("V2 prompt\n", encoding="utf-8")
        rc_sync = cli.main(
            ["presets", "sync", str(raw_md), "--db", str(db_path), "--sync-params", "--apply", "--overwrite"],
            out=io.StringIO(),
            err=io.StringIO(),
        )
        assert rc_sync == 0
        row2 = sql_store.list_presets()[0]
        assert row2["system_prompt"] == "V2 prompt"
        assert row2["params"] == {"temperature": 0.8}
        assert row2["system_media"] == row["system_media"]

        # --reset-params explicitly resets stored params on raw .md to {}
        rc_reset = cli.main(
            ["presets", "sync", str(raw_md), "--db", str(db_path), "--reset-params", "--apply", "--overwrite"],
            out=io.StringIO(),
            err=io.StringIO(),
        )
        assert rc_reset == 0
        row3 = sql_store.list_presets()[0]
        assert row3["params"] == {}

        # Explicit `params: {}` in YAML frontmatter clears remote params under --sync-params too
        fm_empty = tmp_path / "AvatarPreset.md"
        fm_empty.write_text("---\nname: AvatarPreset\nparams:\n  temperature: 0.6\n---\n\nV3 prompt\n", encoding="utf-8")
        assert cli.main(
            ["presets", "sync", str(fm_empty), "--db", str(db_path), "--sync-params", "--apply", "--overwrite"],
            out=io.StringIO(),
            err=io.StringIO(),
        ) == 0
        assert sql_store.list_presets()[0]["params"] == {"temperature": 0.6}
        fm_empty.write_text("---\nname: AvatarPreset\nparams: {}\n---\n\nV3 prompt\n", encoding="utf-8")
        rc_fm_clear = cli.main(
            ["presets", "sync", str(fm_empty), "--db", str(db_path), "--sync-params", "--apply", "--overwrite"],
            out=io.StringIO(),
            err=io.StringIO(),
        )
        assert rc_fm_clear == 0
        row4 = sql_store.list_presets()[0]
        assert row4["system_prompt"] == "V3 prompt"
        assert row4["params"] == {}



