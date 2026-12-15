# tests/unit/test_preset_io_cli.py
"""Unit tests for portable preset JSON/Markdown I/O, diffing, and `heylook` CLI."""

from __future__ import annotations

import io
import json
from pathlib import Path
import struct
import zipfile
import zlib

import pytest

from heylook_llm import cli, db
from heylook_llm.preset_io import (
    PresetFormatError,
    PresetRecord,
    build_presets_zip,
    build_zip,
    extract_zip_preset_entries,
    format_combined_diffs,
    format_item_diff,
    load_presets_from_paths,
    parse_preset_json,
    parse_preset_markdown,
    parse_presets_zip,
    plan_import,
    serialize_preset_json,
    serialize_preset_markdown,
    slugify_preset_name,
    unique_preset_filenames,
)


class _MemoryPresetStore:
    """In-memory PresetStore implementing the CLI's store protocol."""

    def __init__(self, initial: list[dict] | None = None):
        self._items: list[dict] = []
        self._seq = 0
        for raw in initial or []:
            self._seq += 1
            self._items.append({
                "id": raw.get("id", f"p-{self._seq}"),
                "name": raw["name"],
                "system_prompt": raw.get("system_prompt"),
                "params": dict(raw.get("params") or {}),
            })

    def list_presets(self) -> list[dict]:
        return sorted(self._items, key=lambda p: p["name"])

    def create_preset(self, rec: PresetRecord) -> dict:
        if any(p["name"] == rec.name for p in self._items):
            raise RuntimeError(f"Duplicate name: {rec.name}")
        self._seq += 1
        row = {
            "id": f"p-{self._seq}",
            "name": rec.name,
            "system_prompt": rec.system_prompt,
            "params": dict(rec.params),
        }
        self._items.append(row)
        return row

    def update_preset(self, preset_id: str, rec: PresetRecord) -> dict:
        for row in self._items:
            if row["id"] == preset_id:
                row["system_prompt"] = rec.system_prompt
                row["params"] = dict(rec.params)
                return row
        raise RuntimeError(f"Unknown preset id: {preset_id}")

    def by_name(self) -> dict[str, dict]:
        return {p["name"]: p for p in self._items}


@pytest.mark.unit
class TestPresetSerialization:
    def test_single_json_roundtrip(self):
        rec = PresetRecord(
            name="Pirate",
            system_prompt="Talk like a pirate.\nAhoy!",
            params={"temperature": 1.2, "top_k": 40, "enable_thinking": True},
        )
        raw = serialize_preset_json(rec)
        parsed = parse_preset_json(raw)
        assert parsed == rec
        # UTF-8 BOM-prefixed JSON files also parse cleanly
        assert parse_preset_json("\ufeff" + raw) == rec

    def test_multi_preset_json_rejected_one_json_per_preset(self):
        recs = [
            PresetRecord(name="Alpha", system_prompt="Be concise.", params={"temperature": 0.2}),
            PresetRecord(name="Beta", system_prompt=None, params={"seed": 7}),
        ]
        wrapped = json.dumps({"presets": [r.to_export_dict() for r in recs]})
        bare = json.dumps([r.to_export_dict() for r in recs])
        with pytest.raises(PresetFormatError, match="single preset object"):
            parse_preset_json(wrapped)
        with pytest.raises(PresetFormatError, match="single preset object"):
            parse_preset_json(bare)

    def test_markdown_roundtrip_normal_and_edge_cases(self):
        cases = [
            PresetRecord(
                name="Code Reviewer: Strict #1",
                system_prompt="Line 1\n\n---\n\nLine after rule.",
                params={
                    "temperature": 0.3,
                    "top_k": 20,
                    "enable_thinking": True,
                    "reasoning_effort": "medium",
                },
            ),
            PresetRecord(
                name="Settings Only",
                system_prompt=None,
                params={"temperature": 0.0, "seed": 42},
            ),
            PresetRecord(
                name="Prompt Only",
                system_prompt="Answer in haiku.",
                params={},
            ),
        ]
        for rec in cases:
            md = serialize_preset_markdown(rec)
            parsed = parse_preset_markdown(md)
            assert parsed == rec

    def test_markdown_plain_file_uses_filename_stem(self):
        parsed = parse_preset_markdown("Just a plain prompt.\n", fallback_name="PlainHelper")
        assert parsed == PresetRecord(name="PlainHelper", system_prompt="Just a plain prompt.", params={})

    def test_invalid_sampler_param_rejected(self):
        bad = json.dumps({"name": "Bad", "params": {"unknown_knob": 99}})
        with pytest.raises(PresetFormatError, match="Invalid preset params"):
            parse_preset_json(bad)

    def test_unique_preset_filenames_and_safe_slugs(self):
        names_md = unique_preset_filenames(
            [
                PresetRecord(name="Foo/Bar"),
                PresetRecord(name="Foo:Bar"),
                PresetRecord(name="Foo Bar"),
            ],
            ext="md",
        )
        assert names_md == ["Foo-Bar.md", "Foo-Bar-2.md", "Foo-Bar-3.md"]

        names_json = unique_preset_filenames(
            [PresetRecord(name="Alpha"), PresetRecord(name="alpha")],
            ext="json",
        )
        assert names_json == ["Alpha.json", "alpha-2.json"]

        assert slugify_preset_name("CON") == "CON-preset"
        assert slugify_preset_name("nul.txt") == "nul.txt-preset"
        assert ".." not in slugify_preset_name("a..b/.../c")
        assert len(slugify_preset_name("x" * 250)) <= 100

    def test_duplicate_name_within_import_batch_rejected(self, tmp_path: Path):
        (tmp_path / "a.md").write_text("---\nname: Same\n---\n\nOne\n", encoding="utf-8")
        (tmp_path / "b.md").write_text("---\nname: Same\n---\n\nTwo\n", encoding="utf-8")
        with pytest.raises(PresetFormatError, match="Duplicate preset name"):
            load_presets_from_paths([tmp_path / "a.md", tmp_path / "b.md"])


@pytest.mark.unit
class TestPresetZipSafety:
    def test_zip_roundtrip_json_and_markdown_and_safe_metadata(self):
        recs = [
            PresetRecord(name="Alpha", system_prompt="Be concise.", params={"temperature": 0.2}),
            PresetRecord(name="Beta", system_prompt=None, params={"seed": 7}),
        ]
        for fmt, ext in (("json", ".json"), ("md", ".md")):
            blob = build_presets_zip(recs, fmt=fmt)
            with zipfile.ZipFile(io.BytesIO(blob), "r") as zf:
                assert zf.testzip() is None
                assert zf.namelist() == [f"Alpha{ext}", f"Beta{ext}"]
                for info in zf.infolist():
                    assert info.create_system == 3
                    assert (info.external_attr >> 16) == 0o100644
            assert parse_presets_zip(blob) == recs

    def test_build_zip_rejects_unsafe_filenames(self):
        for bad_name in ("../escape.json", "sub/a.json", "sub\\a.json", ".hidden.json", "a..b.json", "bad\x00.json"):
            with pytest.raises(PresetFormatError):
                build_zip([(bad_name, "{}")])
        with pytest.raises(PresetFormatError, match="Duplicate filename"):
            build_zip([("Alpha.json", "{}"), ("alpha.json", "{}")])

    def test_zip_import_handles_nested_folder_and_skips_macos_junk(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("my-presets/", "")
            zf.writestr("__MACOSX/my-presets/._Alpha.json", b"\x00\x05\x16\x07binary")
            zf.writestr("my-presets/.DS_Store", b"\x00\x00\x00\x01")
            zf.writestr("my-presets/README.txt", "ignore me")
            zf.writestr("my-presets/Alpha.json", serialize_preset_json(PresetRecord(name="Alpha", system_prompt="Hi")))
            zf.writestr("my-presets/Beta.md", serialize_preset_markdown(PresetRecord(name="Beta", system_prompt="Yo")))
        parsed = parse_presets_zip(buf.getvalue())
        assert [p.name for p in parsed] == ["Alpha", "Beta"]

    def test_zip_import_rejects_path_traversal_and_absolute_paths(self):
        for bad_path in ("../evil.json", "a/../../evil.json", "/etc/passwd.json", "C:/evil.json", "a\x01.json"):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr(bad_path, serialize_preset_json(PresetRecord(name="Evil")))
            with pytest.raises(PresetFormatError, match="unsafe|Unsafe"):
                parse_presets_zip(buf.getvalue())

    def test_zip_import_rejects_symlinks(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            info = zipfile.ZipInfo("link.json")
            info.create_system = 3
            info.external_attr = 0o120777 << 16
            zf.writestr(info, "/etc/passwd")
        with pytest.raises(PresetFormatError, match="symlink"):
            parse_presets_zip(buf.getvalue())

    def test_zip_import_rejects_encrypted_entries(self):
        blob = bytearray(build_presets_zip([PresetRecord(name="Secret", system_prompt="shh")], fmt="json"))
        # Set bit 0 (encrypted) in both local header (offset 6) and central directory header
        blob[6] |= 0x01
        cd_pos = blob.index(b"PK\x01\x02")
        blob[cd_pos + 8] |= 0x01
        with pytest.raises(PresetFormatError, match="Encrypted"):
            parse_presets_zip(bytes(blob))

    def test_zip_import_rejects_decompression_bomb_even_with_small_archive(self):
        buf = io.BytesIO()
        big_prompt = "A" * 200_000
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("big.json", serialize_preset_json(PresetRecord(name="Big", system_prompt=big_prompt)))
        blob = buf.getvalue()
        assert len(blob) < 5_000  # highly compressed
        with pytest.raises(PresetFormatError, match="maximum allowed size"):
            extract_zip_preset_entries(blob, max_entry_bytes=4096)

        # Also test forged header file_size (header claims 100 bytes, actual stream inflates to 200 KB)
        forged = bytearray(blob)
        cd_pos = forged.index(b"PK\x01\x02")
        struct.pack_into("<I", forged, 22, 100)           # local header uncompressed_size
        struct.pack_into("<I", forged, cd_pos + 24, 100)  # central dir uncompressed_size
        with pytest.raises(PresetFormatError, match="maximum allowed size|Corrupt ZIP entry|size mismatch"):
            extract_zip_preset_entries(bytes(forged), max_entry_bytes=4096)

    def test_zip_import_rejects_too_many_entries_and_empty_preset_zips(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for i in range(5):
                zf.writestr(f"p{i}.json", serialize_preset_json(PresetRecord(name=f"P{i}")))
        with pytest.raises(PresetFormatError, match="too many entries"):
            extract_zip_preset_entries(buf.getvalue(), max_entries=3)

        empty_buf = io.BytesIO()
        with zipfile.ZipFile(empty_buf, "w") as zf:
            zf.writestr("notes.txt", "nothing here")
        with pytest.raises(PresetFormatError, match="No .json or .md preset files"):
            parse_presets_zip(empty_buf.getvalue())

    def test_zip_import_rejects_multi_preset_json_inside_archive(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("bulk.json", json.dumps({"presets": [{"name": "A"}]}))
        with pytest.raises(PresetFormatError, match="single preset object"):
            parse_presets_zip(buf.getvalue())

    def test_zip_import_rejects_polyglot_duplicate_paths_overlap_and_header_mismatch(self):
        valid = build_presets_zip([PresetRecord(name="Alpha", system_prompt="Hi")], fmt="json")

        # 1. Prepended polyglot bytes before ZIP magic
        with pytest.raises(PresetFormatError, match="missing ZIP header at start"):
            parse_presets_zip(b"GIF89a" + valid)

        # 2. Duplicate normalized paths inside one ZIP (case-insensitive)
        dup_buf = io.BytesIO()
        with zipfile.ZipFile(dup_buf, "w") as zf:
            zf.writestr("Alpha.json", serialize_preset_json(PresetRecord(name="Alpha")))
            zf.writestr("alpha.json", serialize_preset_json(PresetRecord(name="AlphaTwo")))
        with pytest.raises(PresetFormatError, match="Duplicate entry path"):
            parse_presets_zip(dup_buf.getvalue())

        # 3. Overlapping local entry ranges (two CD entries pointing at offset 0)
        cd_pos = valid.index(b"PK\x01\x02")
        eocd_pos = valid.index(b"PK\x05\x06")
        cd_entry = valid[cd_pos:eocd_pos]
        # Second CD entry reuses offset 0 with a distinct filename of the same length
        cd_entry_2 = bytearray(cd_entry)
        cd_entry_2[46:46 + 10] = b"Beta1.json"
        new_cd = cd_entry + bytes(cd_entry_2)
        eocd = bytearray(valid[eocd_pos:])
        struct.pack_into("<HH", eocd, 8, 2, 2)
        struct.pack_into("<II", eocd, 12, len(new_cd), cd_pos)
        overlap_zip = valid[:cd_pos] + new_cd + bytes(eocd)
        with pytest.raises(PresetFormatError, match="overlapping entries"):
            extract_zip_preset_entries(overlap_zip)

        # 4. Local-vs-central filename mismatch
        mismatched = bytearray(valid)
        mismatched[30:40] = b"Other.json"
        with pytest.raises(PresetFormatError, match="Corrupt ZIP entry|differ"):
            extract_zip_preset_entries(bytes(mismatched))

    def test_zip_import_supports_data_descriptor_entries(self):
        rec = PresetRecord(name="Streamed", system_prompt="Hello descriptor", params={"temperature": 0.4})
        plain = serialize_preset_json(rec).encode("utf-8")
        co = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
        comp = co.compress(plain) + co.flush()
        crc = zlib.crc32(plain) & 0xFFFFFFFF
        name = b"Streamed.json"
        # Local header with flag bit 3 (0x0808): crc/sizes are zeroed, followed by data descriptor
        local = struct.pack(
            "<IHHHHHIIIHH",
            0x04034B50, 20, 0x0808, 8, 0, 0x0021, 0, 0, 0, len(name), 0,
        ) + name + comp + struct.pack("<IIII", 0x08074B50, crc, len(comp), len(plain))
        cd = struct.pack(
            "<IHHHHHHIIIHHHHHII",
            0x02014B50, (3 << 8) | 20, 20, 0x0808, 8, 0, 0x0021, crc, len(comp), len(plain),
            len(name), 0, 0, 0, 0, 0o100644 << 16, 0,
        ) + name
        eocd = struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, 1, 1, len(cd), len(local), 0)
        assert parse_presets_zip(local + cd + eocd) == [rec]

    def test_batch_import_enforces_combined_size_and_count_caps(self, tmp_path: Path):
        z1 = tmp_path / "one.zip"
        z2 = tmp_path / "two.zip"
        z1.write_bytes(build_presets_zip([PresetRecord(name="A", system_prompt="x" * 200)], fmt="json"))
        z2.write_bytes(build_presets_zip([PresetRecord(name="B", system_prompt="y" * 200)], fmt="json"))
        with pytest.raises(PresetFormatError, match="maximum total"):
            load_presets_from_paths([z1, z2], max_total_bytes=350)
        with pytest.raises(PresetFormatError, match="maximum preset count"):
            load_presets_from_paths([z1, z2], max_presets=1)


@pytest.mark.unit
class TestPresetDiffAndPlan:
    def test_diff_detects_param_and_prompt_changes(self):
        existing = [
            {
                "id": "p-1",
                "name": "Pirate",
                "system_prompt": "Old line 1\nShared line",
                "params": {"temperature": 0.7, "top_k": 40},
            },
            {
                "id": "p-2",
                "name": "Same",
                "system_prompt": "Unchanged",
                "params": {"temperature": 0.5},
            },
        ]
        incoming = [
            PresetRecord(
                name="Pirate",
                system_prompt="New line 1\nShared line",
                params={"temperature": 1.2, "enable_thinking": True},
            ),
            PresetRecord(name="Same", system_prompt="Unchanged", params={"temperature": 0.5}),
            PresetRecord(name="Fresh", system_prompt="Brand new", params={}),
        ]
        plan = plan_import(incoming, existing)
        assert [i.incoming.name for i in plan.new_items] == ["Fresh"]
        assert [i.incoming.name for i in plan.changed_existing_items] == ["Pirate"]
        assert [i.incoming.name for i in plan.unchanged_existing_items] == ["Same"]

        pirate_diff = format_item_diff(plan.changed_existing_items[0])
        assert "- temperature: 0.7" in pirate_diff
        assert "+ temperature: 1.2" in pirate_diff
        assert "- top_k: 40" in pirate_diff
        assert "+ enable_thinking: true" in pirate_diff
        assert "-Old line 1" in pirate_diff
        assert "+New line 1" in pirate_diff

        combined = format_combined_diffs(plan)
        assert "=== Pirate (existing -> incoming) ===" in combined
        assert "=== Same (existing -> incoming) ===" in combined
        assert "(no differences)" in combined

    def test_composition_round_trip_json_markdown_and_diff(self):
        rec = PresetRecord(
            name="Ideogram Warm",
            external_key="shrugtools:ideogram-warm",
            composition=("shrugtools:ideogram46-t2i-neutral", "h3:lens-lighting"),
            params={"temperature": 1.0},
        )
        as_json = serialize_preset_json(rec)
        parsed_json = parse_preset_json(as_json)
        assert parsed_json.composition == ("shrugtools:ideogram46-t2i-neutral", "h3:lens-lighting")

        as_md = serialize_preset_markdown(rec)
        assert "composition:" in as_md
        parsed_md = parse_preset_markdown(as_md)
        assert parsed_md.composition == ("shrugtools:ideogram46-t2i-neutral", "h3:lens-lighting")

        inline_md = (
            "---\n"
            "name: Inline Recipe\n"
            'composition: ["a", "b"]\n'
            "---\n"
        )
        assert parse_preset_markdown(inline_md).composition == ("a", "b")

        existing = [{
            "name": "Ideogram Warm",
            "system_prompt": None,
            "params": {"temperature": 1.0},
            "composition": ["shrugtools:ideogram46-t2i-neutral"],
        }]
        plan = plan_import([rec], existing)
        assert len(plan.changed_existing_items) == 1
        assert plan.changed_existing_items[0].composition_changed is True
        assert "Composition:" in format_item_diff(plan.changed_existing_items[0])


@pytest.mark.unit
class TestHeylookCliPresets:
    def _run(self, argv: list[str], store: _MemoryPresetStore, inputs: list[str] | None = None):
        out = io.StringIO()
        err = io.StringIO()
        it = iter(inputs or [])
        prompts: list[str] = []

        def fake_input(prompt: str) -> str:
            prompts.append(prompt)
            return next(it)

        rc = cli.main(argv, store=store, out=out, err=err, input_fn=fake_input if inputs is not None else None)
        return rc, out.getvalue(), err.getvalue(), prompts

    def test_single_export_json_and_markdown(self, tmp_path: Path):
        store = _MemoryPresetStore([
            {"name": "Pirate", "system_prompt": "Talk pirate.", "params": {"temperature": 1.1}},
        ])
        json_out = tmp_path / "pirate.json"
        md_out = tmp_path / "pirate.md"

        rc, stdout, stderr, _ = self._run(["presets", "export", "Pirate", "-o", str(json_out)], store)
        assert rc == 0, stderr
        assert "Exported" in stdout
        assert parse_preset_json(json_out.read_text()).name == "Pirate"

        rc, stdout, stderr, _ = self._run(["presets", "export", "Pirate", "-o", str(md_out)], store)
        assert rc == 0, stderr
        parsed_md = parse_preset_markdown(md_out.read_text())
        assert parsed_md.name == "Pirate"
        assert parsed_md.system_prompt == "Talk pirate."
        assert parsed_md.params == {"temperature": 1.1}

    def test_bulk_export_zip_and_directories_and_rejects_single_file_ext(self, tmp_path: Path):
        store = _MemoryPresetStore([
            {"name": "Alpha", "system_prompt": "A", "params": {"temperature": 0.2}},
            {"name": "Beta", "system_prompt": "B", "params": {"top_p": 0.9}},
        ])
        # Default bulk export to .zip produces one .json per preset
        json_zip = tmp_path / "all-json.zip"
        rc, _, stderr, _ = self._run(["presets", "export", "--all", "-o", str(json_zip)], store)
        assert rc == 0, stderr
        with zipfile.ZipFile(json_zip, "r") as zf:
            assert zf.namelist() == ["Alpha.json", "Beta.json"]
        assert [p.name for p in load_presets_from_paths([json_zip])] == ["Alpha", "Beta"]

        # Bulk Markdown export to .zip produces one .md per preset
        md_zip = tmp_path / "all-md.zip"
        rc, _, stderr, _ = self._run(
            ["presets", "export", "--all", "--format", "md", "-o", str(md_zip)], store
        )
        assert rc == 0, stderr
        with zipfile.ZipFile(md_zip, "r") as zf:
            assert zf.namelist() == ["Alpha.md", "Beta.md"]
        assert [p.name for p in load_presets_from_paths([md_zip])] == ["Alpha", "Beta"]

        # Exporting multiple presets to a single .json file is refused
        rc, _, stderr, _ = self._run(["presets", "export", "--all", "-o", str(tmp_path / "all.json")], store)
        assert rc == 2
        assert "holds one preset" in stderr

        # Bulk directory export works for both JSON and Markdown (one file per preset)
        json_dir = tmp_path / "json_bundle"
        rc, _, stderr, _ = self._run(["presets", "export", "--all", "-o", str(json_dir)], store)
        assert rc == 0, stderr
        assert sorted(p.name for p in json_dir.glob("*.json")) == ["Alpha.json", "Beta.json"]

        md_dir = tmp_path / "md_bundle"
        rc, _, stderr, _ = self._run(
            ["presets", "export", "--all", "--format", "md", "-o", str(md_dir)], store
        )
        assert rc == 0, stderr
        assert sorted(p.name for p in md_dir.glob("*.md")) == ["Alpha.md", "Beta.md"]

    def test_single_import_existing_shows_diff_and_respects_cancel_or_confirm(self, tmp_path: Path):
        store = _MemoryPresetStore([
            {"name": "Pirate", "system_prompt": "Old prompt", "params": {"temperature": 0.7}},
        ])
        incoming = tmp_path / "pirate.md"
        incoming.write_text(
            "---\nname: Pirate\nparams:\n  temperature: 1.3\n---\n\nNew prompt\n",
            encoding="utf-8",
        )

        # Cancel on conflict -> no write, diff shown before prompt
        rc, stdout, stderr, prompts = self._run(["presets", "import", str(incoming)], store, inputs=["n"])
        assert rc == 0, stderr
        assert "already exists" in stdout
        assert "- temperature: 0.7" in stdout
        assert "+ temperature: 1.3" in stdout
        assert "-Old prompt" in stdout
        assert "+New prompt" in stdout
        assert len(prompts) == 1
        assert store.by_name()["Pirate"]["system_prompt"] == "Old prompt"

        # Confirm overwrite -> applied
        rc, stdout, stderr, _ = self._run(["presets", "import", str(incoming)], store, inputs=["y"])
        assert rc == 0, stderr
        assert "1 updated" in stdout
        assert store.by_name()["Pirate"]["system_prompt"] == "New prompt"
        assert store.by_name()["Pirate"]["params"] == {"temperature": 1.3}

    def test_bulk_import_lists_new_and_existing_then_combined_diff_then_apply(self, tmp_path: Path):
        store = _MemoryPresetStore([
            {"name": "Alpha", "system_prompt": "Old A", "params": {"temperature": 0.5}},
            {"name": "Same", "system_prompt": "Keep", "params": {}},
        ])
        # Multiple markdown files (one per preset)
        f1 = tmp_path / "Alpha.md"
        f2 = tmp_path / "Same.md"
        f3 = tmp_path / "Gamma.md"
        f1.write_text("---\nname: Alpha\nparams:\n  temperature: 0.9\n---\n\nNew A\n", encoding="utf-8")
        f2.write_text("---\nname: Same\n---\n\nKeep\n", encoding="utf-8")
        f3.write_text("---\nname: Gamma\n---\n\nBrand new\n", encoding="utf-8")

        # User picks 'd' to see combined diffs, then 'a' to import and apply
        rc, stdout, stderr, prompts = self._run(
            ["presets", "import", str(f1), str(f2), str(f3)],
            store,
            inputs=["d", "a"],
        )
        assert rc == 0, stderr
        assert "New (1):" in stdout
        assert "+ Gamma" in stdout
        assert "Already exist (2):" in stdout
        assert "~ Alpha (changed)" in stdout
        assert "~ Same (unchanged)" in stdout
        assert "=== Alpha (existing -> incoming) ===" in stdout
        assert "-Old A" in stdout
        assert "+New A" in stdout
        assert "Import complete: 1 created, 1 updated, 1 unchanged." in stdout
        assert len(prompts) == 2

        after = store.by_name()
        assert after["Alpha"]["system_prompt"] == "New A"
        assert after["Alpha"]["params"] == {"temperature": 0.9}
        assert after["Gamma"]["system_prompt"] == "Brand new"

    def test_bulk_import_zip_direct_apply_without_viewing_diffs(self, tmp_path: Path):
        store = _MemoryPresetStore([
            {"name": "Alpha", "system_prompt": "Old A", "params": {}},
        ])
        bundle = tmp_path / "bulk.zip"
        bundle.write_bytes(
            build_presets_zip(
                [
                    PresetRecord(name="Alpha", system_prompt="New A", params={"temperature": 0.8}),
                    PresetRecord(name="Beta", system_prompt="New B", params={}),
                ],
                fmt="json",
            )
        )
        rc, stdout, stderr, prompts = self._run(["presets", "import", str(bundle)], store, inputs=["a"])
        assert rc == 0, stderr
        assert "New (1):" in stdout
        assert "Already exist (1):" in stdout
        assert "=== Alpha" not in stdout  # Skipped combined diff view as requested
        assert len(prompts) == 1
        assert store.by_name()["Alpha"]["system_prompt"] == "New A"
        assert store.by_name()["Beta"]["system_prompt"] == "New B"

    def test_bulk_import_zip_new_only_choice_preserves_existing(self, tmp_path: Path):
        store = _MemoryPresetStore([
            {"name": "Alpha", "system_prompt": "Keep old", "params": {}},
        ])
        bundle = tmp_path / "bulk.zip"
        bundle.write_bytes(
            build_presets_zip(
                [
                    PresetRecord(name="Alpha", system_prompt="Overwrite attempt", params={}),
                    PresetRecord(name="Beta", system_prompt="New B", params={}),
                ],
                fmt="json",
            )
        )
        rc, stdout, stderr, _ = self._run(["presets", "import", str(bundle)], store, inputs=["n"])
        assert rc == 0, stderr
        assert "1 created, 1 skipped" in stdout
        assert store.by_name()["Alpha"]["system_prompt"] == "Keep old"
        assert store.by_name()["Beta"]["system_prompt"] == "New B"

    def test_direct_sqlite_flag_roundtrip(self, tmp_path: Path):
        db_file = tmp_path / "presets_test.db"
        md_file = tmp_path / "helper.md"
        md_file.write_text(
            "---\nname: Helper\nparams:\n  temperature: 0.4\n---\n\nBe helpful.\n",
            encoding="utf-8",
        )
        out = io.StringIO()
        err = io.StringIO()
        rc = cli.main(
            ["presets", "import", str(md_file), "--yes", "--db", str(db_file)],
            out=out,
            err=err,
        )
        assert rc == 0, err.getvalue()

        export_json = tmp_path / "exported.json"
        out2 = io.StringIO()
        err2 = io.StringIO()
        rc2 = cli.main(
            ["presets", "export", "Helper", "-o", str(export_json), "--db", str(db_file)],
            out=out2,
            err=err2,
        )
        assert rc2 == 0, err2.getvalue()
        got = parse_preset_json(export_json.read_text())
        assert got == PresetRecord(name="Helper", system_prompt="Be helpful.", params={"temperature": 0.4})

    def test_js_and_python_markdown_json_and_zip_roundtrip_parity(self, tmp_path: Path):
        import shutil
        import subprocess

        node = shutil.which("node")
        if not node:
            pytest.skip("node not installed")

        presets = [
            PresetRecord(
                name="Code Reviewer: Strict #1",
                system_prompt="Line 1\n\n---\n\nLine 2",
                params={"temperature": 0.3, "top_k": 20, "enable_thinking": True, "reasoning_effort": "medium"},
            ),
            PresetRecord(
                name="Settings Only",
                system_prompt=None,
                params={"temperature": 0.0, "seed": 42},
            ),
            PresetRecord(
                name="Synced Prepender",
                system_prompt="Always stay concise.",
                params={"temperature": 0.7, "thinking_budget_tokens": 0},
                external_key="writing/concise",
                prompt_mode="prepend",
            ),
        ]
        py_md = serialize_preset_markdown(presets[0])
        py_md_meta = serialize_preset_markdown(presets[2])
        py_json_meta = serialize_preset_json(presets[2])
        py_zip_json = tmp_path / "from-py-json.zip"
        py_zip_md = tmp_path / "from-py-md.zip"
        py_zip_json.write_bytes(build_presets_zip(presets, fmt="json"))
        py_zip_md.write_bytes(build_presets_zip(presets, fmt="md"))

        js_zip_json = tmp_path / "from-js-json.zip"
        js_zip_md = tmp_path / "from-js-md.zip"

        script = (
            "import assert from 'node:assert/strict';"
            "import fs from 'node:fs';"
            "import { buildPresetsZip, parsePresetInputs, parsePresetJson, parsePresetMarkdown, serializePresetJson, serializePresetMarkdown } from './frontend/js/preset-io.js';"
            f"const pyMd = {json.dumps(py_md)};"
            "const parsed = parsePresetMarkdown(pyMd);"
            "const jsMd = serializePresetMarkdown(parsed);"
            "assert.equal(jsMd, pyMd);"
            f"const pyMdMeta = {json.dumps(py_md_meta)};"
            f"const pyJsonMeta = {json.dumps(py_json_meta)};"
            "assert.equal(serializePresetMarkdown(parsePresetMarkdown(pyMdMeta)), pyMdMeta);"
            "assert.equal(serializePresetJson(parsePresetJson(pyJsonMeta)), pyJsonMeta);"
            f"const fromPyJson = await parsePresetInputs([{{ name: 'from-py-json.zip', bytes: fs.readFileSync({json.dumps(str(py_zip_json))}) }}]);"
            f"const fromPyMd = await parsePresetInputs([{{ name: 'from-py-md.zip', bytes: fs.readFileSync({json.dumps(str(py_zip_md))}) }}]);"
            "assert.deepEqual(fromPyJson, fromPyMd);"
            f"fs.writeFileSync({json.dumps(str(js_zip_json))}, buildPresetsZip(fromPyJson, 'json'));"
            f"fs.writeFileSync({json.dumps(str(js_zip_md))}, buildPresetsZip(fromPyMd, 'md'));"
        )
        repo_root = Path(__file__).resolve().parents[2]
        proc = subprocess.run([node, "--input-type=module", "-e", script], cwd=repo_root, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr

        for zip_path in (js_zip_json, js_zip_md):
            with zipfile.ZipFile(zip_path, "r") as zf:
                assert zf.testzip() is None
                for info in zf.infolist():
                    assert info.create_system == 3
                    assert (info.external_attr >> 16) == 0o100644
            assert load_presets_from_paths([zip_path]) == presets

    def test_http_store_roundtrip_with_api_key(self, monkeypatch):
        import urllib.error
        import urllib.request

        state: list[dict] = []
        seen: list[tuple[str, str, str | None]] = []

        class _FakeResp:
            def __init__(self, payload: dict):
                self._bytes = json.dumps(payload).encode("utf-8")

            def read(self):
                return self._bytes

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def fake_urlopen(req: urllib.request.Request, timeout: float = 15.0):
            key = req.get_header("X-api-key")
            seen.append((req.get_method(), req.full_url, key))
            if key != "secret-token":
                raise urllib.error.HTTPError(
                    req.full_url, 401, "Unauthorized", {}, io.BytesIO(b'{"detail":"auth required"}')
                )
            if req.get_method() == "GET":
                return _FakeResp({"presets": state, "total": len(state)})
            if req.get_method() == "POST":
                body = json.loads(req.data.decode("utf-8"))
                row = {"id": "p-1", **body}
                state.append(row)
                return _FakeResp(row)
            if req.get_method() == "PUT":
                body = json.loads(req.data.decode("utf-8"))
                state[0].update(body)
                return _FakeResp(state[0])
            raise AssertionError(f"Unexpected method: {req.get_method()}")

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

        bad_store = cli._HttpPresetStore("http://127.0.0.1:8000", api_key="wrong")
        with pytest.raises(cli.StoreError, match="Authentication required"):
            bad_store.list_presets()

        http_store = cli._HttpPresetStore("http://127.0.0.1:8000", api_key="secret-token")
        assert http_store.list_presets() == []
        created = http_store.create_preset(PresetRecord(name="One", system_prompt="Hi", params={"temperature": 0.5}))
        assert created["id"] == "p-1"
        updated = http_store.update_preset("p-1", PresetRecord(name="One", system_prompt="Bye", params={"temperature": 0.8}))
        assert updated["system_prompt"] == "Bye"
        assert seen[1:] == [
            ("GET", "http://127.0.0.1:8000/v1/presets", "secret-token"),
            ("POST", "http://127.0.0.1:8000/v1/presets", "secret-token"),
            ("PUT", "http://127.0.0.1:8000/v1/presets/p-1", "secret-token"),
        ]
