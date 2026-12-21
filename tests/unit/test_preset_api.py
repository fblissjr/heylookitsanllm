# tests/unit/test_preset_api.py
"""HTTP contract for /v1/presets (preset_api.py).

Runs the router on a minimal FastAPI app with an in-memory store -- no
server, no model loads. The db layer is covered in test_preset_store.py;
these tests pin the status-code mapping (409 name collision, 400 bad
fields, 404 unknown id) and the wire shapes.
"""

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from heylook_llm import db
from heylook_llm.preset_api import preset_router


@pytest_asyncio.fixture
async def client():
    app = FastAPI()
    app.include_router(preset_router)
    app.state.db = await db.get_connection(path=":memory:")
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    await app.state.db.close()


@pytest.mark.unit
class TestPresetEndpoints:
    @pytest.mark.asyncio
    async def test_create_and_list(self, client):
        res = await client.post("/v1/presets", json={
            "name": "pirate",
            "system_prompt": "Talk like a pirate.",
            "params": {"temperature": 1.2},
        })
        assert res.status_code == 201
        created = res.json()
        assert created["name"] == "pirate"
        assert created["params"] == {"temperature": 1.2}

        res = await client.get("/v1/presets")
        assert res.status_code == 200
        body = res.json()
        assert body["total"] == 1
        assert body["presets"][0]["id"] == created["id"]

    @pytest.mark.asyncio
    async def test_duplicate_name_is_409(self, client):
        await client.post("/v1/presets", json={"name": "dup"})
        res = await client.post("/v1/presets", json={"name": "dup"})
        assert res.status_code == 409

    @pytest.mark.asyncio
    async def test_blank_name_is_400(self, client):
        res = await client.post("/v1/presets", json={"name": "  "})
        assert res.status_code == 400

    @pytest.mark.asyncio
    async def test_update_partial(self, client):
        created = (await client.post("/v1/presets", json={
            "name": "v1", "system_prompt": "old", "params": {"top_k": 1},
        })).json()
        res = await client.put(f"/v1/presets/{created['id']}", json={"system_prompt": "new"})
        assert res.status_code == 200
        updated = res.json()
        assert updated["system_prompt"] == "new"
        assert updated["name"] == "v1"
        assert updated["params"] == {"top_k": 1}

    @pytest.mark.asyncio
    async def test_update_can_clear_system_prompt(self, client):
        created = (await client.post("/v1/presets", json={
            "name": "clearable", "system_prompt": "x",
        })).json()
        res = await client.put(f"/v1/presets/{created['id']}", json={"system_prompt": None})
        assert res.status_code == 200
        assert res.json()["system_prompt"] is None

    @pytest.mark.asyncio
    async def test_update_rename_collision_is_409(self, client):
        await client.post("/v1/presets", json={"name": "a"})
        b = (await client.post("/v1/presets", json={"name": "b"})).json()
        res = await client.put(f"/v1/presets/{b['id']}", json={"name": "a"})
        assert res.status_code == 409

    @pytest.mark.asyncio
    async def test_update_no_fields_is_400(self, client):
        created = (await client.post("/v1/presets", json={"name": "nofields"})).json()
        res = await client.put(f"/v1/presets/{created['id']}", json={})
        assert res.status_code == 400

    @pytest.mark.asyncio
    async def test_update_unknown_id_is_404(self, client):
        res = await client.put("/v1/presets/ghost", json={"name": "x"})
        assert res.status_code == 404

    @pytest.mark.asyncio
    async def test_delete(self, client):
        created = (await client.post("/v1/presets", json={"name": "gone"})).json()
        res = await client.delete(f"/v1/presets/{created['id']}")
        assert res.status_code == 200
        res = await client.delete(f"/v1/presets/{created['id']}")
        assert res.status_code == 404

    @pytest.mark.asyncio
    async def test_get_preset_by_id_or_external_key_and_key_conflict(self, client):
        res = await client.post("/v1/presets", json={
            "name": "Copy Editor",
            "system_prompt": "Tighten prose.",
            "external_key": "writing/editor",
            "prompt_mode": "prepend",
        })
        assert res.status_code == 201
        created = res.json()
        assert created["external_key"] == "writing/editor"
        assert created["prompt_mode"] == "prepend"
        assert created["prompt_sha256"] == db.compute_prompt_sha256("Tighten prose.")

        by_id = await client.get(f"/v1/presets/{created['id']}")
        assert by_id.status_code == 200
        assert by_id.json()["id"] == created["id"]

        by_key = await client.get("/v1/presets/writing%2Feditor")
        assert by_key.status_code == 200
        assert by_key.json()["id"] == created["id"]

        miss = await client.get("/v1/presets/no-such-key")
        assert miss.status_code == 404

        dup_key = await client.post("/v1/presets", json={
            "name": "Another Editor",
            "external_key": "writing/editor",
        })
        assert dup_key.status_code == 409


@pytest.mark.unit
class TestPresetSyncEndpoint:
    @pytest.mark.asyncio
    async def test_sync_dry_run_apply_rename_safe_and_three_way_auto_update(self, client):
        # 1. Dry-run plans creates without writing.
        batch_v1 = [
            {
                "external_key": "writing/editor",
                "name": "Copy Editor",
                "system_prompt": "Edit cleanly v1.",
                "params": {"temperature": 0.6},
                "prompt_mode": "prepend",
            },
            {
                "external_key": "writing/proof",
                "name": "Proofreader",
                "system_prompt": "Fix typos v1.",
            },
        ]
        dry = await client.post("/v1/presets/sync", json={"presets": batch_v1})
        assert dry.status_code == 200
        dry_body = dry.json()
        assert dry_body["mode"] == "dry_run"
        assert dry_body["counts"] == {"create": 2, "update": 0, "skip_existing": 0, "unchanged": 0, "total": 2}
        assert (await client.get("/v1/presets")).json()["total"] == 0

        # 2. Apply creates both with seeded_sha256 == prompt_sha256.
        applied = await client.post("/v1/presets/sync", json={"presets": batch_v1, "mode": "apply"})
        assert applied.status_code == 200
        ap_body = applied.json()
        assert ap_body["counts"]["create"] == 2
        editor_id = ap_body["actions"][0]["preset_id"]
        proof_id = ap_body["actions"][1]["preset_id"]
        assert ap_body["actions"][0]["seeded_sha256"] == ap_body["actions"][0]["prompt_sha256"]

        # 3. Re-running identical payload is unchanged.
        again = await client.post("/v1/presets/sync", json={"presets": batch_v1, "mode": "apply"})
        assert again.json()["counts"] == {"create": 0, "update": 0, "skip_existing": 0, "unchanged": 2, "total": 2}

        # 4. User renames Copy Editor in UI (untouched prompt), and edits Proofreader prompt.
        r1 = await client.put(f"/v1/presets/{editor_id}", json={"name": "My Renamed Editor"})
        assert r1.status_code == 200
        r2 = await client.put(f"/v1/presets/{proof_id}", json={"system_prompt": "User custom proof prompt."})
        assert r2.status_code == 200

        # 5. Upstream pushes v2 with auto_update=True, sync_params=False:
        #    - Editor: matched by external_key, prompt untouched -> auto-updates prompt,
        #      PRESERVES renamed name "My Renamed Editor" and existing params!
        #    - Proofreader: user edited prompt -> skip_existing with remote_system_prompt!
        batch_v2 = [
            {
                "external_key": "writing/editor",
                "name": "Copy Editor",
                "system_prompt": "Edit cleanly v2.",
                "params": {"temperature": 1.1},
            },
            {
                "external_key": "writing/proof",
                "name": "Proofreader",
                "system_prompt": "Fix typos v2.",
            },
        ]
        res_v2 = await client.post(
            "/v1/presets/sync",
            json={"presets": batch_v2, "mode": "apply", "auto_update": True},
        )
        assert res_v2.status_code == 200
        v2 = res_v2.json()
        assert v2["counts"] == {"create": 0, "update": 1, "skip_existing": 1, "unchanged": 0, "total": 2}

        ed_act = next(a for a in v2["actions"] if a["external_key"] == "writing/editor")
        assert ed_act["action"] == "update"
        assert ed_act["name"] == "My Renamed Editor"
        assert ed_act["seeded_sha256"] == db.compute_prompt_sha256("Edit cleanly v2.")

        stored_ed = (await client.get(f"/v1/presets/{editor_id}")).json()
        assert stored_ed["name"] == "My Renamed Editor"
        assert stored_ed["system_prompt"] == "Edit cleanly v2."
        assert stored_ed["params"] == {"temperature": 0.6}  # sync_params=False preserved params
        assert stored_ed["prompt_mode"] == "prepend"        # omitted prompt_mode preserved

        pr_act = next(a for a in v2["actions"] if a["external_key"] == "writing/proof")
        assert pr_act["action"] == "skip_existing"
        assert pr_act["remote_system_prompt"] == "User custom proof prompt."
        assert len(pr_act["prompt_diff"]) > 0

        # 6. overwrite=True forces Proofreader update and refreshes seeded_sha256.
        res_ow = await client.post(
            "/v1/presets/sync",
            json={"presets": [batch_v2[1]], "mode": "apply", "overwrite": True},
        )
        assert res_ow.status_code == 200
        assert res_ow.json()["actions"][0]["action"] == "update"
        stored_pr = (await client.get(f"/v1/presets/{proof_id}")).json()
        assert stored_pr["system_prompt"] == "Fix typos v2."
        assert stored_pr["seeded_sha256"] == stored_pr["prompt_sha256"]

    @pytest.mark.asyncio
    async def test_sync_name_match_stamping_unseeded_guard_and_conflicts(self, client):
        # Manually created preset has seeded_sha256=None and external_key=None.
        manual = (await client.post("/v1/presets", json={
            "name": "Manual",
            "system_prompt": "Handcrafted.",
            "params": {"temperature": 0.5},
        })).json()

        # auto_update=True must NOT clobber an unseeded manual preset when prompt differs.
        skip = await client.post("/v1/presets/sync", json={
            "presets": [{"external_key": "manual/key", "name": "Manual", "system_prompt": "New upstream."}],
            "mode": "apply",
            "auto_update": True,
        })
        assert skip.status_code == 200
        assert skip.json()["actions"][0]["action"] == "skip_existing"
        assert (await client.get(f"/v1/presets/{manual['id']}")).json()["external_key"] is None

        # Identical prompt matched by name stamps external_key cleanly.
        stamp = await client.post("/v1/presets/sync", json={
            "presets": [{"external_key": "manual/key", "name": "Manual", "system_prompt": "Handcrafted."}],
            "mode": "apply",
        })
        assert stamp.status_code == 200
        assert stamp.json()["actions"][0]["action"] == "update"
        stamped = (await client.get("/v1/presets/manual%2Fkey")).json()
        assert stamped["id"] == manual["id"]
        assert stamped["seeded_sha256"] == stamped["prompt_sha256"]

        # Claiming the same name under a different external_key -> 409.
        collision = await client.post("/v1/presets/sync", json={
            "presets": [{"external_key": "other/key", "name": "Manual", "system_prompt": "Handcrafted."}],
            "mode": "apply",
        })
        assert collision.status_code == 409

        # Duplicate external_key inside batch -> 409 before any writes.
        dup_batch = await client.post("/v1/presets/sync", json={
            "presets": [
                {"external_key": "dup/k", "name": "One", "system_prompt": "A"},
                {"external_key": "dup/k", "name": "Two", "system_prompt": "B"},
            ],
            "mode": "apply",
        })
        assert dup_batch.status_code == 409
        assert await client.get("/v1/presets/dup%2Fk") is not None
        assert (await client.get("/v1/presets/dup%2Fk")).status_code == 404

        # Invalid SamplerParams -> 422.
        bad = await client.post("/v1/presets/sync", json={
            "presets": [{"name": "Bad", "params": {"unknown_knob": 99}}],
        })
        assert bad.status_code == 422


@pytest.mark.unit
class TestPresetResolveEndpoints:
    @pytest_asyncio.fixture
    async def resolve_client(self, tmp_path):
        from types import SimpleNamespace
        from heylook_llm.config import GGUFModelConfig, MLXModelConfig, ModelConfig

        # 1. Qwen4-like MLX dir: thinking switch + depth (off_rejects_depth) + thinking_budget + layer_contrast + system_media
        qwen_dir = tmp_path / "qwen4"
        qwen_dir.mkdir()
        (qwen_dir / "config.json").write_text(
            '{"model_type": "qwen3_5", "num_hidden_layers": 24, "vision_config": {"hidden_size": 768}}',
            encoding="utf-8",
        )
        (qwen_dir / "chat_template.jinja").write_text(
            "{% for m in messages %}"
            "{% if m['content'] is string %}{{ m['content'] }}"
            "{% else %}{% for p in m['content'] %}{% if p['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ p['text'] }}{% endif %}{% endfor %}{% endif %}"
            "{% endfor %}"
            "{% if enable_thinking is defined and not enable_thinking %}"
            "{% if reasoning_effort is defined and reasoning_effort %}{{ raise_exception('cannot combine') }}{% endif %}"
            "<think>\n\n</think>"
            "{% else %}"
            "{% set _eff = reasoning_effort | default('medium') %}"
            "{% if _eff == 'low' %}[LOW]{% elif _eff == 'high' %}[HIGH]{% else %}[MED]{% endif %}"
            "<think>"
            "{% endif %}",
            encoding="utf-8",
        )

        # 2. Gemma4-like MLX dir: thinking switch + thinking_budget + layer_contrast, NO depth, NO system_media
        gemma_dir = tmp_path / "gemma4"
        gemma_dir.mkdir()
        (gemma_dir / "config.json").write_text(
            '{"model_type": "gemma4", "num_hidden_layers": 24}',
            encoding="utf-8",
        )
        (gemma_dir / "chat_template.jinja").write_text(
            "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
            "{% if enable_thinking is defined and enable_thinking %}<|channel>thought\n<channel|>{% endif %}",
            encoding="utf-8",
        )

        # 3. Gemma4-vision MLX dir: vision WITHOUT native system_media (tests first_user hoisting)
        gemma_vis_dir = tmp_path / "gemma4_vision"
        gemma_vis_dir.mkdir()
        (gemma_vis_dir / "config.json").write_text(
            '{"model_type": "gemma4", "num_hidden_layers": 24, "vision_config": {"hidden_size": 768}}',
            encoding="utf-8",
        )
        (gemma_vis_dir / "chat_template.jinja").write_text(
            "{% for m in messages %}"
            "{% if m['role'] == 'system' %}{{ m['role'] }}: {{ m['content'] if m['content'] is string else ' ' }}\n"
            "{% else %}{{ m['role'] }}: "
            "{% if m['content'] is string %}{{ m['content'] }}"
            "{% else %}{% for p in m['content'] %}{% if p['type'] == 'image' %}<|image|>{% else %}{{ p['text'] }}{% endif %}{% endfor %}{% endif %}\n"
            "{% endif %}{% endfor %}"
            "{% if enable_thinking is defined and enable_thinking %}<|channel>thought\n<channel|>{% endif %}",
            encoding="utf-8",
        )

        # 4. GGUF model: thinking + thinking_budget, NO MLX-only keys, NO depth
        gguf_file = tmp_path / "model.gguf"
        gguf_file.write_bytes(b"")

        models = [
            ModelConfig(
                id="qwen4-mlx",
                provider="mlx",
                config=MLXModelConfig(model_path=str(qwen_dir), modalities=["text", "vision"]),
            ),
            ModelConfig(
                id="gemma4-mlx",
                provider="mlx",
                config=MLXModelConfig(model_path=str(gemma_dir), modalities=["text"]),
            ),
            ModelConfig(
                id="gemma4-vision-mlx",
                provider="mlx",
                config=MLXModelConfig(model_path=str(gemma_vis_dir), modalities=["text", "vision"]),
            ),
            ModelConfig(
                id="llama-gguf",
                provider="gguf",
                config=GGUFModelConfig(model_path=str(gguf_file), supports_thinking=True),
            ),
        ]

        load_calls: list[str] = []

        class _StaticRouter:
            app_config = SimpleNamespace(models=models)

            def get_loaded_models(self):
                return {}

            def get_provider(self, model_id):
                load_calls.append(model_id)
                raise AssertionError("resolve must never load an unloaded model")

        app = FastAPI()
        app.include_router(preset_router)
        app.state.db = await db.get_connection(path=":memory:")
        app.state.router_instance = _StaticRouter()
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            yield c, load_calls
        await app.state.db.close()

    @pytest.mark.asyncio
    async def test_resolve_chaining_media_capability_filtering_and_messages_compat(self, resolve_client):
        from heylook_llm.schema.messages import MessageCreateRequest

        client, load_calls = resolve_client
        png_1px = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
        )

        p_base = (await client.post("/v1/presets", json={
            "name": "Noir Voice",
            "external_key": "style/noir",
            "system_prompt": "Write hardboiled prose.",
            "prompt_mode": "prepend",
            "system_media": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_1px}}
            ],
            "params": {
                "temperature": 1.0,
                "enable_thinking": True,
                "reasoning_effort": "low",
                "thinking_budget_tokens": 384,
                "layer_contrast": 0.8,
            },
        })).json()

        p_append = (await client.post("/v1/presets", json={
            "name": "Keep Short",
            "external_key": "rule/short",
            "system_prompt": "Under 200 words.",
            "prompt_mode": "append",
            "params": {"temperature": 1.15},
        })).json()

        (await client.post("/v1/presets", json={
            "name": "Settings Only",
            "system_prompt": None,
            "params": {"top_p": 1.0},
        })).json()

        # 1. Resolve chain on Qwen4: all capabilities supported, system_media inlined to base64!
        r_qwen = await client.post("/v1/presets/resolve", json={
            "presets": ["style/noir", p_append["id"], "Settings Only"],
            "model": "qwen4-mlx",
            "system": "Base context.",
            "params": {"thinking_budget_tokens": 0},  # explicit uncap sentinel
        })
        assert r_qwen.status_code == 200
        qwen = r_qwen.json()
        assert qwen["dropped"] == []
        assert qwen["system_media_placement"] == "native"
        assert [p["name"] for p in qwen["resolved_presets"]] == ["Noir Voice", "Keep Short", "Settings Only"]
        payload = qwen["messages_payload"]
        assert payload["model"] == "qwen4-mlx"
        assert payload["temperature"] == 1.15
        assert payload["top_p"] == 1.0
        assert payload["layer_contrast"] == 0.8
        assert payload["reasoning_effort"] == "low"
        assert payload["thinking"] == {"type": "enabled", "budget_tokens": 0}
        assert "enable_thinking" not in payload
        assert "thinking_budget_tokens" not in payload
        assert isinstance(payload["system"], list)
        assert payload["system"][0] == {
            "type": "text",
            "text": "Write hardboiled prose.\n\nBase context.\n\nUnder 200 words.",
        }
        assert payload["system"][1]["type"] == "image"
        assert payload["system"][1]["source"]["type"] == "base64"
        assert payload["system"][1]["source"]["data"] == png_1px
        # Must validate directly as MessageCreateRequest!
        MessageCreateRequest.model_validate({
            **payload,
            "messages": [{"role": "user", "content": "Go"}],
        })

        # 2. Qwen4 with caller enable_thinking=False: off_rejects_depth drops reasoning_effort
        #    and thinking-off drops thinking_budget_tokens.
        r_qwen_off = await client.post("/v1/presets/resolve", json={
            "presets": ["style/noir"],
            "model": "qwen4-mlx",
            "params": {"enable_thinking": False},
        })
        assert r_qwen_off.status_code == 200
        qoff = r_qwen_off.json()
        dropped_keys = {d["key"] for d in qoff["dropped"]}
        assert dropped_keys == {"reasoning_effort", "thinking_budget_tokens"}
        assert qoff["messages_payload"]["thinking"] == {"type": "disabled"}
        assert "reasoning_effort" not in qoff["messages_payload"]
        MessageCreateRequest.model_validate({
            **qoff["messages_payload"],
            "messages": [{"role": "user", "content": "Go"}],
        })

        # 3. Gemma4 (text-only): drops reasoning_effort and system_media, keeps thinking_budget + layer_contrast.
        r_gemma = await client.post("/v1/presets/resolve", json={
            "presets": ["style/noir"],
            "model": "gemma4-mlx",
        })
        assert r_gemma.status_code == 200
        gemma = r_gemma.json()
        assert {d["key"] for d in gemma["dropped"]} == {"reasoning_effort", "system_media"}
        assert gemma["system_media_placement"] == "dropped"
        assert gemma["resolved_system_media"] == []
        assert gemma["messages_payload"]["system"] == "Write hardboiled prose."
        assert gemma["messages_payload"]["thinking"] == {"type": "enabled", "budget_tokens": 384}
        assert gemma["messages_payload"]["layer_contrast"] == 0.8
        MessageCreateRequest.model_validate({
            **gemma["messages_payload"],
            "messages": [{"role": "user", "content": "Go"}],
        })

        # 3b. Gemma4-vision (vision WITHOUT native system_media): preserves resolved_system_media
        #     with system_media_placement="first_user" while keeping messages_payload.system plain text.
        r_gemma_vis = await client.post("/v1/presets/resolve", json={
            "presets": ["style/noir"],
            "model": "gemma4-vision-mlx",
        })
        assert r_gemma_vis.status_code == 200
        gemma_vis = r_gemma_vis.json()
        assert {d["key"] for d in gemma_vis["dropped"]} == {"reasoning_effort"}
        assert gemma_vis["system_media_placement"] == "first_user"
        assert gemma_vis["messages_payload"]["system"] == "Write hardboiled prose."
        assert len(gemma_vis["resolved_system_media"]) == 1
        assert gemma_vis["resolved_system_media"][0]["source"]["type"] == "base64"
        assert gemma_vis["resolved_system_media"][0]["source"]["data"] == png_1px
        MessageCreateRequest.model_validate({
            **gemma_vis["messages_payload"],
            "messages": [{"role": "user", "content": [*gemma_vis["resolved_system_media"], {"type": "text", "text": "Go"}]}],
        })
        # Compact URL mode also preserves system_media for first_user models
        r_gemma_vis_url = await client.post("/v1/presets/resolve", json={
            "presets": ["style/noir"],
            "model": "gemma4-vision-mlx",
            "inline_media": False,
        })
        assert r_gemma_vis_url.status_code == 200
        assert r_gemma_vis_url.json()["system_media_placement"] == "first_user"
        assert r_gemma_vis_url.json()["resolved_system_media"][0]["source"]["type"] == "url"

        # 4. GGUF (text-only): drops layer_contrast (MLX-only), reasoning_effort, and system_media.
        r_gguf = await client.post("/v1/presets/resolve", json={
            "presets": ["style/noir"],
            "model": "llama-gguf",
            "system_override": "Override prompt.",
        })
        assert r_gguf.status_code == 200
        gguf = r_gguf.json()
        assert {d["key"] for d in gguf["dropped"]} == {"layer_contrast", "reasoning_effort", "system_media"}
        assert gguf["messages_payload"]["system"] == "Override prompt."
        assert gguf["messages_payload"]["thinking"] == {"type": "enabled", "budget_tokens": 384}
        MessageCreateRequest.model_validate({
            **gguf["messages_payload"],
            "messages": [{"role": "user", "content": "Go"}],
        })

        # 5. GET convenience wrapper by id and external_key.
        r_get = await client.get("/v1/presets/style%2Fnoir/resolve?model=gemma4-mlx")
        assert r_get.status_code == 200
        assert r_get.json()["messages_payload"]["thinking"] == {"type": "enabled", "budget_tokens": 384}

        r_get_id = await client.get(f"/v1/presets/{p_base['id']}/resolve?model=gemma4-mlx")
        assert r_get_id.status_code == 200

        # 404 on unknown preset or unknown model.
        assert (await client.post("/v1/presets/resolve", json={"presets": ["missing"], "model": "qwen4-mlx"})).status_code == 404
        assert (await client.post("/v1/presets/resolve", json={"presets": ["style/noir"], "model": "no-model"})).status_code == 404
        assert (await client.get("/v1/presets/missing/resolve?model=qwen4-mlx")).status_code == 404

        # Unloaded models were NEVER loaded.
        assert load_calls == []

    @pytest.mark.asyncio
    async def test_kind_namespace_filters_recipes_cycles_missing_ref_and_resolved_params(self, resolve_client):
        client, load_calls = resolve_client
        png_1px = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
        )

        # Create one preset of every server-derived kind across namespaces.
        p_base = (await client.post("/v1/presets", json={
            "name": "Ideogram Neutral",
            "external_key": "shrugtools:ideogram46-t2i-neutral",
            "system_prompt": "Neutral T2I contract.",
            "system_media": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_1px}}
            ],
        })).json()
        assert p_base["kind"] == "base"
        assert p_base["namespace"] == "shrugtools"

        p_lens = (await client.post("/v1/presets", json={
            "name": "Lighting Warm",
            "external_key": "h3:lens-lighting-warm",
            "system_prompt": "Warm tungsten lighting.",
            "prompt_mode": "append",
        })).json()
        assert p_lens["kind"] == "addon"
        assert p_lens["namespace"] == "h3"

        p_sampler = (await client.post("/v1/presets", json={
            "name": "Creative Pure MinP",
            "params": {"temperature": 1.0, "min_p": 0.05, "top_k": 0, "enable_thinking": True, "thinking_budget_tokens": 384},
        })).json()
        assert p_sampler["kind"] == "sampler"
        assert p_sampler["namespace"] is None

        p_bundle = (await client.post("/v1/presets", json={
            "name": "Legacy Coupled",
            "system_prompt": "Old bundle.",
            "params": {"temperature": 0.7},
        })).json()
        assert p_bundle["kind"] == "bundle"
        assert p_bundle["namespace"] is None

        p_recipe = (await client.post("/v1/presets", json={
            "name": "Ideogram Warm Recipe",
            "external_key": "shrugtools:ideogram46-warm-recipe",
            "composition": [
                "shrugtools:ideogram46-t2i-neutral",
                "h3:lens-lighting-warm",
                p_sampler["id"],
            ],
        })).json()
        assert p_recipe["kind"] == "recipe"
        assert p_recipe["namespace"] == "shrugtools"
        assert p_recipe["composition"] == [
            "shrugtools:ideogram46-t2i-neutral",
            "h3:lens-lighting-warm",
            p_sampler["id"],
        ]

        # Server-side list filtering by kind and namespace (including empty string for personal).
        assert [p["name"] for p in (await client.get("/v1/presets?kind=addon")).json()["presets"]] == ["Lighting Warm"]
        assert (await client.get("/v1/presets?kind=lens")).status_code == 422
        assert [p["name"] for p in (await client.get("/v1/presets?kind=recipe")).json()["presets"]] == ["Ideogram Warm Recipe"]
        assert [p["name"] for p in (await client.get("/v1/presets?kind=sampler")).json()["presets"]] == ["Creative Pure MinP"]
        assert [p["name"] for p in (await client.get("/v1/presets?kind=bundle")).json()["presets"]] == ["Legacy Coupled"]
        assert {p["name"] for p in (await client.get("/v1/presets?namespace=shrugtools")).json()["presets"]} == {
            "Ideogram Neutral",
            "Ideogram Warm Recipe",
        }
        assert {p["name"] for p in (await client.get("/v1/presets?namespace=")).json()["presets"]} == {
            "Creative Pure MinP",
            "Legacy Coupled",
        }

        # Resolve recipe by GET and POST (inline_media=False preserves compact blob URL ref).
        r_res = await client.post("/v1/presets/resolve", json={
            "presets": ["shrugtools:ideogram46-warm-recipe"],
            "model": "qwen4-mlx",
            "inline_media": False,
        })
        assert r_res.status_code == 200
        body = r_res.json()
        assert body["resolved_system_prompt"] == "Neutral T2I contract.\n\nWarm tungsten lighting."
        assert body["resolved_params"] == {
            "enable_thinking": True,
            "thinking_budget_tokens": 384,
            "temperature": 1.0,
            "min_p": 0.05,
            "top_k": 0,
        }
        assert len(body["resolved_system_media"]) == 1
        assert body["resolved_system_media"][0]["source"]["type"] == "url"
        assert "/v1/presets/" in body["resolved_system_media"][0]["source"]["url"]
        assert [(p["name"], p["kind"], p["namespace"]) for p in body["resolved_presets"]] == [
            ("Ideogram Neutral", "base", "shrugtools"),
            ("Lighting Warm", "addon", "h3"),
            ("Creative Pure MinP", "sampler", None),
        ]

        # Editing the referenced lens updates the recipe live on next resolve (zero stale copies).
        r_edit = await client.put(f"/v1/presets/{p_lens['id']}", json={
            "system_prompt": "Warm tungsten 35mm lighting.",
        })
        assert r_edit.status_code == 200
        r_get_res = await client.get("/v1/presets/shrugtools:ideogram46-warm-recipe/resolve?model=qwen4-mlx")
        assert r_get_res.status_code == 200
        assert r_get_res.json()["resolved_system_prompt"] == (
            "Neutral T2I contract.\n\nWarm tungsten 35mm lighting."
        )
        assert r_get_res.json()["resolved_system_media"][0]["source"]["type"] == "base64"

        # Cycle detection (A -> B -> A) -> 400.
        r_a = (await client.post("/v1/presets", json={"name": "Cycle A", "composition": ["Cycle B"]})).json()
        await client.post("/v1/presets", json={"name": "Cycle B", "composition": [r_a["id"]]})
        r_cyc = await client.post("/v1/presets/resolve", json={"presets": ["Cycle A"], "model": "qwen4-mlx"})
        assert r_cyc.status_code == 400
        assert "cycle" in r_cyc.json()["detail"].lower()

        # Max depth guard (chain > 4 deep) -> 400.
        prev = "Ideogram Neutral"
        for i in range(5):
            r_d = (await client.post("/v1/presets", json={"name": f"Depth {i}", "composition": [prev]})).json()
            prev = r_d["id"]
        r_deep = await client.post("/v1/presets/resolve", json={"presets": [prev], "model": "qwen4-mlx"})
        assert r_deep.status_code == 400
        assert "depth" in r_deep.json()["detail"].lower()

        # Deleting a referenced lens makes resolving the recipe fail loud (404 naming missing ref + parent).
        assert (await client.delete(f"/v1/presets/{p_lens['id']}")).status_code == 200
        r_missing = await client.post("/v1/presets/resolve", json={
            "presets": ["shrugtools:ideogram46-warm-recipe"],
            "model": "qwen4-mlx",
        })
        assert r_missing.status_code == 404
        assert "h3:lens-lighting-warm" in r_missing.json()["detail"]
        assert "Ideogram Warm Recipe" in r_missing.json()["detail"]

        # POST /v1/presets/sync preserves and updates composition cleanly.
        r_sync = await client.post("/v1/presets/sync", json={
            "mode": "apply",
            "presets": [{
                "external_key": "h3:synced-recipe",
                "name": "Synced Recipe",
                "composition": ["shrugtools:ideogram46-t2i-neutral", p_sampler["id"]],
            }],
        })
        assert r_sync.status_code == 200
        synced = (await client.get("/v1/presets/h3:synced-recipe")).json()
        assert synced["kind"] == "recipe"
        assert synced["namespace"] == "h3"
        assert synced["composition"] == ["shrugtools:ideogram46-t2i-neutral", p_sampler["id"]]

        # Unloaded models were NEVER loaded.
        assert load_calls == []

    @pytest.mark.asyncio
    async def test_schema_endpoint_pure_compose_trace_modelless_resolve_tags_and_media_kind(self, resolve_client):
        """Pass 1 holistic checks: SAMPLER_FIELD_SPECS parity, GET /v1/presets/schema,
        pure compose_preset_layers rendered segment order + trace (param_sources/shadowed),
        model-less /resolve, media kind + channels, ?kind=addon alias, and tags CRUD/filter/sync."""
        from heylook_llm.preset_api import compose_preset_layers
        from heylook_llm.samplers import REQUEST_SAMPLER_FIELDS, SAMPLER_FIELD_SPECS

        assert set(SAMPLER_FIELD_SPECS.keys()) == set(REQUEST_SAMPLER_FIELDS)

        client, load_calls = resolve_client

        # 1. GET /v1/presets/schema (must resolve before /{id_or_key})
        r_schema = await client.get("/v1/presets/schema")
        assert r_schema.status_code == 200
        schema = r_schema.json()
        assert [c["name"] for c in schema["channels"]] == ["text", "media", "params", "tags"]
        assert "media" in schema["kinds"]
        assert set(schema["sampler_fields"].keys()) == set(REQUEST_SAMPLER_FIELDS)
        for field_name, field_spec in schema["sampler_fields"].items():
            assert field_spec["type"] in {"number", "integer", "boolean", "string"}, (
                f"unexpected schema type for {field_name}: {field_spec['type']!r}"
            )
        assert schema["sampler_fields"]["reasoning_effort"]["type"] == "string"
        assert schema["sampler_fields"]["temperature"]["min"] == 0.0
        assert schema["sampler_fields"]["layer_contrast"]["providers"] == ["mlx"]

        # 2. Pure compose_preset_layers: prepend + base + append rendered order, param_sources, shadowed, tags
        composed = compose_preset_layers(
            [
                {"id": "p1", "name": "Old Base", "system_prompt": "Old.", "prompt_mode": "replace", "params": {"temperature": 0.5, "min_p": 0.05}, "tags": ["Alpha"]},
                {"id": "p2", "name": "New Base", "system_prompt": "Base.", "prompt_mode": "replace", "params": {"temperature": 1.1}, "tags": ["Beta"]},
                {"id": "p3", "name": "Pre", "system_prompt": "Top.", "prompt_mode": "prepend", "params": {}, "tags": ["alpha"]},
                {"id": "p4", "name": "App", "system_prompt": "Tail.", "prompt_mode": "append", "params": {"top_p": 0.9}, "tags": ["Gamma"]},
            ]
        )
        assert [s.mode for s in composed.system_segments] == ["prepend", "replace", "append"]
        assert "\n\n".join(s.text for s in composed.system_segments) == composed.system_prompt
        assert composed.system_prompt == "Top.\n\nBase.\n\nTail."
        assert composed.param_sources == {"temperature": "p2", "min_p": "p1", "top_p": "p4"}
        assert composed.tags == ["alpha", "beta", "gamma"]
        shadow_pairs = {(s.channel, s.preset_id, s.key, s.by_preset_id) for s in composed.shadowed}
        assert ("text", "p1", None, "p2") in shadow_pairs
        assert ("params", "p1", "temperature", "p2") in shadow_pairs

        # 3. Media-only preset gets kind == "media" & channels == ["media", "tags"]; tags filter & ?kind=addon alias
        tiny_png = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
        )
        r_media = await client.post("/v1/presets", json={
            "name": "Ref Sheet",
            "system_prompt": None,
            "system_media": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": tiny_png}}],
            "params": {},
            "tags": ["Character", "Vision"],
        })
        assert r_media.status_code == 201
        p_media = r_media.json()
        assert p_media["kind"] == "media"
        assert p_media["channels"] == ["media", "tags"]
        assert p_media["tags"] == ["character", "vision"]

        r_addon = await client.post("/v1/presets", json={
            "name": "Strict JSON",
            "system_prompt": "Return JSON only.",
            "prompt_mode": "append",
            "params": {},
            "tags": ["json", "contract"],
        })
        assert r_addon.status_code == 201
        p_addon = r_addon.json()
        assert p_addon["kind"] == "addon"

        assert [p["name"] for p in (await client.get("/v1/presets?kind=media")).json()["presets"]] == ["Ref Sheet"]
        assert [p["name"] for p in (await client.get("/v1/presets?kind=addon")).json()["presets"]] == ["Strict JSON"]
        assert [p["name"] for p in (await client.get("/v1/presets?tag=JSON")).json()["presets"]] == ["Strict JSON"]

        # 4. Model-less POST /v1/presets/resolve returns pure composition + trace without requiring a model
        r_k1 = await client.post("/v1/presets", json={"name": "K1", "params": {"temperature": 0.7, "min_p": 0.05}})
        r_k2 = await client.post("/v1/presets", json={"name": "K2", "params": {"temperature": 1.2}})
        p_k1, p_k2 = r_k1.json(), r_k2.json()

        r_nomodel = await client.post("/v1/presets/resolve", json={
            "presets": [p_media["id"], p_addon["id"], p_k1["id"], p_k2["id"]],
            "inline_media": False,
        })
        assert r_nomodel.status_code == 200
        nm = r_nomodel.json()
        assert nm["model"] is None
        assert nm["messages_payload"] is None
        assert nm["resolved_system_prompt"] == "Return JSON only."
        assert len(nm["resolved_system_media"]) == 1
        assert nm["resolved_params"] == {"temperature": 1.2, "min_p": 0.05}
        assert nm["param_sources"] == {"temperature": p_k2["id"], "min_p": p_k1["id"]}
        assert nm["resolved_tags"] == ["character", "vision", "json", "contract"]
        assert any(s["channel"] == "params" and s["key"] == "temperature" and s["preset_id"] == p_k1["id"] for s in nm["shadowed"])
        assert nm["dropped"] == []

        # 5. Recipe carrying its own tags preserves them in resolved_tags
        r_rec = await client.post("/v1/presets", json={
            "name": "Tagged Recipe",
            "composition": [p_addon["id"]],
            "tags": ["recipe-own"],
        })
        assert r_rec.status_code == 201
        rec_res = (await client.post("/v1/presets/resolve", json={"presets": [r_rec.json()["id"]]})).json()
        assert "recipe-own" in rec_res["resolved_tags"]
        assert "json" in rec_res["resolved_tags"]

        # 6. PUT tags update/clear, POST /sync with tags, and >32 tags rejection
        r_put_tags = await client.put(f"/v1/presets/{p_addon['id']}", json={"tags": ["Updated", "v2"]})
        assert r_put_tags.status_code == 200
        assert r_put_tags.json()["tags"] == ["updated", "v2"]
        r_clear_tags = await client.put(f"/v1/presets/{p_addon['id']}", json={"tags": []})
        assert r_clear_tags.status_code == 200
        assert r_clear_tags.json()["tags"] == []
        r_too_many = await client.post("/v1/presets", json={
            "name": "Too Many Tags",
            "system_prompt": "Hi",
            "tags": [f"t{i}" for i in range(33)],
        })
        assert r_too_many.status_code in (400, 422)
        r_sync_tags = await client.post("/v1/presets/sync", json={
            "mode": "apply",
            "presets": [{
                "external_key": "test:tagged-sync",
                "name": "Synced Tagged",
                "system_prompt": "Sync prompt.",
                "tags": ["Synced", "Alpha"],
            }],
        })
        assert r_sync_tags.status_code == 200
        synced_row = (await client.get("/v1/presets/test:tagged-sync")).json()
        assert synced_row["tags"] == ["synced", "alpha"]
        assert load_calls == []

    def test_fit_composed_to_model_and_to_messages_payload_pure(self):
        """Direct pure unit tests for fit_composed_to_model (depends_on, budget=0 uncap,
        off_rejects_depth, system_media_placement, unknown key drop) and to_messages_payload."""
        from heylook_llm.preset_api import compose_preset_layers, fit_composed_to_model, to_messages_payload

        composed = compose_preset_layers([
            {
                "id": "p1",
                "name": "Base",
                "system_prompt": "Sys.",
                "system_media": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAA"}}],
                "params": {
                    "enable_thinking": False,
                    "thinking_budget_tokens": 0,
                    "reasoning_effort": "high",
                    "layer_contrast": 0.6,
                    "temperature": 0.7,
                    "thinking_prefix": "Plan:",
                    "legacy_unknown": 123,
                },
                "tags": ["t1"],
            }
        ])
        controls = {
            "switch": "enable_thinking",
            "depth": {
                "variable": "reasoning_effort",
                "values": ["low", "high"],
                "aliases": {},
                "off": [],
                "unknown": "refuse",
                "off_rejects_depth": True,
            },
        }
        fitted_off = fit_composed_to_model(
            composed,
            model_id="test-gguf",
            provider="gguf",
            caps={"thinking", "thinking_budget", "reasoning_effort", "vision"},
            thinking_default=True,
            controls=controls,
        )
        dropped_keys = {d.key: d.reason for d in fitted_off.dropped}
        assert dropped_keys["thinking_budget_tokens"] == "thinking is disabled"
        assert dropped_keys["thinking_prefix"] == "thinking is disabled"
        assert "reasoning_effort" in dropped_keys
        assert "layer_contrast" in dropped_keys
        assert "legacy_unknown" in dropped_keys
        assert fitted_off.system_media_placement == "first_user"
        assert fitted_off.resolved_params == {"enable_thinking": False, "temperature": 0.7}

        # With thinking enabled + thinking_budget_tokens=0 uncap sentinel + native system_media
        composed_on = compose_preset_layers([
            {
                "id": "p2",
                "name": "Uncap",
                "system_prompt": "Sys.",
                "system_media": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAA"}}],
                "params": {"thinking_budget_tokens": 0, "reasoning_effort": "high", "thinking_prefix": "Plan:"},
            }
        ])
        fitted_on = fit_composed_to_model(
            composed_on,
            model_id="test-mlx",
            provider="mlx",
            caps={"thinking", "thinking_budget", "reasoning_effort", "vision", "system_media"},
            thinking_default=True,
            controls=controls,
        )
        assert fitted_on.dropped == []
        assert fitted_on.system_media_placement == "native"
        assert fitted_on.resolved_params == {
            "thinking_budget_tokens": 0, "reasoning_effort": "high", "thinking_prefix": "Plan:"}
        payload = to_messages_payload(
            fitted_on,
            model_id="test-mlx",
            resolved_media_blocks=[{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAA"}}],
        )
        # The prefix rides INSIDE the thinking object (/v1/messages ignores an
        # unknown top-level key, so a flat `thinking_prefix` would be lost).
        assert payload["thinking"] == {"budget_tokens": 0, "prefix": "Plan:"}
        assert "thinking_prefix" not in payload
        assert payload["reasoning_effort"] == "high"
        assert isinstance(payload["system"], list) and len(payload["system"]) == 2

        # An off depth, the model's default or the preset's own, drops the
        # opener too: sent, it would reopen the thinking the depth closed.
        off_controls = {**controls, "depth": {
            **controls["depth"], "values": ["none", "high"], "off": ["none"]}}
        for params, default_depth, reason in (
            ({"thinking_prefix": "Plan:"}, "none", "default depth"),
            ({"thinking_prefix": "Plan:", "reasoning_effort": "none"}, None, "turns thinking off"),
            ({"thinking_prefix": "Plan:", "reasoning_effort": "high"}, "none", None),
        ):
            fitted = fit_composed_to_model(
                compose_preset_layers([{"id": "p3", "name": "Opener", "params": params}]),
                model_id="test-mlx", provider="mlx", caps={"thinking", "reasoning_effort"},
                thinking_default=True, controls=off_controls, default_depth=default_depth)
            drops = {d.key: d.reason for d in fitted.dropped}
            if reason is None:
                assert fitted.resolved_params["thinking_prefix"] == "Plan:"
            else:
                assert "thinking_prefix" not in fitted.resolved_params
                assert reason in drops["thinking_prefix"]

    @pytest.mark.asyncio
    async def test_preset_export_and_import_endpoints(self, resolve_client):
        """Server-first GET /v1/presets/export and POST /v1/presets/import contract:
        single JSON (with base64-inlined system_media), single MD, multi JSON/MD ZIP,
        dry_run preview, apply with overwrite=false/true, and 400/404 validation."""
        import io
        import json
        import zipfile

        client, _ = resolve_client

        # Empty store -> 404 on export
        assert (await client.get("/v1/presets/export?format=json")).status_code == 404
        assert (await client.get("/v1/presets/export?format=json&id=missing")).status_code == 404

        tiny_png = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
        )
        p1 = (await client.post("/v1/presets", json={
            "name": "Visual Alpha",
            "system_prompt": "Be visual.",
            "params": {"temperature": 0.4},
            "system_media": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": tiny_png}}],
            "tags": ["vision"],
        })).json()
        p2 = (await client.post("/v1/presets", json={
            "name": "Concise Addon",
            "system_prompt": "Keep it short.",
            "prompt_mode": "append",
            "params": {"top_p": 0.9},
            "external_key": "test:concise",
            "tags": ["style"],
        })).json()

        # Single JSON export inlines system_media as base64 + sets no-store / nosniff headers
        r_single_json = await client.get(f"/v1/presets/export?format=json&id={p1['id']}")
        assert r_single_json.status_code == 200
        assert r_single_json.headers.get("cache-control") == "no-store"
        assert r_single_json.headers.get("x-content-type-options") == "nosniff"
        assert 'filename="Visual-Alpha.json"' in r_single_json.headers.get("content-disposition", "")
        single_payload = json.loads(r_single_json.text)
        assert single_payload["name"] == "Visual Alpha"
        assert single_payload["system_media"][0]["source"]["type"] == "base64"
        assert single_payload["system_media"][0]["source"]["data"] == tiny_png
        assert single_payload["tags"] == ["vision"]

        # Single Markdown export includes frontmatter + body
        r_single_md = await client.get(f"/v1/presets/export?format=md&id={p2['id']}")
        assert r_single_md.status_code == 200
        assert 'filename="Concise-Addon.md"' in r_single_md.headers.get("content-disposition", "")
        assert "prompt_mode: append" in r_single_md.text
        assert "external_key: test:concise" in r_single_md.text
        assert "Keep it short." in r_single_md.text

        # Multi-preset JSON + MD ZIP exports
        r_zip_json = await client.get("/v1/presets/export?format=json")
        assert r_zip_json.status_code == 200
        assert r_zip_json.headers.get("content-type") == "application/zip"
        assert 'filename="heylook-presets-json.zip"' in r_zip_json.headers.get("content-disposition", "")
        with zipfile.ZipFile(io.BytesIO(r_zip_json.content), "r") as zf:
            assert zf.testzip() is None
            assert sorted(zf.namelist()) == ["Concise-Addon.json", "Visual-Alpha.json"]

        r_zip_md = await client.get("/v1/presets/export?format=md")
        assert r_zip_md.status_code == 200
        with zipfile.ZipFile(io.BytesIO(r_zip_md.content), "r") as zf:
            assert zf.testzip() is None
            assert sorted(zf.namelist()) == ["Concise-Addon.md", "Visual-Alpha.md"]

        # Delete both presets, then preview via POST /v1/presets/import?dry_run=true (must not mutate DB)
        assert (await client.delete(f"/v1/presets/{p1['id']}")).status_code == 200
        assert (await client.delete(f"/v1/presets/{p2['id']}")).status_code == 200
        assert (await client.get("/v1/presets")).json()["presets"] == []

        r_preview = await client.post(
            "/v1/presets/import?dry_run=true",
            files=[("files", ("heylook-presets-json.zip", r_zip_json.content, "application/zip"))],
        )
        assert r_preview.status_code == 200
        preview = r_preview.json()
        assert preview["mode"] == "dry_run"
        assert preview["counts"]["create"] == 2
        assert {p["name"] for p in preview["presets"]} == {"Visual Alpha", "Concise Addon"}
        # DB still empty after dry_run
        assert (await client.get("/v1/presets")).json()["presets"] == []

        # Apply via POST /v1/presets/import?dry_run=false restores both including media
        r_apply = await client.post(
            "/v1/presets/import?dry_run=false",
            files=[("files", ("heylook-presets-json.zip", r_zip_json.content, "application/zip"))],
        )
        assert r_apply.status_code == 200
        applied = r_apply.json()
        assert applied["mode"] == "apply"
        assert applied["counts"]["create"] == 2
        restored = {p["name"]: p for p in (await client.get("/v1/presets")).json()["presets"]}
        assert set(restored.keys()) == {"Visual Alpha", "Concise Addon"}
        assert len(restored["Visual Alpha"]["system_media"]) == 1

        # Re-importing modified MD with overwrite=false skips, overwrite=true updates
        edited_md = "---\nname: Concise Addon\nprompt_mode: append\nexternal_key: test:concise\n---\n\nEven shorter.\n"
        r_skip = await client.post(
            "/v1/presets/import?dry_run=false&overwrite=false",
            files=[("files", ("Concise-Addon.md", edited_md.encode("utf-8"), "text/markdown"))],
        )
        assert r_skip.status_code == 200
        assert r_skip.json()["counts"]["skip_existing"] == 1

        r_over = await client.post(
            "/v1/presets/import?dry_run=false&overwrite=true",
            files=[("files", ("Concise-Addon.md", edited_md.encode("utf-8"), "text/markdown"))],
        )
        assert r_over.status_code == 200
        assert r_over.json()["counts"]["update"] == 1
        assert (await client.get("/v1/presets/test:concise")).json()["system_prompt"] == "Even shorter."

        # Plain frontmatter-less .md derives name from filename stem
        r_plain_md = await client.post(
            "/v1/presets/import?dry_run=true",
            files=[("files", ("plain-note.md", b"Just plain text.\n", "text/markdown"))],
        )
        assert r_plain_md.status_code == 200
        assert r_plain_md.json()["presets"][0]["name"] == "plain-note"
        assert r_plain_md.json()["presets"][0]["system_prompt"] == "Just plain text."

        # Error handling: unsupported extension, corrupt ZIP, duplicate preset name -> 400
        r_bad_ext = await client.post(
            "/v1/presets/import",
            files=[("files", ("notes.txt", b"hello", "text/plain"))],
        )
        assert r_bad_ext.status_code == 400

        r_bad_zip = await client.post(
            "/v1/presets/import",
            files=[("files", ("broken.zip", b"not-a-zip", "application/zip"))],
        )
        assert r_bad_zip.status_code == 400

        dup_a = json.dumps({"name": "Dup", "system_prompt": "One", "params": {}}).encode("utf-8")
        dup_b = json.dumps({"name": "Dup", "system_prompt": "Two", "params": {}}).encode("utf-8")
        r_dup = await client.post(
            "/v1/presets/import",
            files=[
                ("files", ("a.json", dup_a, "application/json")),
                ("files", ("b.json", dup_b, "application/json")),
            ],
        )
        assert r_dup.status_code == 400
        assert "duplicate" in r_dup.json()["detail"].lower()
