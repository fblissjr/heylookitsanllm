"""Tests for CLI: arg parsing, task/options resolution, settings echo."""

from rich.console import Console

from batch_labeler.cli import (
    _build_parser,
    _http_client,
    _resolve_api_key,
    _resolve_options,
    _resolve_task,
    _settings_echo,
)
from batch_labeler.tasks import get_task


def parse(argv):
    return _build_parser().parse_args(argv)


def quiet_console():
    return Console(quiet=True)


class TestParser:
    def test_run_defaults(self):
        args = parse(["run", "imgs"])
        assert args.image_dir == "imgs"
        assert args.task == "label"
        assert args.output == "results.jsonl"
        assert args.recursive is True
        assert args.thinking is None
        assert args.retries == 2
        assert args.max_edge == 2048

    def test_think_flags(self):
        assert parse(["run", "imgs", "--think"]).thinking is True
        assert parse(["run", "imgs", "--no-think"]).thinking is False

    def test_try_takes_single_image(self):
        args = parse(["try", "photo.jpg", "--model", "m"])
        assert args.image == "photo.jpg"
        assert args.model == "m"

    def test_max_edge(self):
        assert parse(["run", "imgs", "--max-edge", "768"]).max_edge == 768
        assert parse(["run", "imgs", "--max-edge", "0"]).max_edge == 0

    def test_api_key_header_resolution(self, monkeypatch, tmp_path):
        monkeypatch.delenv("HEYLOOK_API_KEY", raising=False)
        monkeypatch.setenv("HEYLOOK_API_KEY_FILE", "")
        with _http_client(parse(["models"])) as hc:
            assert "x-api-key" not in hc.headers

        monkeypatch.setenv("HEYLOOK_API_KEY", "env-secret")
        with _http_client(parse(["models"])) as hc:
            assert hc.headers["x-api-key"] == "env-secret"

        with _http_client(parse(["run", "imgs", "--api-key", "flag-secret"])) as hc:
            assert hc.headers["x-api-key"] == "flag-secret"

        monkeypatch.delenv("HEYLOOK_API_KEY", raising=False)
        key_file = tmp_path / "api_key"
        key_file.write_text("file-secret\n")
        key_file.chmod(0o644)
        monkeypatch.setenv("HEYLOOK_API_KEY_FILE", str(key_file))
        assert _resolve_api_key() is None
        key_file.chmod(0o600)
        assert _resolve_api_key() == "file-secret"


class TestResolveTask:
    def test_default_label_task(self):
        args = parse(["run", "imgs"])
        task = _resolve_task(args, quiet_console())
        assert task is not None and task.name == "label"

    def test_system_prompt_override(self):
        args = parse(["run", "imgs", "--system-prompt", "custom sys"])
        task = _resolve_task(args, quiet_console())
        assert task is not None
        assert task.system_prompt == "custom sys"
        # Other task fields survive the override
        assert task.name == "label"
        assert task.required_keys

    def test_user_prompt_override(self):
        args = parse(["run", "imgs", "--user-prompt", "look closely"])
        task = _resolve_task(args, quiet_console())
        assert task is not None and task.user_prompt == "look closely"

    def test_unknown_task_returns_none(self):
        args = parse(["run", "imgs", "--task", "nope"])
        assert _resolve_task(args, quiet_console()) is None

    def test_task_file_wins_over_task_name(self, tmp_path):
        f = tmp_path / "t.toml"
        f.write_text(
            '[task]\nname = "custom"\ndescription = "d"\nsystem_prompt = "s"\n'
        )
        args = parse(["run", "imgs", "--task", "ocr", "--task-file", str(f)])
        task = _resolve_task(args, quiet_console())
        assert task is not None and task.name == "custom"


class TestResolveOptions:
    def test_task_defaults_apply(self):
        args = parse(["run", "imgs"])
        task = get_task("label")
        opts = _resolve_options(args, task)
        assert opts.max_tokens == task.max_tokens
        assert opts.temperature is None

    def test_cli_overrides_task(self):
        args = parse([
            "run", "imgs", "--max-tokens", "99", "--temperature", "0.5",
        ])
        opts = _resolve_options(args, get_task("label"))
        assert opts.max_tokens == 99
        assert opts.temperature == 0.5

    def test_settings_echo_drops_none(self):
        args = parse(["run", "imgs", "--seed", "7"])
        task = get_task("caption")
        opts = _resolve_options(args, task)
        settings = _settings_echo("m", task, opts, args.max_edge)
        assert settings["model"] == "m"
        assert settings["task"] == "caption"
        assert settings["seed"] == 7
        assert settings["max_edge"] == 2048
        assert "temperature" not in settings

    def test_bracketed_paths_escaped_in_rich_output(self):
        import io
        from batch_labeler.cli import cmd_try

        buf = io.StringIO()
        con = Console(file=buf, force_terminal=False, color_system=None)
        args = parse(["try", "photo[red]1.jpg"])
        rc = cmd_try(args, con)
        assert rc == 1
        assert "photo[red]1.jpg" in buf.getvalue()
