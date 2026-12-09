# src/heylook_llm/server.py
import os

# Disable tokenizers parallelism to avoid fork warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import logging
import sys

import uvicorn

from heylook_llm.config import DEFAULT_PORT

# Try to use uvloop for better async performance
try:
    import asyncio

    import uvloop

    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
    HAS_UVLOOP = True
except ImportError:
    HAS_UVLOOP = False


# Uvicorn defaults to 5 s keep-alive, which tears down idle reverse-proxy and
# LAN client sockets between conversational turns. Exceed Caddy's 2 m (120 s)
# default reverse_proxy upstream keep-alive idle timer so the proxy closes
# idle sockets first rather than racing an upstream close.
UVICORN_TIMEOUT_KEEP_ALIVE = 130


def get_api_endpoints(app_instance):
    """Every ``/v1`` path this app serves, from the OpenAPI schema.

    NOT by walking ``app.routes``, which is what this did and why the banner
    was wrong: a router mounted with ``include_router`` appears there as an
    ``_IncludedRouter`` with no ``.path`` and no ``.routes`` to recurse into,
    so every endpoint behind a router was invisible. It printed 12 of 48 --
    omitting ``/v1/messages`` (the wire this project's own frontend speaks),
    every conversation and preset route, and all of ``/v1/admin`` -- while
    looking like a complete list. That is the same shape as the ``GET /``
    staleness fixed in 1.79.40: the first thing an operator reads,
    confidently describing a server that is not this one.

    The schema is the authoritative surface (this repo's own rule: the live
    surface is code + /openapi.json), and FastAPI caches it, so building it
    here costs the same work the first ``/openapi.json`` request would.
    """
    try:
        paths = app_instance.openapi().get("paths", {})
    except Exception as e:
        # A BANNER MUST NEVER TAKE THE SERVER DOWN. Schema generation can raise
        # (a duplicate operation id, an unresolvable response model added
        # later); before this it surfaced as a 500 on /openapi.json while
        # inference kept serving, and calling it from main() would have turned
        # that into "the server does not start". Degrade to no list.
        logging.debug("endpoint list unavailable: %s", e)
        return []
    return sorted(p for p in paths if p.startswith("/v1/"))


def _log_disk_usage(args):
    """Log disk usage of log directory at startup."""
    from pathlib import Path

    parts = []

    # Log directory
    if args.file_log_level:
        log_dir = Path(args.log_dir)
        if log_dir.exists():
            total = sum(f.stat().st_size for f in log_dir.iterdir() if f.is_file())
            size_mb = total / (1024 * 1024)
            parts.append(f"log dir: {size_mb:.1f}MB")
    else:
        parts.append("file logging: disabled")

    if parts:
        logging.info(f"Disk usage -- {', '.join(parts)}")


def main():
    """
    The main entry point for the heylookllm command-line tool.
    This script parses arguments, initializes the ModelRouter,
    and launches the uvicorn server process.
    """
    if sys.platform != "darwin":
        print(
            "Error: heylookitsanllm requires macOS with Apple Silicon.\n"
            "MLX only supports Apple Silicon Macs.\n"
            "See: https://github.com/fblissjr/heylookitsanllm"
        )
        sys.exit(1)

    # Dispatch companion apps (`heylookllm --steering-lab ...`, `--apps`, `app <name> ...`)
    # before argparse / MLX imports so app flags pass through untouched.
    from heylook_llm.app_launcher import maybe_dispatch_app_shortcut

    app_rc = maybe_dispatch_app_shortcut(sys.argv[1:])
    if app_rc is not None:
        sys.exit(app_rc)

    parser = argparse.ArgumentParser(description="Hey Look It's an LLM Server")

    # Create subcommands
    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # (`import` retired v2.0.72: every model lives in a [scan].folders watch
    # folder and is served with no entry, so writing [[models]] entries has no
    # remaining use. Add a folder instead: heylook.toml, the Models page, or
    # PUT /v1/admin/models/scan-config.)

    # Key command - create, rotate, inspect, or clear mode-0600 ~/.heylook/api_key
    key_parser = subparsers.add_parser(
        "key",
        help="Create, rotate, inspect, or clear the server access key (~/.heylook/api_key)",
    )
    key_parser.add_argument(
        "action",
        nargs="?",
        default="status",
        choices=["status", "create", "clear"],
        help="Key action to perform (default: status)",
    )
    key_parser.add_argument(
        "--rotate",
        action="store_true",
        help="Replace an existing key file on 'create' (invalidates active browser sessions)",
    )
    key_parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy the newly created key to the macOS clipboard via pbcopy instead of printing it",
    )

    # Service command - manage background service (macOS/Linux)
    service_parser = subparsers.add_parser(
        "service", help="Manage heylookllm as a background service (macOS/Linux)"
    )
    service_parser.add_argument(
        "action",
        choices=["install", "uninstall", "start", "stop", "restart", "status"],
        help="Service action to perform",
    )
    service_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind to (default: 127.0.0.1 for local only, use 0.0.0.0 for LAN access)",
    )
    service_parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Port to run the server on (default: {DEFAULT_PORT})",
    )
    service_parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Console logging level (default: INFO)",
    )
    service_parser.add_argument(
        "--log-dir",
        type=str,
        default=None,
        help="Directory for log files (default: ./logs)",
    )
    service_parser.add_argument(
        "--system-wide",
        action="store_true",
        help="Linux only: Install as system-wide service (requires sudo)",
    )

    # Add server arguments to main parser for backwards compatibility
    parser.add_argument("--host", default="127.0.0.1", help="Host to run the server on")
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help=f"Port to run the server on (default: {DEFAULT_PORT})"
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console logging level",
    )
    parser.add_argument(
        "--file-log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="File logging level (if not set, file logging is disabled)",
    )
    parser.add_argument(
        "--log-dir", default="logs", help="Directory for log files (default: logs)"
    )
    parser.add_argument(
        "--log-rotate-mb",
        type=int,
        default=100,
        help="Max size in MB per log file before rotation (default: 100)",
    )
    parser.add_argument(
        "--log-rotate-count",
        type=int,
        default=10,
        help="Number of rotated log files to keep (default: 10)",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Optional ID of a model to load on startup.",
    )
    parser.add_argument(
        "--apps",
        action="store_true",
        help="List companion apps under apps/ launchable via --<app> or 'heylookllm app <name>'",
    )
    parser.add_argument(
        "--steering-lab",
        action="store_true",
        help="Launch the MLX Steering Lab workbench (defaults to 'serve'; pass subcommands/flags after)",
    )
    parser.add_argument(
        "--batch-labeler",
        action="store_true",
        help="Launch the batch-labeler companion CLI (pass its flags after)",
    )

    args = parser.parse_args()

    # Handle key command before importing MLX or router
    if args.command == "key":
        from heylook_llm.auth import manage_access_key

        sys.exit(manage_access_key(args))

    # Handle service command
    if args.command == "service":
        # Set up logging for service management
        import logging as log_module

        log_level = getattr(log_module, args.log_level.upper())
        log_module.basicConfig(
            level=log_level, format="%(asctime)s - %(levelname)s - %(message)s"
        )

        from heylook_llm.service_manager import manage_service

        sys.exit(manage_service(args))

    # Set up logging with separate console and file handlers
    import logging.handlers
    from datetime import datetime
    from pathlib import Path

    # Get the root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)  # Set to lowest level, handlers will filter

    # Clear any existing handlers
    root_logger.handlers.clear()

    # Console handler
    console_level = getattr(logging, args.log_level.upper())
    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)

    # File handler (optional)
    file_log_path: str | None = None
    if args.file_log_level:
        # Create log directory if it doesn't exist
        log_dir = Path(args.log_dir)
        log_dir.mkdir(exist_ok=True)

        # Create log file with timestamp
        log_file = (
            log_dir / f"heylookllm_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )
        file_log_path = str(log_file)

        # Set up rotating file handler
        file_level = getattr(logging, args.file_log_level.upper())
        file_handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=args.log_rotate_mb * 1024 * 1024,  # Convert MB to bytes
            backupCount=args.log_rotate_count,
        )
        file_handler.setLevel(file_level)
        file_formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        file_handler.setFormatter(file_formatter)
        root_logger.addHandler(file_handler)

        logging.info(f"File logging enabled: {log_file} (level: {args.file_log_level})")
    else:
        logging.info("File logging disabled (use --file-log-level to enable)")

    audio_log_config = {
        "console_level": args.log_level.upper(),
        "file_level": args.file_log_level.upper() if args.file_log_level else None,
        "file_path": file_log_path,
    }

    # Log uvloop status
    if HAS_UVLOOP:
        logging.info("Using uvloop for improved async performance")
    else:
        logging.info("uvloop not available - using standard asyncio event loop")

    # Select canonical or overridden MLX / Python overlays before first imports.
    from heylook_llm.mlx_overlay import activate_all_overlays, log_mlx_runtime

    overlay_decisions = activate_all_overlays()
    mlx_decision = overlay_decisions.get("mlx")

    # Set process-wide wired memory limit for Metal.
    # mlx-lm does this at server startup (server.py main()) to keep model weights
    # wired between requests. Without this, the OS can page out model weights
    # between requests, causing memory churn and slower time-to-first-token.
    # The per-generation wired_limit() context manager still applies on top of this.
    import mlx.core as mx

    log_mlx_runtime(mx.__version__, getattr(mx, "__file__", None), mlx_decision)

    if mx.metal.is_available():
        wired_limit = int(mx.device_info()["max_recommended_working_set_size"])
        mx.set_wired_limit(wired_limit)
        logging.info(
            f"Set wired memory limit: {wired_limit / (1024**3):.1f} GB "
            f"(max recommended working set)"
        )

    # Log all optimization statuses
    from heylook_llm.optimizations.status import log_all_optimization_status

    log_all_optimization_status()

    # Initialize the router and store it in the app's state
    from heylook_llm.router import CONFIG_FILENAME, HAS_MLX, ModelRouter

    router = ModelRouter(
        config_path=CONFIG_FILENAME,
        log_level=console_level,  # Use console log level for router
        initial_model_id=args.model_id,
    )

    # Check if any providers are available
    if not HAS_MLX:
        logging.error("No model providers available! Please install MLX:")
        logging.error("  uv sync")
        sys.exit(1)

    # Use the app from api.py directly (single source of truth for endpoints)
    from heylook_llm.api import app

    # Attach router and audio log config to app state
    app.state.router_instance = router
    app.state.audio_log_config = audio_log_config

    # Log disk usage of persistent storage
    _log_disk_usage(args)

    # Display startup info with dynamic endpoint discovery
    endpoints = get_api_endpoints(app)
    print(f"Starting API server on {args.host}:{args.port}")
    # A count and a pointer, not 48 comma-separated paths. The list is long
    # enough now that printing it in full buries the two lines above it, and
    # /docs cannot go stale the way a startup banner just did.
    print(f"Available endpoints: {len(endpoints)} under /v1 "
          f"-- browse at http://{args.host}:{args.port}/docs")

    from heylook_llm.auth import is_loopback_host, log_startup_access_state

    try:
        log_startup_access_state(args.host, args.port)
    except RuntimeError as exc:
        logging.error("Refusing to start: %s", exc)
        sys.exit(1)

    if not is_loopback_host(args.host):
        logging.info(
            "Listening on http://%s:%s -- LAN-reachable. Put an HTTPS reverse "
            "proxy (Caddy, nginx, or tailscale serve) in front for remote access.",
            args.host,
            args.port,
        )
    if os.environ.get("HEYLOOK_ADMIN_TOKEN", "").strip():
        logging.info(
            "HEYLOOK_ADMIN_TOKEN set -- admin endpoints additionally require "
            "X-Heylook-Admin-Token header."
        )

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level=args.log_level.lower(),
        proxy_headers=False,
        timeout_graceful_shutdown=5,
        timeout_keep_alive=UVICORN_TIMEOUT_KEEP_ALIVE,
    )


if __name__ == "__main__":
    main()
