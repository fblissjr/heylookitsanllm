# src/heylook_llm/service_manager.py
"""
Service management for heylookllm - runs server as a macOS launchd user service.

Security defaults:
- Binds to 127.0.0.1 (localhost only) by default
- For LAN access behind VPN, use --host 0.0.0.0 with appropriate firewall rules

Supported platform:
- macOS: launchd (LaunchAgents for user-level service)
"""

import sys
import subprocess
import logging
from pathlib import Path
from typing import Optional

from heylook_llm.config import DEFAULT_PORT

logger = logging.getLogger(__name__)


def get_platform() -> str:
    """Detect the current platform."""
    if sys.platform == "darwin":
        return "macos"
    return "unsupported"


def get_templates_dir() -> Path:
    """Get the path to service templates."""
    import importlib.resources as resources
    templates_dir = Path(str(resources.files("heylook_llm.data.services")))

    if not templates_dir.exists():
        # Fallback: check relative to current working directory
        templates_dir = Path.cwd() / "services"

    return templates_dir


def detect_venv_path() -> Path:
    """Detect the virtual environment path."""
    # Check if we're in a venv
    if sys.prefix != sys.base_prefix:
        return Path(sys.prefix)

    # Check for .venv in current directory
    cwd_venv = Path.cwd() / ".venv"
    if cwd_venv.exists():
        return cwd_venv

    # Fallback to sys.prefix
    return Path(sys.prefix)


def install_service_macos(
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    log_level: str = "INFO",
    log_dir: Optional[str] = None,
) -> bool:
    """Install launchd service on macOS."""
    templates_dir = get_templates_dir()
    template_path = templates_dir / "com.heylookllm.server.plist.template"

    if not template_path.exists():
        logger.error(f"Service template not found: {template_path}")
        return False

    template = template_path.read_text()

    working_dir = Path.cwd()
    venv_path = detect_venv_path()

    if log_dir is None:
        log_dir = str(working_dir / "logs")

    Path(log_dir).mkdir(parents=True, exist_ok=True)

    plist_content = template.format(
        WORKING_DIR=str(working_dir),
        VENV_PATH=str(venv_path),
        HOST=host,
        PORT=str(port),
        LOG_LEVEL=log_level,
        LOG_DIR=log_dir,
    )

    launch_agents = Path.home() / "Library" / "LaunchAgents"
    launch_agents.mkdir(parents=True, exist_ok=True)
    plist_path = launch_agents / "com.heylookllm.server.plist"

    try:
        plist_path.write_text(plist_content)
        logger.info(f"Service file written to: {plist_path}")
    except PermissionError:
        logger.error(f"Permission denied writing to {plist_path}")
        return False

    try:
        subprocess.run(
            ["launchctl", "unload", str(plist_path)],
            capture_output=True,
        )
        subprocess.run(
            ["launchctl", "load", str(plist_path)],
            check=True,
        )
        logger.info("Service loaded successfully")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to load service: {e}")
        return False


def uninstall_service_macos() -> bool:
    """Uninstall launchd service on macOS."""
    plist_path = Path.home() / "Library" / "LaunchAgents" / "com.heylookllm.server.plist"

    try:
        if plist_path.exists():
            subprocess.run(
                ["launchctl", "unload", str(plist_path)],
                capture_output=True,
            )
            plist_path.unlink()
            logger.info(f"Removed service file: {plist_path}")

        logger.info("Service uninstalled successfully")
        return True
    except Exception as e:
        logger.error(f"Failed to uninstall service: {e}")
        return False


def start_service_macos() -> bool:
    """Start the launchd service."""
    try:
        subprocess.run(["launchctl", "start", "com.heylookllm.server"], check=True)
        logger.info("Service started")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to start service: {e}")
        return False


def stop_service_macos() -> bool:
    """Stop the launchd service."""
    try:
        subprocess.run(["launchctl", "stop", "com.heylookllm.server"], check=True)
        logger.info("Service stopped")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to stop service: {e}")
        return False


def status_service_macos() -> dict:
    """Get status of the launchd service."""
    plist_path = Path.home() / "Library" / "LaunchAgents" / "com.heylookllm.server.plist"

    try:
        result = subprocess.run(
            ["launchctl", "list", "com.heylookllm.server"],
            capture_output=True,
            text=True,
        )

        installed = plist_path.exists()
        # If launchctl list succeeds and stdout includes a PID entry, it's running
        active = result.returncode == 0 and '"PID"' in result.stdout

        return {
            "installed": installed,
            "active": active and installed,
            "status_output": result.stdout if result.stdout else result.stderr,
        }
    except Exception as e:
        return {"installed": False, "active": False, "error": str(e)}


def print_status(status: dict):
    """Print service status in a readable format."""
    if status.get("error"):
        print(f"Error checking status: {status['error']}")
        return

    print(f"Installed: {'Yes' if status['installed'] else 'No'}")
    print(f"Running: {'Yes' if status['active'] else 'No'}")

    if status.get("status_output"):
        print("\nDetails:")
        print(status["status_output"])


def manage_service(args) -> int:
    """Main entry point for service management CLI.

    Returns exit code (0 for success, 1 for failure).
    """
    if get_platform() != "macos":
        print(f"Error: Platform '{sys.platform}' is not supported for service management.")
        print("Supported platform: macOS (launchd)")
        return 1

    action = args.action

    if action == "install":
        from heylook_llm.auth import is_loopback_host, resolve_access_key
        if not is_loopback_host(args.host) and not resolve_access_key().enabled:
            print(f"WARNING: Binding to {args.host} with no access key configured exposes every route.")
            print("Create a mode-600 ~/.heylook/api_key (or set HEYLOOK_API_KEY) before starting.")
            print()

        success = install_service_macos(
            host=args.host,
            port=args.port,
            log_level=args.log_level,
            log_dir=args.log_dir,
        )

        if success:
            print("Service installed successfully!")
            print()
            print("The service will start automatically.")
            print()
            print("View logs in:", args.log_dir or str(Path.cwd() / "logs"))
            return 0
        return 1

    elif action == "uninstall":
        return 0 if uninstall_service_macos() else 1

    elif action == "start":
        return 0 if start_service_macos() else 1

    elif action == "stop":
        return 0 if stop_service_macos() else 1

    elif action == "restart":
        stop_service_macos()
        return 0 if start_service_macos() else 1

    elif action == "status":
        print_status(status_service_macos())
        return 0

    else:
        print(f"Unknown action: {action}")
        return 1
