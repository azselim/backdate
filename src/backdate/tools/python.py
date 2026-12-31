"""run_python: isolated code execution.

The sandbox has no network, a clock set to the simulated date, and sees only the session's
workspace. Without that isolation a model could read the real date or the raw HTTP cache,
so if no isolating backend is available the tool is simply not offered.
"""

from __future__ import annotations

import functools
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from ..clock import AsOf
from . import Session, Tool, params

IMAGE = "backdate-sandbox"
DOCKER_LIBRARY = "/usr/local/lib/libfaketime.so.1"
TIMEOUT = 120
MAX_OUTPUT = 20_000

# Runs before the model's code: replaces the interpreter's and kernel's build dates, then executes the script.
_BOOT = (
    "import sys,os,re,platform,runpy;os.environ.pop('FAKETIME_SHARED',None);"
    "sys.version=re.sub(r'[A-Z][a-z]{2} +\\d+ \\d{4}','Apr  9 2024',sys.version);"
    "platform.version=lambda:'';"
    "sys.argv=['main.py'];runpy.run_path('/workspace/.main.py',run_name='__main__')"
)

# Environment variables are the first thing a curious model prints, so the fake clock is configured
# through files instead. The POSIX rule avoids depending on a time zone database.
_ENV = {"HOME": "/tmp", "MPLCONFIGDIR": "/tmp", "PYTHONDONTWRITEBYTECODE": "1", "TZ": "EST5EDT,M3.2.0,M11.1.0"}

Sandbox = Callable[[Path, Path], list[str]]  # (workspace, directory with the clock files) -> command


def _clock_files(directory: Path, library: str, moment: datetime) -> None:
    directory.mkdir(exist_ok=True)
    (directory / "preload").write_text(library + "\n")
    # "@" starts the clock at this moment and lets it run, so elapsed-time measurements still work.
    (directory / "faketimerc").write_text(f"@{moment:%Y-%m-%d %H:%M:%S}\n")


def _clock(as_of: AsOf) -> datetime:
    """The time of day the sandbox shows: never so late that a long script crosses midnight."""
    return min(as_of.local, as_of.local.replace(hour=18, minute=0, second=0))


def _docker(workspace: Path, clock: Path) -> list[str]:
    env = [x for k, v in _ENV.items() for x in ("-e", f"{k}={v}")]
    return ["docker", "run", "--rm", "--name", f"sandbox-{uuid.uuid4().hex[:12]}", "--network", "none", "--memory", "2g",
            "--cpus", "2", "--pids-limit", "256", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--user", f"{os.getuid()}:{os.getgid()}", "--hostname", "sandbox",
            "-v", f"{workspace.resolve()}:/workspace", "-w", "/workspace",
            "-v", f"{(clock / 'preload').resolve()}:/etc/ld.so.preload:ro",
            "-v", f"{(clock / 'faketimerc').resolve()}:/etc/faketimerc:ro", *env, IMAGE, "python", "-c", _BOOT]


def _bwrap() -> Sandbox:
    def command(workspace: Path, clock: Path) -> list[str]:
        # Mount the interpreter this process runs on, read-only, at a neutral path. Its site-packages
        # stay hidden: only the standard library plus the analysis packages found alongside are exposed.
        base = Path(sys.base_prefix)
        cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--hostname", "sandbox",
               "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
               "--symlink", "usr/lib64", "/lib64", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
               "--ro-bind", str(base), "/opt/python", "--bind", str(workspace.resolve()), "/workspace", "--chdir", "/workspace",
               "--ro-bind", str(clock / "preload"), "/etc/ld.so.preload", "--ro-bind", str(clock / "faketimerc"), "/etc/faketimerc"]
        for name in ANALYSIS_PACKAGES:
            for path in _package_paths(name):
                cmd += ["--ro-bind", str(path), f"/opt/packages/{path.name}"]
        env = {**_ENV, "PATH": "/usr/bin:/bin", "PYTHONPATH": "/opt/packages"}
        for k, v in env.items():
            cmd += ["--setenv", k, v]
        interpreter = Path(sys.executable).resolve().relative_to(base.resolve())
        return [*cmd, f"/opt/python/{interpreter}", "-c", _BOOT]
    return command


ANALYSIS_PACKAGES = ["numpy", "numpy.libs", "pandas", "pandas.libs", "dateutil", "six.py", "pytz", "scipy", "scipy.libs"]


def _package_paths(name: str) -> list[Path]:
    return [p / name for p in map(Path, sys.path) if p.name == "site-packages" and (p / name).exists()][:1]


def _works(sandbox: Sandbox, library: str) -> bool:
    """Trust a backend only after seeing it run the packages, fake the clock and refuse the network."""
    probe = ("import datetime,socket,numpy,pandas\nprint(datetime.date.today())\n"
             "try:\n    socket.create_connection(('1.1.1.1',443),3)\n    print('online')\nexcept OSError:\n    print('offline')\n")
    with tempfile.TemporaryDirectory() as tmp:
        workspace, clock = Path(tmp) / "workspace", Path(tmp) / "clock"
        workspace.mkdir()
        (workspace / ".main.py").write_text(probe)
        _clock_files(clock, library, datetime(2020, 2, 2, 12))
        try:
            out = subprocess.run(sandbox(workspace, clock), capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return out.stdout.split() == ["2020-02-02", "offline"]


@functools.cache
def find_sandbox() -> tuple[Sandbox, str] | None:
    """An isolating backend and the clock library path to use with it, or None."""
    if shutil.which("docker"):
        found = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True)
        if found.returncode == 0 and _works(_docker, DOCKER_LIBRARY):
            return _docker, DOCKER_LIBRARY
    libraries = glob.glob("/usr/lib/*/faketime/libfaketime.so.1") + glob.glob("/usr/lib/faketime/libfaketime.so.1")
    if shutil.which("bwrap") and libraries and _works(backend := _bwrap(), libraries[0]):
        return backend, libraries[0]
    return None


def make_tool(backend: tuple[Sandbox, str]) -> Tool:
    sandbox, library = backend

    def run_python(s: Session, code: str) -> str:
        script = s.files / ".main.py"
        script.write_text(code)
        moment = _clock(s.as_of)
        _clock_files(s.workdir / "clock", library, moment)
        for path in [s.files, *s.files.rglob("*")]:  # file dates come from the real kernel clock
            os.utime(path, (moment.timestamp(),) * 2, follow_symlinks=False)
        command = sandbox(s.files, s.workdir / "clock")
        try:
            r = subprocess.run(command, capture_output=True, text=True, timeout=TIMEOUT, errors="replace")
        except subprocess.TimeoutExpired:
            if command[0] == "docker":
                subprocess.run(["docker", "kill", command[command.index("--name") + 1]], capture_output=True)
            return f"Timed out after {TIMEOUT} seconds."
        finally:
            script.unlink(missing_ok=True)
        out = r.stdout + (f"\n[stderr]\n{r.stderr}" if r.stderr.strip() else "")
        out = re.sub(r'  File "(<string>|<frozen runpy>)", .*\n', "", out).replace("/workspace/.main.py", "main.py").strip()
        if r.returncode and not out:
            out = f"Exited with code {r.returncode}."
        return (out[:MAX_OUTPUT] + "\n[Output truncated.]" if len(out) > MAX_OUTPUT else out) or "(no output; use print() to see results)"

    return Tool(
        "run_python",
        "Run Python code for calculations and data analysis. numpy and pandas are available; there is no internet access. "
        "Files in data/ (saved by stock_history and economic_data) and any files you write persist between calls, but "
        "variables do not. Use print() to see results.",
        params(["code"], code={"type": "string", "minLength": 1, "description": "A complete Python script."}),
        run_python,
    )
