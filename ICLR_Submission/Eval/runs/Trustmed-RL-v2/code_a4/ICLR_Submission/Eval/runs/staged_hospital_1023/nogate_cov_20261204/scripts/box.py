"""box.py -- box.sh of this folder from any shell on this machine (PowerShell, cmd, Git Bash, the Claude Code prompt).

    python scripts/box.py status | offer | rent [yes] | setup | up | tunnel | stop | destroy [id]

box.sh needs Git Bash. In PowerShell and cmd the word `bash` is the WSL launcher, so this finds Git Bash by its
path and hands the command over, with this terminal's keyboard and screen. What each command does: the head of
box.sh, or `python scripts/box.py help`.
"""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GIT_BASH = (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe")


def git_bash() -> str | None:
    found = next((b for b in GIT_BASH if Path(b).is_file()), None)
    if found:
        return found
    other = shutil.which("bash")                      # not the WSL launcher in System32 / WindowsApps
    return other if other and "system32" not in other.lower() and "windowsapps" not in other.lower() else None


def main(argv: list[str]) -> int:
    bash = git_bash()
    if not bash:
        print("Git Bash not found (C:\\Program Files\\Git\\bin\\bash.exe): install Git for Windows")
        return 2
    return subprocess.call([bash, str(HERE / "box.sh"), *(argv or ["status"])])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
