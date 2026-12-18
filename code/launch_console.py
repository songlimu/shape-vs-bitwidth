"""Launch run_grid.py in its own console window.

A console must be attached: on this machine a DETACHED_PROCESS launch makes
torch stall a couple of hundred steps in (GPU 0 %, CPU time frozen), while a
plain console window keeps training normally.

Usage from the project root or anywhere:

    python src/launch_console.py --shapes p50_deep p50_mid p50_wide --seed 1234

Arguments after the script name are passed straight to run_grid.py.
"""
import os
import subprocess
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(SRC)
args = sys.argv[1:]
if args[:1] == ["--"]:
    args = args[1:]

log = os.path.join(BASE, "logs", "run_grid_console.log")
os.makedirs(os.path.dirname(log), exist_ok=True)
out = open(log, "a", encoding="utf-8", errors="replace")
CREATE_NEW_CONSOLE = 0x00000010
CREATE_NEW_PROCESS_GROUP = 0x00000200
proc = subprocess.Popen(
    [sys.executable, "-u", os.path.join(SRC, "run_grid.py"), *args],
    stdout=out,
    stderr=subprocess.STDOUT,
    cwd=SRC,
    creationflags=CREATE_NEW_CONSOLE | CREATE_NEW_PROCESS_GROUP,
    close_fds=True,
)
print("launched pid", proc.pid)
print("log", log)
