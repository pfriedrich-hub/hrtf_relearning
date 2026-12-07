"""Small process helpers for the rig: find and kill processes left behind by a
crashed or abandoned console (pybinsim workers, a console still holding the
motion sensor's COM port).
"""
import logging
import os
import signal
import subprocess
import sys
from pathlib import Path


def pid_is_python(pid):
    """True if `pid` is alive and a python process (guards against PID reuse)."""
    if sys.platform == 'win32':
        out = subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/FO', 'CSV', '/NH'],
                             capture_output=True, text=True).stdout
        return 'python' in out.lower()
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        with open(f'/proc/{pid}/cmdline', 'rb') as f:
            return b'python' in f.read()
    except OSError:
        return True     # no /proc (macOS): alive is the best we can tell


def kill_tree(pid):
    """Force-kill a process and everything it spawned."""
    if sys.platform == 'win32':
        subprocess.run(['taskkill', '/F', '/T', '/PID', str(pid)], capture_output=True)
    else:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def kill_stale(pid_file, what):
    """Kill the python process recorded in `pid_file` (and its children) if it
    is still alive and is not this process, then remove the file."""
    pid_file = Path(pid_file)
    try:
        pid = int(pid_file.read_text().strip())
    except (OSError, ValueError):
        return
    if pid != os.getpid() and pid_is_python(pid):
        logging.warning(f'Stopping leftover {what} (pid {pid}) from an earlier run')
        kill_tree(pid)
    pid_file.unlink(missing_ok=True)


def write_pid(pid_file, pid=None):
    Path(pid_file).write_text(str(os.getpid() if pid is None else pid))


def clear_pid(pid_file, pid=None):
    """Remove `pid_file` if it still names `pid` (default: this process)."""
    pid_file = Path(pid_file)
    try:
        if int(pid_file.read_text().strip()) == (os.getpid() if pid is None else pid):
            pid_file.unlink(missing_ok=True)
    except (OSError, ValueError):
        pass


def pids_on_udp_ports(ports):
    """PIDs of processes bound to any of the local UDP `ports`."""
    ports = {int(p) for p in ports}
    pids = set()
    if sys.platform == 'win32':
        out = subprocess.run(['netstat', '-ano', '-p', 'UDP'],
                             capture_output=True, text=True).stdout
        for line in out.splitlines():
            parts = line.split()
            # UDP  0.0.0.0:10000  *:*  1234
            if len(parts) >= 4 and parts[0].upper() == 'UDP':
                try:
                    port = int(parts[1].rsplit(':', 1)[1])
                    pid = int(parts[-1])
                except (IndexError, ValueError):
                    continue
                if port in ports:
                    pids.add(pid)
    else:
        for port in ports:
            out = subprocess.run(['lsof', '-t', f'-iUDP:{port}'],
                                 capture_output=True, text=True).stdout
            pids.update(int(x) for x in out.split() if x.isdigit())
    pids.discard(os.getpid())
    return pids


def free_udp_ports(ports, what='process'):
    """Kill python processes (and their children) holding any of `ports`."""
    for pid in pids_on_udp_ports(ports):
        if pid_is_python(pid):
            logging.warning(f'Stopping leftover {what} (pid {pid}) holding UDP port(s) {sorted(ports)}')
            kill_tree(pid)
        else:
            logging.error(f'UDP port(s) {sorted(ports)} held by non-python pid {pid} -- not touched')
