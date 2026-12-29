#!/usr/bin/env python3
"""pty_run.py — run a command inside a pty, relaying I/O with the real terminal
and recording everything to a log file.

usage: pty_run.py [--timeout SECS] <logfile> <cmd> [args...]

Why: memtest_vulkan's interactive device menu only renders on a real TTY, and
piping its output through `tee` hides the menu (and breaks the interaction).
This wrapper gives the child a full pty (exactly like running it directly)
while capturing the session for later parsing.

- SIGINT/SIGTERM to pty_run are forwarded to the child as ^C (pty byte 0x03),
  so graceful-shutdown children (memtest prints its PASS line) work as expected.
- --timeout: on expiry, ^C is sent, then SIGKILL 15 s later if the child lingers.
- Exit code = child's exit code (128+signal if signalled).
"""
import os
import pty
import re
import select
import signal
import sys
import time


def main(argv):
    timeout = None
    if argv and argv[0] == "--timeout":
        timeout = float(argv[1])
        argv = argv[2:]
    select_bus = None
    if argv and argv[0] == "--select-by-bus":
        select_bus = argv[1]
        argv = argv[2:]
    if len(argv) < 2:
        print("usage: pty_run.py [--timeout SECS] [--select-by-bus BUS] <logfile> <cmd> [args...]",
              file=sys.stderr)
        return 2
    logpath, cmd = argv[0], argv[1:]

    pid, master = pty.fork()
    if pid == 0:
        os.execvp(cmd[0], cmd)
        os._exit(127)

    def forward(signum, frame):
        # ^C through the pty -> the child's tty line discipline raises SIGINT
        try:
            os.write(master, b"\x03")
        except OSError:
            pass

    signal.signal(signal.SIGINT, forward)
    signal.signal(signal.SIGTERM, forward)

    log = open(logpath, "wb")
    stdin_fd = sys.stdin.fileno()
    deadline = time.time() + timeout if timeout else None
    kill_at = None
    stdin_open = True
    outbuf = b""
    injected = False
    try:
        while True:
            now = time.time()
            if deadline is not None and now > deadline and kill_at is None:
                forward(None, None)
                kill_at = now + 15.0
            if kill_at is not None and now > kill_at:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            watch = [master] + ([stdin_fd] if stdin_open else [])
            try:
                readable, _, _ = select.select(watch, [], [], 0.5)
            except InterruptedError:
                continue
            if master in readable:
                try:
                    data = os.read(master, 4096)
                except OSError:
                    data = b""
                if not data:
                    break  # child exited (EOF on the pty)
                log.write(data)
                log.flush()
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()
                if select_bus and not injected:
                    outbuf += data
                    pat = re.compile(rb"\s*(\d+):.*Bus=" + re.escape(select_bus.encode()), re.IGNORECASE)
                    while b"\n" in outbuf:
                        line, outbuf = outbuf.split(b"\n", 1)
                        m = pat.match(line)
                        if m:
                            num = m.group(1)
                            try:
                                os.write(master, num + b"\n")
                            except OSError:
                                pass
                            sys.stderr.write("[pty_run] auto-selected device %s (bus %s)\n" % (num.decode(), select_bus))
                            sys.stderr.flush()
                            injected = True
                            break
            if stdin_open and stdin_fd in readable:
                try:
                    data = os.read(stdin_fd, 4096)
                except OSError:
                    data = b""
                if data:
                    try:
                        os.write(master, data)
                    except OSError:
                        break
                else:
                    stdin_open = False  # EOF on stdin: stop watching it (busy-loop guard)
    finally:
        log.close()
        try:
            _, status = os.waitpid(pid, 0)
        except ChildProcessError:
            status = 0

    if os.WIFSIGNALED(status):
        return 128 + os.WTERMSIG(status)
    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))