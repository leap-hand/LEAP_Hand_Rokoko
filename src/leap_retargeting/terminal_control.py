import os
import select
import time


class TerminalControl:
    def __init__(self):
        # ROS launch owns child stdin. Read its controlling terminal directly.
        try:
            self._fd = os.open("/dev/tty", os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
        except OSError as exc:
            raise RuntimeError("Run this command from an interactive terminal") from exc

    def poll(self):
        if not select.select([self._fd], [], [], 0)[0]:
            return False
        try:
            line = os.read(self._fd, 4096)
        except BlockingIOError:
            return False
        if not line:
            raise RuntimeError("Operator terminal input closed")
        return line in (b"\n", b"\r\n")

    def close(self):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


# Operator messages only; debouncing here never delays a control decision.
class OperatorConsole:
    def __init__(self, label="LEAP", settle_s=0.4):
        self.label = label
        self.settle_s = settle_s
        self._candidate = None
        self._since = 0.0
        self._shown = None

    def show(self, state, detail, *, immediate=False):
        now = time.monotonic()
        key = (state, detail)
        if key != self._candidate:
            self._candidate, self._since = key, now
        if key == self._shown:
            return
        if immediate or self._shown is None or now - self._since >= self.settle_s:
            print(f"[{self.label}] {state}: {detail}", flush=True)
            self._shown = key
