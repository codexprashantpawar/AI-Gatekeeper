"""Handle a transient decode miss without reopening a working IP camera."""

import time


class StreamHealth:
    def __init__(self):
        self.last_frame = None
        self.recovered_reads = 0
        self.failed_reads = 0
        self.open_failures = 0

    def read(self, cap):
        start = time.monotonic()
        ok, frame = cap.read()
        if not ok or frame is None or not frame.size:
            # Only retry a quick decoder miss. A timed-out read already consumed
            # the network timeout and should proceed directly to reconnect.
            if time.monotonic() - start < 0.25:
                time.sleep(0.04)
                ok, frame = cap.read()
            if not ok or frame is None or not frame.size:
                self.failed_reads += 1
                return False, None
            self.recovered_reads += 1
        self.last_frame = time.monotonic()
        return True, frame

    def report(self):
        last = self.last_frame
        return {
            "frame_age_ms": round(1000 * (time.monotonic() - last))
            if last is not None
            else None,
            "recovered_reads": self.recovered_reads,
            "failed_reads": self.failed_reads,
            "open_failures": self.open_failures,
        }
