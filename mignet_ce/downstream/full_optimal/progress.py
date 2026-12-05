"""Count terminal training tasks from the coordinator only."""

import sys
import time


class Progress:
    def __init__(self, total):
        self.total = total
        self.completed = 0
        self.last_report = 0.0
        self.bar = None
        if total and sys.stderr.isatty():
            from tqdm import tqdm

            self.bar = tqdm(total=total, unit="task", desc="Full Optimal")

    def advance(self):
        self.completed += 1
        if self.bar is not None:
            self.bar.update()
        elif self.completed == self.total or time.monotonic() - self.last_report >= 15:
            print(f"Full Optimal: {self.completed}/{self.total}", file=sys.stderr, flush=True)
            self.last_report = time.monotonic()

    def close(self):
        if self.bar is not None:
            self.bar.close()
