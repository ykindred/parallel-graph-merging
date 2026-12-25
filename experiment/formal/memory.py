"""Record the memory boundaries of Python phases on the same clock as native workers."""

import os
import time
from pathlib import Path


class CoreMemory:
    def __init__(self):
        self.path = os.environ.get("GGM_CPU_MEMORY_FILE")
        if self.path:
            self.first = self.rss()
            self.start = time.monotonic_ns()

    @staticmethod
    def rss():
        return (
            int(Path("/proc/self/statm").read_text().split()[1])
            * os.sysconf("SC_PAGE_SIZE")
            // 1024
        )

    def finish(self):
        if self.path:
            end = time.monotonic_ns()
            with open(self.path, "a") as out:
                print(self.start, end, self.first, self.rss(), file=out)
            self.path = None


def interval_peak(file, samples):
    intervals = [tuple(map(int, line.split())) for line in file.read_text().splitlines()]
    if not intervals or any(len(r) != 4 or r[0] > r[1] or min(r[2:]) <= 0 for r in intervals):
        raise ValueError("invalid CPU core memory boundaries")
    values = [v for _, _, first, last in intervals for v in (first, last)]
    middle = [
        rss
        for stamp, rss, _ in samples
        if rss is not None and any(lo <= stamp <= hi for lo, hi, _, _ in intervals)
    ]
    return max(values + middle), len(values) + len(middle)
