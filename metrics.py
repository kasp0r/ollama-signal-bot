"""Small in-process metrics registry for the bot and Web UI."""

from collections import deque


class Metrics:
    """A JSON-serializable counter/gauge/histogram registry.

    The bot runs in one asyncio event loop, so no locking is required. Histogram
    samples are bounded; cumulative count/sum/min/max are retained.
    """

    def __init__(self):
        self._counters: dict[str, float] = {}
        self._gauges: dict[str, float] = {}
        self._histograms: dict[str, dict] = {}

    def inc(self, name: str, amount: float = 1) -> None:
        if isinstance(amount, bool) or not isinstance(amount, (int, float)):
            return
        self._counters[name] = self._counters.get(name, 0) + amount

    def gauge(self, name: str, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return
        self._gauges[name] = value

    def observe(self, name: str, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return
        hist = self._histograms.get(name)
        if hist is None:
            hist = {
                "count": 0,
                "sum": 0.0,
                "min": float(value),
                "max": float(value),
                "samples": deque(maxlen=256),
            }
            self._histograms[name] = hist
        hist["count"] += 1
        hist["sum"] += float(value)
        hist["min"] = min(hist["min"], float(value))
        hist["max"] = max(hist["max"], float(value))
        hist["samples"].append(float(value))

    def snapshot(self) -> dict:
        histograms = {}
        for name, hist in self._histograms.items():
            samples = list(hist["samples"])
            count = hist["count"]
            histograms[name] = {
                "count": count,
                "sum": round(hist["sum"], 3),
                "min": round(hist["min"], 3),
                "max": round(hist["max"], 3),
                "avg": round(hist["sum"] / count, 3) if count else 0.0,
                "p95": round(_percentile(samples, 0.95), 3),
            }
        return {
            "counters": dict(sorted(self._counters.items())),
            "gauges": dict(sorted(self._gauges.items())),
            "histograms": dict(sorted(histograms.items())),
        }

    def reset(self) -> None:
        self._counters.clear()
        self._gauges.clear()
        self._histograms.clear()


def _percentile(samples: list[float], percentile: float) -> float:
    if not samples:
        return 0.0
    if len(samples) == 1:
        return samples[0]
    ordered = sorted(samples)
    index = (len(ordered) - 1) * percentile
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


metrics = Metrics()
