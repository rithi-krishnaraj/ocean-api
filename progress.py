"""
How far a statistics calculation has got, for the dashboard's progress bar.

The calculation runs in its own thread (app.py's stats jobs). It lists its steps with the
seconds each is expected to take (plan), then says which step it is on and how much of it
is done (update). The page polls snapshot(): the share done and the seconds left.

stats.py calls plan() and update() without knowing about jobs: they act on the progress
of the thread they run in, and do nothing in a thread without one.
"""
import threading
import time

_local = threading.local()

# The time left trusts the speed so far fully once this share of the work is done.
FULLY_TRUSTED_SHARE = 0.2


class Stopped(Exception):
    """The calculation was stopped from the page."""


class Progress:
    def __init__(self):
        self.lock = threading.Lock()
        self.started = time.monotonic()
        self.planned = self.started
        self.steps: dict[str, float] = {}   # step -> expected seconds
        self.done: dict[str, float] = {}    # step -> share of it done, 0 to 1
        self.step = "Reading the dataset"
        self.step_started = self.started
        self.stop_requested = False
        self.shown = 0.0   # the bar never moves back

    def plan(self, steps: dict[str, float]):
        with self.lock:
            self.steps = {name: max(seconds, 0.01) for name, seconds in steps.items()}
            self.done = {}
            self.planned = time.monotonic()

    def update(self, step: str, share: float = 0.0):
        if self.stop_requested:
            raise Stopped()
        with self.lock:
            if step != self.step:
                self.step_started = time.monotonic()
                # Earlier steps are finished; one that never started was not needed
                # (e.g. distances already calculated), so it drops out of the plan.
                for name in list(self.steps):
                    if name == step:
                        break
                    if name in self.done:
                        self.done[name] = 1.0
                    else:
                        del self.steps[name]
            self.step = step
            self.done[step] = min(max(share, 0.0), 1.0)

    def snapshot(self) -> dict:
        with self.lock:
            now = time.monotonic()
            total = sum(self.steps.values())
            done = 0.0
            for name, seconds in self.steps.items():
                share = self.done.get(name, 0.0)
                if name == self.step and share == 0:
                    # a step that reports nothing until it ends moves by its expected time
                    share = min(0.95, (now - self.step_started) / seconds)
                done += seconds * share
            fraction = done / total if total else 0.0
            self.shown = max(self.shown, fraction)
            seconds_left = None
            if total:
                left = total - done
                since_plan = now - self.planned
                if done > 0 and since_plan >= 1:
                    # from the expected times to the speed so far, more of it as more is done
                    trust = min(1.0, fraction / FULLY_TRUSTED_SHARE)
                    left *= (1 - trust) + trust * since_plan / done
                seconds_left = round(left, 1)
            return {"step": self.step, "fraction": round(self.shown, 4), "seconds_left": seconds_left,
                    "elapsed": round(now - self.started, 1)}


def current() -> Progress | None:
    return getattr(_local, "progress", None)


def use(p: Progress | None):
    """Make p the progress of the calling thread."""
    _local.progress = p


def plan(steps: dict[str, float]):
    p = current()
    if p:
        p.plan(steps)


def update(step: str, share: float = 0.0):
    p = current()
    if p:
        p.update(step, share)
