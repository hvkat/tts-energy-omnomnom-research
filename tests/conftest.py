import threading
import time

import pytest

from omnomnom.meters.base import Availability, Meter


class FakeMeter(Meter):
    """Meter with a known power level: idle_w, or load_w while .busy is set.

    Energy counter is computed exactly from the power timeline, so the profiler
    output can be compared against ground truth.
    """

    name = "fake"
    max_hz = 200.0

    def __init__(self, idle_w=10.0, load_w=30.0, counter=True, domain="gpu0", kind="gpu"):
        self.idle_w, self.load_w = idle_w, load_w
        self.counter = counter
        self.domain, self.kind = domain, kind
        self.busy = threading.Event()
        self._lock = threading.Lock()
        self._e = 0.0
        self._t = time.perf_counter()

    def _advance(self):
        with self._lock:
            now = time.perf_counter()
            self._e += (now - self._t) * self.power()
            self._t = now
            return self._e

    def power(self):
        return self.load_w if self.busy.is_set() else self.idle_w

    def set_busy(self, on):
        self._advance()
        (self.busy.set if on else self.busy.clear)()

    def available(self):
        return Availability(True)

    def energy_domains(self):
        return {self.domain: self.kind}

    def power_keys(self):
        return {self.domain: f"{self.domain}.power_w"}

    def read_energy(self):
        e = self._advance()
        return {self.domain: e if self.counter else None}

    def sample(self):
        self._advance()
        return {f"{self.domain}.power_w": self.power(), f"{self.domain}.temp_c": 50.0,
                f"{self.domain}.clock_reasons": 0x4 if self.busy.is_set() else 0x1}


@pytest.fixture
def fake_meter():
    return FakeMeter
