"""Independent mission battery packs and movement costs."""
from dataclasses import dataclass
from math import isfinite


@dataclass
class DualBattery:
    primary_capacity: float
    reserve_capacity: float
    switch_threshold: int

    def __post_init__(self):
        self.primary = float(self.primary_capacity)
        self.reserve = float(self.reserve_capacity)
        self.active = "primary"
        self.initial = self.primary + self.reserve
        self.consumed = 0.0
        self.received = 0.0
        self.switches = 0

    @property
    def usable_capacity(self):
        return self.primary_capacity - self.protected_primary + self.reserve_capacity

    @property
    def after_service(self):
        return max(0, self.primary - self.protected_primary) + self.reserve

    @property
    def balance_error(self):
        return self.primary + self.reserve - (self.initial + self.received - self.consumed)

    @property
    def protected_primary(self):
        return self.primary_capacity * self.switch_threshold / 100

    @property
    def usable(self):
        head = max(0, self.primary - self.protected_primary) if self.active == "primary" else 0
        return head + self.reserve

    @property
    def percentages(self):
        return (100 * self.primary / self.primary_capacity, 100 * self.reserve / self.reserve_capacity)

    def consume(self, cost):
        """Spend usable primary energy first. Return whether this spent the reserve boundary."""
        if not isfinite(cost) or cost < 0 or cost > self.usable + 1e-7:
            raise ValueError("The battery cannot supply this action.")
        stored = self.primary + self.reserve
        switched = False
        if self.active == "primary":
            primary_cost = min(cost, max(0, self.primary - self.protected_primary))
            self.primary -= primary_cost
            cost -= primary_cost
            if self.primary <= self.protected_primary + 1e-7:
                self.active = "reserve"
                switched = True
        self.reserve = max(0, self.reserve - cost)
        self.consumed += stored - self.primary - self.reserve
        self.switches += int(switched)
        return switched

    def receive_external(self, budget):
        """Put a single slot's accepted energy into primary, then reserve."""
        if not isfinite(budget) or budget < 0:
            raise ValueError("External supply must be finite and nonnegative.")
        primary = min(budget, self.primary_capacity - self.primary)
        reserve = min(budget - primary, self.reserve_capacity - self.reserve)
        self.primary += primary
        self.reserve += reserve
        self.received += primary + reserve
        return primary + reserve

    def restart_primary(self):
        if self.primary > self.protected_primary + 1e-7:
            self.active = "primary"


SENSOR_ENERGY = 0.025
WAIT_ENERGY = 0.035
ASSIST_ENERGY = 0.30


def edge_energy(a, b, severity=0, people=0):
    return 0.45 + 0.30 * (a[0] != b[0]) + 0.12 * severity + 0.15 * people

