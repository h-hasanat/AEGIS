"""Charging ownership and FIFO waiting for one-cell stations."""
from collections import deque


class ChargingStations:
    def __init__(self, building):
        self.queues = {cell: deque() for cell in sorted(building.charging_stations)}
        self.targets = {}
        self.sessions = set()
        self.events = 0

    def request(self, owner, cell):
        if self.targets.get(owner) != cell:
            self.release(owner)
            self.targets[owner] = cell
            self.queues[cell].append(owner)

    def allowed(self, owner, cell):
        line = self.queues.get(cell)
        return not line or line[0] == owner

    def begin(self, owner):
        if owner not in self.sessions:
            self.sessions.add(owner)
            self.events += 1
            return True
        return False

    def release(self, owner):
        cell = self.targets.pop(owner, None)
        self.sessions.discard(owner)
        if cell is not None:
            self.queues[cell].remove(owner)
