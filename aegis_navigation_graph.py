"""Weighted directed adjacency lists and their undirected connectivity view."""
import math

from aegis_navigation_instrumentation import current_trace
from aegis_navigation_structures import DisjointSet, HashSet, Queue


class WeightedDigraph:
    def __init__(self):
        self.adjacency = {}
        self.revision = 0
        self._connectivity = None

    def replace(self, adjacency, *, topology_changed=None):
        """Publish adjacency. A supplied topology flag denotes a known change."""
        previous = self.adjacency
        if topology_changed is None:
            if adjacency == previous:
                return
            topology_changed = (adjacency.keys() != previous.keys() or
                                any(edges.keys() != previous[node].keys() for node, edges in adjacency.items()))
        if topology_changed:
            self._connectivity = None
        self.adjacency = adjacency
        self.revision += 1

    def set_edge(self, source, target, weight):
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Edge weights must be finite and nonnegative")
        edges = self.adjacency.setdefault(source, {})
        if edges.get(target) == weight:
            return
        if target not in edges:
            self._connectivity = None
        self.adjacency.setdefault(target, {})
        edges[target] = weight
        self.revision += 1

    def remove_edge(self, source, target):
        if target in self.adjacency.get(source, {}):
            del self.adjacency[source][target]
            self._connectivity = None
            self.revision += 1

    def weakly_connected(self, first, second):
        trace = current_trace.get()
        if first not in self.adjacency or second not in self.adjacency:
            if trace:
                trace.event("connectivity", source=first, node=second, connected=False,
                            reason="missing endpoint", graph_revision=self.revision)
            return False
        rebuilt = self._connectivity is None
        components = self.weak_component_labels() if rebuilt else self._connectivity
        connected = components[first] == components[second]
        if trace:
            trace.event("connectivity", source=first, node=second, connected=connected, rebuilt=rebuilt,
                        graph_revision=self.revision, method="undirected disjoint-set precheck")
        return connected

    def weak_component_labels(self):
        """Cached component IDs, stable until the graph's directed links change."""
        if self._connectivity is None:
            self._connectivity = self._weak_components()
        return self._connectivity

    def _weak_components(self):
        """Traverse outgoing links once, then join directed regions that touch."""
        adjacency = self.adjacency
        component = {}
        links = []
        for start in adjacency:
            if start in component:
                continue
            group = len(links)
            connections = set()
            links.append(connections)
            component[start] = group
            pending = [start]
            while pending:
                for target in adjacency[pending.pop()]:
                    other = component.get(target)
                    if other is None:
                        component[target] = group
                        pending.append(target)
                    elif other != group:
                        connections.add(other)
        if not any(links):
            return component
        groups = DisjointSet(range(len(links)))
        for group, connections in enumerate(links):
            for other in connections:
                groups.union(group, other)
        representatives = [groups.find(group) for group in range(len(links))]
        return {node: representatives[group] for node, group in component.items()}

    def reachable_from(self, start):
        """Follow outgoing edges only, regardless of undirected components."""
        if start not in self.adjacency:
            return HashSet()
        reached = HashSet([start])
        pending = Queue()
        pending.push(start)
        while pending:
            for target in self.adjacency[pending.pop()]:
                if target not in reached:
                    reached.add(target)
                    pending.push(target)
        return reached
