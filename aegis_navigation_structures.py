"""Data structures used by the AEGIS graph and search algorithms."""
from collections.abc import MutableMapping, MutableSet


class Queue:
    """FIFO with amortized constant-time removal."""

    def __init__(self):
        self._items = []
        self._head = 0

    def push(self, value):
        self._items.append(value)

    def pop(self):
        if not self:
            raise IndexError("pop from empty queue")
        item = self._items[self._head]
        self._items[self._head] = None
        self._head += 1
        if self._head * 2 >= len(self._items):
            self._items = self._items[self._head:]
            self._head = 0
        return item

    def __len__(self):
        return len(self._items) - self._head

    def snapshot(self, limit):
        return tuple(self._items[self._head:self._head + limit])

    def __bool__(self):
        return self._head < len(self._items)


class Stack:
    def __init__(self):
        self._items = []

    def push(self, value):
        self._items.append(value)

    def pop(self):
        return self._items.pop()

    def __len__(self):
        return len(self._items)

    def snapshot(self, limit):
        return tuple(self._items[-limit:])

    def __bool__(self):
        return bool(self._items)


class MinHeap:
    """Array-backed binary heap using the items' ordering."""

    def __init__(self):
        self._items = []

    def push(self, item):
        items = self._items
        index = len(items)
        items.append(item)
        while index:
            parent = (index - 1) // 2
            if not item < items[parent]:
                break
            items[index] = items[parent]
            index = parent
        items[index] = item

    def pop(self):
        items = self._items
        if not items:
            raise IndexError("pop from empty heap")
        minimum, last = items[0], items.pop()
        if items:
            index = 0
            while 2 * index + 1 < len(items):
                child = 2 * index + 1
                right = child + 1
                if right < len(items) and items[right] < items[child]:
                    child = right
                if not items[child] < last:
                    break
                items[index] = items[child]
                index = child
            items[index] = last
        return minimum

    def __len__(self):
        return len(self._items)

    def snapshot(self, limit):
        return tuple(self._items[:limit])

    def __bool__(self):
        return bool(self._items)


class PriorityQueue:
    """Min-priority queue that serves equal priorities in insertion order."""

    def __init__(self):
        self._heap = MinHeap()
        self._sequence = 0
        self.last_entry = None

    def push(self, priority, item):
        self.last_entry = priority, self._sequence, item
        self._heap.push(self.last_entry)
        self._sequence += 1

    def pop(self):
        self.last_entry = self._heap.pop()
        return self.last_entry[2]

    def __len__(self):
        return len(self._heap)

    def snapshot(self, limit):
        return tuple(self._heap.snapshot(limit))

    def __bool__(self):
        return bool(self._heap)


class HashMap(MutableMapping):
    """Separate-chaining hash table, grown at a load factor of 0.75."""

    def __init__(self):
        self._buckets = [[] for _ in range(8)]
        self._size = 0

    def _bucket(self, key):
        return self._buckets[hash(key) % len(self._buckets)]

    def __getitem__(self, key):
        for stored_key, value in self._bucket(key):
            if stored_key is key or stored_key == key:
                return value
        raise KeyError(key)

    def __setitem__(self, key, value):
        bucket = self._bucket(key)
        for index, (stored_key, _) in enumerate(bucket):
            if stored_key is key or stored_key == key:
                bucket[index] = (stored_key, value)
                return
        bucket.append((key, value))
        self._size += 1
        if 4 * self._size > 3 * len(self._buckets):
            previous = self._buckets
            self._buckets = [[] for _ in range(2 * len(previous))]
            for bucket in previous:
                for entry in bucket:
                    self._bucket(entry[0]).append(entry)

    def __delitem__(self, key):
        bucket = self._bucket(key)
        for index, (stored_key, _) in enumerate(bucket):
            if stored_key is key or stored_key == key:
                del bucket[index]
                self._size -= 1
                return
        raise KeyError(key)

    def __iter__(self):
        for bucket in self._buckets:
            for key, _ in bucket:
                yield key

    def __len__(self):
        return self._size


class HashSet(MutableSet):
    def __init__(self, values=()):
        self._map = HashMap()
        for item in values:
            self.add(item)

    def add(self, value):
        self._map[value] = None

    def discard(self, value):
        self._map.pop(value, None)

    def __contains__(self, value):
        return value in self._map

    def __iter__(self):
        return iter(self._map)

    def __len__(self):
        return len(self._map)


class DisjointSet:
    """Union by size with path compression for undirected connectivity."""

    def __init__(self, nodes=()):
        self._parent = {node: node for node in nodes}
        self._size = dict.fromkeys(self._parent, 1)

    def find(self, node):
        root = node
        while self._parent[root] != root:
            root = self._parent[root]
        while node != root:
            parent = self._parent[node]
            self._parent[node] = root
            node = parent
        return root

    def union(self, first, second):
        left, right = self.find(first), self.find(second)
        if left == right:
            return
        if self._size[left] < self._size[right]:
            left, right = right, left
        self._parent[right] = left
        self._size[left] += self._size[right]
