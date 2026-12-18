"""CPU-only byte and lifetime differential for retained texture generations."""

from collections import Counter
from dataclasses import dataclass, field


PAGE = 64 << 10


def pattern(seed):
    return bytes((i ^ (i >> 8) ^ seed) & 255 for i in range(PAGE))


def linearise(data):
    # Fixed independent permutation. The archived Radeon fixture establishes
    # real XG layout correctness separately from this ownership test.
    return b"".join(data[i + 4:i + 8] + data[i:i + 4] for i in range(0, len(data), 8))


@dataclass
class Prepared:
    source: bytes
    ready: tuple[str, int]
    image: bytes = field(init=False)
    readers: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        self.image = linearise(self.source)


def ready(completed, tickets):
    return all(completed[q] >= n for q, n in tickets.items())


def test():
    memory = {"A": pattern(17), "B": pattern(39), "unrelated": pattern(80)}
    epochs = Counter()
    completed = Counter()
    entries = {}
    generation, backing = 0, "A"
    prepared_bytes = 0
    requests = 0
    peak = 0

    def acquire(visibility, ticket):
        nonlocal requests, prepared_bytes, peak
        assert ready(visibility, {"copy": generation})
        requests += 1
        key = generation, backing, epochs[backing]
        if key not in entries:
            entries[key] = Prepared(memory[backing], ("compute", ticket))
            prepared_bytes += PAGE
            peak = max(peak, len(entries))
        return entries[key]

    def consume(view, visible, queue, ticket, reference):
        maker, number = view.ready
        if not ready(visible, {maker: number}):
            return False
        assert view.image == bytes(reference[i ^ 4] for i in range(len(reference)))
        view.readers[queue] = max(view.readers.get(queue, 0), ticket)
        return True

    def retire():
        current = generation, backing, epochs[backing]
        for key, view in list(entries.items()):
            queue, ticket = view.ready
            if key != current and completed[queue] >= ticket and ready(completed, view.readers):
                del entries[key]

    old = acquire(Counter(), 1)
    assert not consume(old, Counter(), "direct", 4, memory["A"])
    assert consume(old, Counter(compute=1), "direct", 4, memory["A"])
    assert consume(old, Counter(compute=1), "verify", 2, memory["A"])
    assert acquire(Counter(), 2) is old
    memory["unrelated"] = pattern(51)
    epochs["unrelated"] += 1
    assert acquire(Counter(), 3) is old

    # An alias through another VA writes a dword to the same physical page.
    memory["A"] = memory["A"][:4] + b"\x86\xc5\x10\x7f" + memory["A"][8:]
    epochs["A"] += 1
    changed = acquire(Counter(), 4)
    assert changed.image != old.image and changed.source == memory["A"]
    assert consume(changed, Counter(compute=4), "direct", 5, memory["A"])

    # Both remaps are visible to Compute via Copy's fence. Reusing the VA or
    # restoring the same physical page never publishes an older completion.
    generation, backing = 1, "B"
    assert not ready(Counter(), {"copy": generation})
    remapped = acquire(Counter(copy=1), 5)
    assert consume(remapped, Counter(compute=5), "direct", 6, memory["B"])
    generation, backing = 2, "A"
    restored = acquire(Counter(copy=2), 6)
    assert restored.image == changed.image and restored is not changed
    assert consume(restored, Counter(compute=6), "direct", 7, memory["A"])

    # Every reader of a retired view must complete. Direct alone is insufficient.
    completed.update(compute=6, direct=6, verify=1)
    retire()
    assert len(entries) == 2 and old in entries.values()
    completed["verify"] = 2
    retire()
    assert list(entries.values()) == [restored]
    assert peak == 4 and len(entries) == 1 and requests == 6 and prepared_bytes == 4 * PAGE
    print(f"{requests} requests, {prepared_bytes} preparation bytes vs {requests * PAGE}, "
          f"{peak * PAGE} peak and {len(entries) * PAGE} retained prepared bytes")


if __name__ == "__main__":
    test()
