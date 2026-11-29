"""ink2 prefill goal: a prefix cache for InklingTT / InklingEP (plain decode, spec, the batched scheduler's slots).
An entry is a full copy of the cross-token state after a prompt prefix: every visit's K / V cache (global: all L
slots; local: the 1056-slot ring incl. sink), every conv history (h3 or the 3 hist rows), and the position. Entries
are allocated up front (before any trace capture: section-14 rule); save / restore are on-card copies.
A hit restores the state of the longest saved prefix of a prompt; only the rest is prefilled. Off unless used."""
import ttnn


class PrefixCache:
    def __init__(self, m, n_entries=1):
        self.m = m
        self.ents = [self._alloc() for _ in range(n_entries)]
        self.keys = [None] * n_entries   # (tuple of prefix ids, pos)
        self.lru = list(range(n_entries))

    def _alloc(self):
        m = self.m
        e = {"K": [ttnn.clone(t) for t in m.K], "V": [ttnn.clone(t) for t in m.V], "conv": []}
        for cv in m.conv:
            d = {}
            for c, st in cv.items():
                d[c] = ttnn.clone(st.h3) if getattr(st, "h3", None) is not None and not st.hist else [ttnn.clone(h) for h in st.hist]
            e["conv"].append(d)
        return e

    @staticmethod
    def _cp(src, dst):
        if isinstance(src, list):
            for a, b in zip(src, dst):
                ttnn.copy(a, b)
        else:
            ttnn.copy(src, dst)

    def _state(self):
        m = self.m
        conv = []
        for cv in m.conv:
            conv.append({c: (st.h3 if getattr(st, "h3", None) is not None and not st.hist else st.hist) for c, st in cv.items()})
        return m.K, m.V, conv

    def save(self, ids):
        """the model's state now (after prefilling ids) into the least recently used entry."""
        i = self.lru.pop(0)
        e = self.ents[i]
        K, V, conv = self._state()
        for a, b in zip(K, e["K"]):
            ttnn.copy(a, b)
        for a, b in zip(V, e["V"]):
            ttnn.copy(a, b)
        for cs, ce in zip(conv, e["conv"]):
            for c in cs:
                self._cp(cs[c], ce[c])
        self.keys[i] = (tuple(ids), self.m.pos)
        self.lru.append(i)
        return i

    def lookup(self, ids):
        """index of the entry with the longest saved prefix of ids, or None."""
        best, bi = 0, None
        t = tuple(ids)
        for i, k in enumerate(self.keys):
            if k is not None and len(k[0]) <= len(t) and len(k[0]) > best and t[:len(k[0])] == k[0]:
                best, bi = len(k[0]), i
        return bi

    def restore(self, i):
        e = self.ents[i]
        K, V, conv = self._state()
        for a, b in zip(e["K"], K):
            ttnn.copy(a, b)
        for a, b in zip(e["V"], V):
            ttnn.copy(a, b)
        for ce, cs in zip(e["conv"], conv):
            for c in cs:
                self._cp(ce[c], cs[c])
        self.m.pos = self.keys[i][1]
        self.lru.remove(i)
        self.lru.append(i)
        return len(self.keys[i][0])
