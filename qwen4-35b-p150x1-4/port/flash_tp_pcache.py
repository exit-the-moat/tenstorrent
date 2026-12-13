# flash1: prefix caching for the TP/EP prefill.
# At every full chunk boundary b (multiple of the chunk C) of a prompt in session slot s, a snapshot is kept in host
# RAM, keyed by a hash of the token ids [0, b): the GDN recurrent + conv state of all GDN layers, the QSA decode
# windows / key rings of that slot (small), the PLE token history + conv history, the position. The QSA KV cache and
# block-key cache are positional: a later prompt in the same slot that shares the prefix [0, b) finds them unchanged
# (positions >= b get overwritten by its own tail). On a hit: restore the snapshot, prefill only the tail.
# A prefill that starts at position p in slot s invalidates that slot's snapshots beyond p.
import hashlib, os, time
from collections import OrderedDict
import numpy as np
import torch
import ttnn


class PrefixCache:
    def __init__(self, model, prefill, max_entries=16):
        self.m, self.pf, self.mc = model, prefill, model.mc
        self.max = max_entries
        self.snaps = OrderedDict()          # (slot, key) -> snapshot
        self.stats = dict(hits=0, misses=0, saved=0, restore_s=0.0, save_s=0.0)

    @staticmethod
    def key(ids, b):
        return hashlib.blake2b(np.asarray(ids[:b], np.int64).tobytes(), digest_size=16).hexdigest()

    def _tensors(self, s):
        """(tensor, dtype, layout) of every per-slot state tensor (fixed order)."""
        out = []
        for lay in self.m.layers:
            if lay["type"] == "linear_attention":
                for t in lay["states"][s]:
                    out.append(t)
            else:
                q = lay["mix"]
                out += [q.win[s * q.nkv + g] for g in range(q.nkv)] + [q.kcw[s], q.ring[s]]
        return out

    def save(self, s, ids, b):
        t0 = time.time()
        ple = self.m.ples[s]
        snap = dict(pos=b, parts=[[ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)] for t in self._tensors(s)],
                    # the prefetch thread runs ahead and has already appended later tokens to ple.hist: keep [0, b)
                    ple=(list(ple.hist[:b]), ple.cbuf.clone(), (0, -1)))
        k = (s, self.key(ids, b))
        self.snaps[k] = snap; self.snaps.move_to_end(k)
        while len(self.snaps) > self.max:
            self.snaps.popitem(last=False)
        self.stats["saved"] += 1; self.stats["save_s"] += time.time() - t0

    def restore(self, s, snap):
        t0 = time.time()
        mc = self.mc
        for t, parts in zip(self._tensors(s), snap["parts"]):
            ttnn.copy_host_to_device_tensor(mc.host_parts([p.view(*t.shape) for p in parts], t.dtype, t.layout), t)
        ple = self.m.ples[s]
        ple.hist, ple.cbuf, ple._eos_seen = list(snap["ple"][0]), snap["ple"][1].clone(), snap["ple"][2]
        b = snap["pos"]
        self.m.pos[s] = b
        for lay in self.m.layers:
            if lay["type"] != "linear_attention":
                lay["mix"].pos[s] = b
        self.stats["restore_s"] += time.time() - t0

    def invalidate(self, s, p):
        for k in [k for k, v in self.snaps.items() if k[0] == s and v["pos"] > p]:
            del self.snaps[k]

    def prefill(self, s, toks, C, prefetch=True):
        """Prefill toks in slot s using the longest cached prefix; returns (last-row logits, start position used)."""
        b = 0
        for cand in range((len(toks) - 1) // C * C, 0, -C):          # leave >= 1 token to compute
            snap = self.snaps.get((s, self.key(toks, cand)))
            if snap is not None:
                b = cand
                break
        if b:
            self.stats["hits"] += 1
            self.restore(s, snap)
        else:
            self.stats["misses"] += 1
            self.m.reset(s)
        self.invalidate(s, b)
        if prefetch:
            self.pf.start_prefetch(s, toks[b:], C)
        lg = None
        TC = int(os.environ.get("FLASH_TAIL_CHUNK", "0"))       # >0: the last partial chunk in rows of TC, not C
        for st in range(b, len(toks), C):
            ch = toks[st:st + C]
            cc = C if (TC <= 0 or len(ch) == C) else min(C, -(-len(ch) // TC) * TC)
            lg = self.pf.prefill(s, st, ch + [0] * (cc - len(ch)), len(ch))
            if len(ch) == C:
                self.save(s, toks, st + C)
        self.pf.pref = None
        return lg, b
