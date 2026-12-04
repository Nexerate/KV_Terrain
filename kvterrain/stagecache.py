"""
kvterrain.stagecache
====================

Reuse a stage's outputs when nothing that made them has changed.

A cached stage is keyed by a hash of everything it read:

  * its CODE: the source of the modules it calls, followed through their
    imports within kvterrain (so an edit anywhere it can reach changes the key),
    plus any extra source text the caller names (its own block in process.py);
  * its CONFIG: the options it was given;
  * its INPUTS: the arrays and objects it started from, by content.

A run reuses an entry only when the key matches, so a stale entry cannot be
loaded: changing any of the three makes a different key. Nothing is ever
invalidated by hand; `rerun_from` only skips reading the cache for that stage
and those after it (the fresh result is still written).

Entries are pickles under `<dir>/<stage>-<key>.pkl`; only the newest per stage
is kept (a Norefjell front is several GB). Arrays the caller can rebuild cheaply
from what is kept are left out, each only after its rebuild was checked to match
it exactly (`save(..., rebuild=)`, `restore`).
"""

from __future__ import annotations

import ast
import glob
import hashlib
import os
import pickle
import time
from typing import Iterable, Optional

import numpy as np

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
KEEP_PER_STAGE = 1


def _kvterrain_imports(path: str) -> set:
    """Names of the kvterrain modules a module imports (relative or absolute)."""
    tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level == 1 and node.module is None:          # from . import a, b
                out.update(a.name for a in node.names)
            elif node.level == 1:                                # from .a import x
                out.add(node.module.split(".")[0])
            elif node.module and node.module.split(".")[0] == "kvterrain":
                parts = node.module.split(".")
                if len(parts) > 1:
                    out.add(parts[1])
                else:
                    out.update(a.name for a in node.names)
        elif isinstance(node, ast.Import):
            for a in node.names:
                parts = a.name.split(".")
                if parts[0] == "kvterrain" and len(parts) > 1:
                    out.add(parts[1])
    return {m for m in out if os.path.exists(os.path.join(_PKG_DIR, m + ".py"))}


def module_closure(modules: Iterable[str], exclude: Iterable[str] = ()) -> list:
    """`modules` and every kvterrain module they import, transitively, sorted.
    `exclude` names modules whose source the caller hashes in part instead (the
    calling module itself)."""
    exclude = set(exclude)
    seen: set = set()
    todo = [m for m in modules if m not in exclude]
    while todo:
        m = todo.pop()
        if m in seen or m in exclude:
            continue
        seen.add(m)
        todo.extend(_kvterrain_imports(os.path.join(_PKG_DIR, m + ".py")) - seen)
    return sorted(seen)


def code_hash(modules: Iterable[str], extra: Iterable[str] = (),
              exclude: Iterable[str] = ()) -> str:
    h = hashlib.blake2b(digest_size=16)
    for m in module_closure(modules, exclude):
        h.update(m.encode())
        h.update(open(os.path.join(_PKG_DIR, m + ".py"), "rb").read())
    for text in extra:
        h.update(b"\0extra\0")
        h.update(text.encode())
    return h.hexdigest()


def _feed(h, obj) -> None:
    if isinstance(obj, np.ndarray):
        a = np.ascontiguousarray(obj)
        h.update(f"nd{a.dtype.str}{a.shape}".encode())
        h.update(memoryview(a).cast("B"))
    elif isinstance(obj, dict):
        h.update(b"{")
        for k in sorted(obj, key=repr):
            h.update(repr(k).encode())
            _feed(h, obj[k])
        h.update(b"}")
    elif isinstance(obj, (list, tuple)):
        h.update(b"[" if isinstance(obj, list) else b"(")
        for v in obj:
            _feed(h, v)
        h.update(b"]")
    elif obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        h.update(repr(obj).encode())
    else:
        h.update(type(obj).__qualname__.encode())
        h.update(pickle.dumps(obj, protocol=5))


def key(code: str, config, inputs) -> str:
    """The cache key: code hash, config and inputs, by content."""
    h = hashlib.blake2b(digest_size=16)
    h.update(code.encode())
    h.update(b"\0config\0")
    _feed(h, config)
    h.update(b"\0inputs\0")
    _feed(h, inputs)
    return h.hexdigest()


_REBUILT = "__stagecache_rebuilt__"


def _same(a, b) -> bool:
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return (a.dtype == b.dtype and a.shape == b.shape
                and np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))
    return False


def restore(state: dict, rebuild: dict) -> None:
    """Rebuild, in place, the entries `save` left out of a loaded state."""
    for key_ in state.pop(_REBUILT, []):
        state[key_] = rebuild[key_](state)


class StageCache:
    """`dir` None switches caching off. `order` is the stages in run order, so
    `rerun_from` can tell which come after it."""

    def __init__(self, dir: Optional[str], order: Iterable[str],
                 rerun_from: Optional[str] = None):
        self.dir = dir
        self.order = list(order)
        if rerun_from is not None and rerun_from not in self.order:
            raise ValueError(f"rerun_from must be one of {self.order}, "
                             f"not {rerun_from!r}")
        self.rerun_from = rerun_from
        self.report: dict = {}

    def _forced(self, stages: Iterable[str]) -> bool:
        if self.rerun_from is None:
            return False
        first = self.order.index(self.rerun_from)
        return any(self.order.index(s) >= first for s in stages)

    def _path(self, name: str, k: str) -> str:
        return os.path.join(self.dir, f"{name}-{k}.pkl")

    def load(self, name: str, k: str, covers: Iterable[str]):
        """The cached state for `name` under key `k`, or None. `covers` is the
        pipeline stages the entry stands for (for `rerun_from`)."""
        if self.dir is None:
            self.report[name] = "off"
            return None
        if self._forced(covers):
            self.report[name] = "rerun"
            return None
        p = self._path(name, k)
        if not os.path.exists(p):
            self.report[name] = "miss"
            return None
        t0 = time.perf_counter()
        with open(p, "rb") as fh:
            state = pickle.load(fh)
        os.utime(p)
        self.report[name] = f"hit ({time.perf_counter() - t0:.1f} s to load)"
        return state

    def save(self, name: str, k: str, state: dict,
             rebuild: Optional[dict] = None) -> None:
        """Write `state`. `rebuild` maps a key of it to a function of the state
        that recomputes it; that entry is left out of the file when the function
        reproduces it exactly, and `restore` rebuilds it on load."""
        if self.dir is None:
            return
        os.makedirs(self.dir, exist_ok=True)
        p = self._path(name, k)
        tmp = p + f".tmp{os.getpid()}"
        kept = dict(state)
        dropped = []
        for key_, fn in (rebuild or {}).items():
            if key_ in kept and _same(fn(state), kept[key_]):
                del kept[key_]
                dropped.append(key_)
        kept[_REBUILT] = dropped
        with open(tmp, "wb") as fh:
            pickle.dump(kept, fh, protocol=5)
        os.replace(tmp, p)
        old = sorted(glob.glob(os.path.join(self.dir, f"{name}-*.pkl")),
                     key=os.path.getmtime, reverse=True)
        for q in old[KEEP_PER_STAGE:]:
            try:
                os.remove(q)
            except OSError:
                pass
