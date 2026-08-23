"""
test_data_cache.py
------------------
Covers _write_cache, which is the one part of data_loader.py with logic worth
getting wrong: the cache must never be left half-written for the readers that
run outside the download lock, and a cache that cannot be swapped (Windows
holds a lock on any file a reader still has open) must not fail the request.

Run:  pytest test_data_cache.py     or     python test_data_cache.py
"""

import os
import pandas as pd

import data_loader
from data_loader import _write_cache


def frame():
    return pd.DataFrame({"Close": [1.0, 2.0]}, index=pd.to_datetime(["2026-01-01", "2026-01-02"]))


def test_writes_readable_csv(tmp="_t_ok.csv"):
    path = os.path.join(data_loader.DATA_DIR, tmp)
    try:
        _write_cache(path, "t_ok", frame())
        got = pd.read_csv(path, index_col=0, parse_dates=True)
        assert len(got) == 2, f"expected 2 rows, got {len(got)}"
        assert not [f for f in os.listdir(data_loader.DATA_DIR) if f.startswith(tmp)
                    and f.endswith(".tmp")], "temp file left behind"
    finally:
        for f in os.listdir(data_loader.DATA_DIR):
            if f.startswith(tmp):
                os.remove(os.path.join(data_loader.DATA_DIR, f))


def test_locked_destination_does_not_raise(tmp="_t_locked.csv"):
    """A destination Windows refuses to overwrite must degrade, not explode."""
    path = os.path.join(data_loader.DATA_DIR, tmp)
    orig = os.replace
    os.replace = lambda *a, **k: (_ for _ in ()).throw(PermissionError("WinError 5"))
    try:
        _write_cache(path, "t_locked", frame())  # must return normally
        assert not os.path.exists(path), "should not have written a locked destination"
        assert not [f for f in os.listdir(data_loader.DATA_DIR) if f.startswith(tmp)], \
            "temp file left behind after giving up"
    finally:
        os.replace = orig
        for f in os.listdir(data_loader.DATA_DIR):
            if f.startswith(tmp):
                os.remove(os.path.join(data_loader.DATA_DIR, f))


if __name__ == "__main__":
    passed = failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                passed += 1
            except AssertionError as e:
                failed += 1
                print(f"FAIL {name}: {e}")
    print(f"\n{passed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)
