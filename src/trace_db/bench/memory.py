"""Process and system memory probes for the pool build's memory guard (stdlib only).

``footprint`` is what counts against RAM including compressed and swapped pages: resident size
under-reports exactly when memory is short. ``available`` counts only pages that can be handed
out without compressing or swapping (free + clean file cache); macOS's own "free percentage"
(``kern.memorystatus_level``) also counts other programs' active pages, so it stays high until
the machine is already stuck.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import sys
from pathlib import Path

GB = 1024**3
_RUSAGE_INFO_V4 = 4
_FOOTPRINT, _LIFETIME_MAX = 7, 28  # uint64 fields after the 16-byte uuid (sys/resource.h)


class _RusageV4(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16), ("v", ctypes.c_uint64 * 35)]


_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True) if sys.platform == "darwin" else None


def _rusage(pid: int) -> tuple[int, int]:
    assert _libc is not None
    r = _RusageV4()
    if _libc.proc_pid_rusage(ctypes.c_int(pid), ctypes.c_int(_RUSAGE_INFO_V4), ctypes.byref(r)) != 0:
        return 0, 0
    return int(r.v[_FOOTPRINT]), int(r.v[_LIFETIME_MAX])


def _proc_kb(path: str, *keys: str) -> dict[str, int]:
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return {}
    kv = dict(x.split(":", 1) for x in lines if ":" in x)
    return {k: int(kv[k].split()[0]) * 1024 for k in keys if k in kv}


def footprint(pid: int) -> int:
    """Current memory of one process in bytes (0 once it is gone)."""
    if _libc is not None:
        return _rusage(pid)[0]
    return sum(_proc_kb(f"/proc/{pid}/status", "VmRSS", "VmSwap").values())


def peak_footprint(pid: int) -> int:
    """Highest memory the process has had (0 once it is gone)."""
    if _libc is not None:
        return _rusage(pid)[1]
    return sum(_proc_kb(f"/proc/{pid}/status", "VmHWM").values())


def _sysctl(name: str, n: int = 1) -> list[int]:
    """The first ``n`` uint64 (or the single uint32) of a numeric sysctl."""
    assert _libc is not None
    buf = (ctypes.c_uint64 * 8)()
    size = ctypes.c_size_t(ctypes.sizeof(buf))
    if _libc.sysctlbyname(name.encode(), buf, ctypes.byref(size), None, ctypes.c_size_t(0)) != 0:
        raise OSError(ctypes.get_errno(), f"sysctl {name}")
    return [int(x) for x in buf[:n]]


def available() -> int:
    """Bytes the system can hand out without compressing or swapping."""
    if _libc is not None:
        pages = _sysctl("vm.page_free_count")[0] + _sysctl("vm.page_pageable_external_count")[0]
        return pages * _sysctl("hw.pagesize")[0]
    return _proc_kb("/proc/meminfo", "MemAvailable").get("MemAvailable", 0)


def swap_used() -> int:
    if _libc is not None:
        return _sysctl("vm.swapusage", 3)[2]  # struct xsw_usage {total, avail, used, ...}
    m = _proc_kb("/proc/meminfo", "SwapTotal", "SwapFree")
    return m.get("SwapTotal", 0) - m.get("SwapFree", 0)
