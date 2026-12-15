"""Machine-wide claims on proxy ports, so two experiments never share a delaying, counting proxy.

A proxy on ``port`` also listens on ``port + 1`` (its counts), so a claim covers both. Counts are only valid when
nobody else sends requests through the same proxy or resets its counters; one claim per proxy makes that checkable.

A claim is ``<dir>/<port>.json`` with the owner (an experiment id or a tool name), the pid that holds it and the
start time. A claim whose pid is gone is stale and may be taken over. A live proxy may be reused only by the claim's
own owner (a resumed run) or when it is unclaimed and we pick it explicitly; a proxy nobody claimed is treated as
someone else's and skipped when a port is chosen automatically.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

DIR = Path(os.environ.get("TRACE_DB_PORTS_DIR", str(Path.home() / ".cache" / "trace_db" / "ports")))


class PortBusy(RuntimeError):
    pass


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _read(port: int) -> dict[str, Any] | None:
    try:
        d: dict[str, Any] = json.loads((DIR / f"{port}.json").read_text())
        return d
    except (OSError, json.JSONDecodeError):
        return None


def listening(port: int) -> bool:
    """A proxy already answers on this port's counts endpoint."""
    from trace_db.bench import s3local

    try:
        s3local.counts(port=port)
        return True
    except OSError:
        return False


def claim_of(port: int) -> dict[str, Any] | None:
    """The live claim that overlaps ``port`` and ``port + 1`` (its own file or a neighbour's), or None."""
    for p in (port, port - 1, port + 1):
        c = _read(p)
        if c and _alive(int(c["pid"])):
            return c
    return None


def claim(port: int, owner: str, pid: int | None = None) -> bool:
    """Take ``port`` (and ``port + 1``) for ``owner``. False if a live other holder has it or a neighbour overlaps;
    a stale claim (pid gone) is replaced. The same owner and pid may claim again."""
    pid = os.getpid() if pid is None else pid
    c = claim_of(port)
    if c and not (c["owner"] == owner and int(c["pid"]) == pid and int(c["port"]) == port):
        return False
    DIR.mkdir(parents=True, exist_ok=True)
    f = DIR / f"{port}.json"
    body = json.dumps({"port": port, "owner": owner, "pid": pid, "started": time.time()})
    if c is None:
        f.unlink(missing_ok=True)  # stale or absent
        try:
            fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL)  # two claimers at once: one wins
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as h:
            h.write(body)
    else:
        f.write_text(body)
    return True


def release(port: int, owner: str, pid: int | None = None) -> None:
    pid = os.getpid() if pid is None else pid
    c = _read(port)
    if c and c["owner"] == owner and int(c["pid"]) == pid:
        (DIR / f"{port}.json").unlink(missing_ok=True)


def holds(port: int, owner: str, pid: int | None = None) -> bool:
    """This owner and pid still hold the claim (so the proxy's counts are exclusively theirs)."""
    pid = os.getpid() if pid is None else pid
    c = _read(port)
    return bool(c and c["owner"] == owner and int(c["pid"]) == pid)


def acquire(owner: str, preferred: int, *, strict: bool = False, limit: int = 200) -> tuple[int, bool]:
    """Claim a port for ``owner``, starting at ``preferred`` and stepping by 2. Returns ``(port, reuse)``: reuse is
    True when a live proxy already runs there that this owner left (a resume). A port with a live proxy that is not
    ours, or a live claim of another owner, is skipped; with ``strict`` it is an error instead."""
    for k in range(limit):
        port = preferred + 2 * k
        c = claim_of(port)
        if c is None:
            c_old = _read(port)  # a stale claim of ours: its proxy may still run
            live = listening(port)
            if live and not (c_old and c_old["owner"] == owner):
                if strict:
                    raise PortBusy(f"port {port} has a proxy nobody claimed")
                continue
            if claim(port, owner):
                return port, live
            continue
        if strict:
            raise PortBusy(f"port {port} is claimed by {c['owner']} (pid {c['pid']})")
    raise PortBusy(f"no free proxy port from {preferred}")
