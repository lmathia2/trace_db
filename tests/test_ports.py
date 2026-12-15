import os
import subprocess
from pathlib import Path

import pytest

from trace_db.bench import ledger, ports


@pytest.fixture(autouse=True)
def reg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(ports, "DIR", tmp_path / "ports")
    monkeypatch.setattr(ports, "listening", lambda port: False)
    return tmp_path


def _dead_pid() -> int:
    p = subprocess.Popen(["true"])
    p.wait()
    return p.pid


def test_claim_blocks_other_owner_and_neighbour() -> None:
    assert ports.claim(9000, "X1")
    assert not ports.claim(9000, "X2")
    assert not ports.claim(9001, "X2")  # 9000's counts port
    assert not ports.claim(8999, "X2")  # its counts port would be 9000
    assert ports.holds(9000, "X1")
    assert not ports.holds(9000, "X2")
    ports.release(9000, "X2")  # not the owner: no effect
    assert ports.holds(9000, "X1")
    ports.release(9000, "X1")
    assert ports.claim(9000, "X2")


def test_stale_claim_is_taken_over() -> None:
    assert ports.claim(9100, "X1", pid=_dead_pid())
    assert ports.claim(9100, "X2")
    assert ports.holds(9100, "X2")


def test_acquire_picks_next_free_port() -> None:
    assert ports.claim(9200, "pilot", pid=os.getppid())  # live other process
    assert ports.acquire("X3", 9200) == (9202, False)
    with pytest.raises(ports.PortBusy):
        ports.acquire("X4", 9200, strict=True)


def test_acquire_skips_unclaimed_live_proxy_but_resumes_own(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ports, "listening", lambda port: port == 9300)
    assert ports.acquire("X5", 9300) == (9302, False)  # a proxy nobody claimed is not ours
    ports.claim(9300, "X6", pid=_dead_pid())  # X6 stopped, leaving its proxy
    assert ports.acquire("X6", 9300) == (9300, True)  # resume: reuse
    ports.release(9300, "X6")
    ports.claim(9300, "X6", pid=_dead_pid())
    assert ports.acquire("X7", 9300) == (9304, False)  # someone else does not take over a left proxy


def test_job_exclusivity_marks_counts_invalid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ledger, "ROOT", tmp_path / "experiments")
    e = ledger.start("t", "q", {"main": {"store_gb": 1.0, "index_gb": 1.0}}, exp_id="X0001", total=2)
    a = e.arm("main")
    for rep in range(2):
        a.query({"qid": "Q1-0", "class": "Q1_trace_open", "rep": rep, "s": 0.1, "s_first": 0.1, "right": True, "error": None,
                 "requests": 10, "mb": 1.0})  # fmt: skip
    a.event("job", peak_gb=1.0, exclusive=True)
    assert ledger.score(e)["arms"]["main"]["requests_total"] == 10
    a.event("job", peak_gb=1.0, exclusive=False)
    c = ledger.score(e)["arms"]["main"]
    assert c["counts_valid"] is False and c["requests_total"] is None and c["gb_read_total"] is None
    assert "n/a" in (e.dir / "scorecard.md").read_text()


def test_compare_skips_invalid_counts_and_counts_arm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ledger, "ROOT", tmp_path / "experiments")
    arms = {"main": {"store_gb": 1.0, "index_gb": 1.0}}
    p = ledger.start("p", "q", arms, exp_id="X0001", total=2)
    c = ledger.start("c", "q", arms, parent="X0001", exp_id="X0002", total=2)

    def fill(arm: ledger.Arm, req: int, excl: bool) -> None:
        for rep in range(2):
            arm.query({"qid": "Q1-0", "class": "Q1_trace_open", "rep": rep, "s": 0.1 + rep / 100, "s_first": 0.1 + rep / 100, "right": True,
                       "error": None, "requests": req, "mb": req / 10})  # fmt: skip
        arm.event("job", peak_gb=1.0, exclusive=excl)

    fill(p.arm("main"), 10, True)
    ledger.score(p)
    fill(c.arm("main"), 99, False)  # shared proxy: counts are garbage
    v = ledger.score(c)["vs_parent"]["main"]
    assert "requests" not in v["metrics"] and "gb_read" not in v["metrics"]
    fill(c.arm("counts"), 5, True)  # clean counts, own arm
    card = ledger.use_counts("X0002", "counts")
    assert list(card["arms"]) == ["main"] and card["arms"]["main"]["requests_total"] == 5
    assert card["vs_parent"]["main"]["metrics"]["requests"]["value"] == 0.5
    assert "counts from arm counts" in (c.dir / "scorecard.md").read_text()
