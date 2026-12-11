"""Pinned public agent-trace sources for the v3 corpus.

Each entry is a Hugging Face dataset at a fixed commit. ``inputs`` says how a model call's
input is known: ``observed`` when the source records every call's request, ``reconstructed``
when only the final conversation is kept and per-call inputs are rebuilt as its prefixes
(marked ``inferred`` in the canonical traces). ``format`` names the adapter that reads it;
``survey`` means the format has not been inspected yet. Downloads happen only in
``trace-bench fetch-all``; nothing here touches the network at import time.
"""

from __future__ import annotations

from typing import NamedTuple


class Source(NamedTuple):
    repo: str
    revision: str
    gb: float
    license: str | None
    format: str
    inputs: str


SOURCES: tuple[Source, ...] = (
    Source(
        "SWE-Gym/OpenHands-SFT-Trajectories",
        "4aaa5a4a4b5861f4799d2336908760c190ac3b17",
        0.01,
        "mit",
        "survey",
        "reconstructed",
    ),
    Source(
        "crispwisp/wisp-claude-code-sessions",
        "c2c90b59174318ab0b163ec9c9ac82bb879288ce",
        0.03,
        "mit",
        "claude_code_session",
        "reconstructed",
    ),
    Source(
        "trace-commons/agent-traces",
        "112ebd4d03ce852b00e935d523107c3d0c9a65bf",
        0.13,
        "cc-by-4.0",
        "session_mixed",
        "reconstructed",
    ),
    Source(
        "internlm/WildClawBench-Trajectories",
        "f2cafb4e53d0f5ae8edd2097c3b60276ecf2d04f",
        0.24,
        "mit",
        "survey",
        "reconstructed",
    ),
    Source(
        "SWE-Gym/OpenHands-Sampled-Trajectories",
        "baf3a4e4bff514d48ddc08a93a2ade5c126212c7",
        0.3,
        None,
        "survey",
        "reconstructed",
    ),
    Source(
        "Exgentic/traces-v2",
        "57f41f452d50ccd31e0827dca702dde50bce2b92",
        0.48,
        "cdla-permissive-2.0",
        "otlp",
        "observed",
    ),
    Source(
        "nebius/SWE-rebench-leaderboard-trajectories",
        "ed7fa382d5a6bbdd1524a0fde184f76fc88982e8",
        0.67,
        "cc-by-4.0",
        "survey",
        "reconstructed",
    ),
    Source(
        "MaxDevv/real-pi-coding-agent-traces-sessions",
        "8c593252ddad7dca08a0afc07896195fa73f2d6e",
        0.78,
        "other",
        "pi_session",
        "reconstructed",
    ),
    Source(
        "open-agent-leaderboard/traces",
        "fcb6c1a6f5b649cde515b6f787e8bdbaa11d626c",
        1.1,
        None,
        "survey",
        "reconstructed",
    ),
    Source(
        "nebius/SWE-agent-trajectories",
        "68195a1450865274106246d0d0296a1d6807b88e",
        1.11,
        "cc-by-4.0",
        "survey",
        "reconstructed",
    ),
    Source(
        "agent-data/misc-merged-claude-code-traces-v1",
        "d3c70c7bf588c57ab15c820b15d3c38fdb02765e",
        1.16,
        None,
        "survey",
        "reconstructed",
    ),
    Source(
        "lambda/hermes-agent-reasoning-traces",
        "b92885e4f0161d4b2536512710e004d4892cac6e",
        1.62,
        "apache-2.0",
        "survey",
        "reconstructed",
    ),
    Source(
        "nebius/SWE-rebench-openhands-trajectories",
        "35455389ab51bf5e2306bfd436ef72d0f98bf882",
        2.08,
        "cc-by-4.0",
        "survey",
        "reconstructed",
    ),
    Source(
        "nvidia/SWE-Hero-openhands-trajectories",
        "150bc119e52c647216fce285fd801f16b6fd745b",
        2.4,
        "cc-by-4.0",
        "survey",
        "reconstructed",
    ),
    Source(
        "AI-Secure/DTap-Bench-Agent-Trajectories",
        "836caf2fdd78b888ddd14fb62dc038e932e17898",
        2.6,
        "apache-2.0",
        "survey",
        "reconstructed",
    ),
    Source(
        "Hcompany/trajectories",
        "ede2a362c99ddba0d03f439c47a0b8fea6abae22",
        2.74,
        "apache-2.0",
        "survey",
        "reconstructed",
    ),
    Source(
        "webarena-x/webarena-infinity-trajectories",
        "73cf7f57a6ff61c95722a23bffdd9c1de4069bfe",
        3.05,
        "mit",
        "survey",
        "reconstructed",
    ),
    Source(
        "pngwn/agent-framework-benchmark-pi-traces",
        "57fd04b7f0a2ac84b304c3020118773c7852938d",
        3.66,
        "apache-2.0",
        "pi_session",
        "reconstructed",
    ),
    Source(
        "search-engine-bench/trajectories",
        "7148cb2cd594d847a4affcdcc0d4a053bb0ee472",
        3.93,
        "cc-by-nc-sa-4.0",
        "survey",
        "reconstructed",
    ),
    Source(
        "SWE-bench/SWE-smith-trajectories",
        "08e109b4a59eaeebf80e4675cd125d42e7ac99a4",
        4.22,
        "mit",
        "survey",
        "reconstructed",
    ),
    Source(
        "OpenHands/openhands-evaluation-outputs",
        "aa8977805b4cefd317001d80ddf1ad52790e9d23",
        4.61,
        "mit",
        "survey",
        "reconstructed",
    ),
    Source(
        "aisa-group/ResearchArena-Trajectories",
        "8cd737c58bdac876fbf7b137796508c99c6e9588",
        6.48,
        "apache-2.0",
        "survey",
        "reconstructed",
    ),
    Source(
        "ChrisDing1105/unified-agent-trajectories",
        "23a03aef957d960708b2fce967b766cad2beb217",
        7.09,
        "other",
        "survey",
        "reconstructed",
    ),
    Source(
        "aisa-group/PostTrainBench-Trajectories",
        "e724c747abd1460650b5d01ea4696d0663eb10c6",
        10.48,
        "apache-2.0",
        "survey",
        "reconstructed",
    ),
    Source(
        "nvidia/SWE-Zero-openhands-trajectories",
        "7b3cd106d00f60918e722d33a1d74bc67072a7ea",
        12.21,
        "cc-by-4.0",
        "survey",
        "reconstructed",
    ),
    Source(
        "mlfoundations/gelato-osworld-agent-trajectories",
        "b9495a8eca361b16d564e62cc0041ed3aecef618",
        13.2,
        "mit",
        "survey",
        "reconstructed",
    ),
    Source(
        "yangjunxiao2021/terminal-bench-science-trajectories",
        "b6673399aaf008168eb51891951082d3b60a9ba7",
        17.53,
        None,
        "survey",
        "reconstructed",
    ),
    Source(
        "CooperBench/trajectories", "906bc2f62325eb6f8ccb4cf221e63df051cb3c99", 27.1, "mit", "survey", "reconstructed"
    ),
    Source(
        "AlienKevin/SWE-ZERO-12M-trajectories",
        "44e028077c55e7255c328516c8bd76080fbb3840",
        35.97,
        "apache-2.0",
        "survey",
        "reconstructed",
    ),
    Source("agent-evals/hal_traces", "e7dcedc82b4f4bc819a170fd6616bdb44841c71e", 113.07, None, "hal_weave", "observed"),
)


class UrlSource(NamedTuple):
    name: str
    url: str
    sha256: str
    bytes: int
    license: str | None
    format: str
    inputs: str


# Sizes-only production traces (no message text): calibrates workload shape, not payloads.
URL_SOURCES: tuple[UrlSource, ...] = (
    UrlSource(
        "uw-syfi__TraceLab-v0.0.2",
        "https://github.com/uw-syfi/TraceLab/releases/download/v0.0.2/syfi_coding_trace.jsonl.gz",
        "11ce51ec0a25e3d1d95b025bca2f7d1647e47571eb7cc968acd5fc64d4b4fb65",
        100939722,
        "cc-by-4.0",
        "tracelab",
        "sizes_only",
    ),
)


def tagged_sources() -> tuple[Source, ...]:
    """The ``format:agent-traces`` crawl, pinned in agent_traces_tag.json (format: hf_agent_traces)."""
    import json
    from pathlib import Path

    doc = json.loads((Path(__file__).with_name("agent_traces_tag.json")).read_text())
    return tuple(
        Source(d["repo"], d["revision"], d["gb"], d["license"], "hf_agent_traces", "reconstructed")
        for d in doc["sources"]
    )


def all_sources() -> tuple[Source, ...]:
    seen = {s.repo for s in SOURCES}
    return SOURCES + tuple(s for s in tagged_sources() if s.repo not in seen)


def local_dir_name(repo: str) -> str:
    return repo.replace("/", "__")
