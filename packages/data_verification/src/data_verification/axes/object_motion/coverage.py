"""Object Motion axis, factor belt speed: episodes per speed bin, and where the test runs' speeds fall.

A requirement splits [speedMin, speedMax] into numBinsSpeed equal bins, with the edge rule of ``grid.py``. A bin is
covered when at least minEpisodesPerCell episodes were recorded at a speed inside it. A test run is covered when its
belt speed falls in a covered bin. Speeds are in m/s in the data and in the specs, and in cm/s in the reports.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal

from rdflib import RDF, XSD, Graph, Literal, URIRef

from ...graph import CP, decimal_literal, index_literal
from ...grid import cell_edge, dec, lattice_index
from ...verifier import AxisCheck, AxisComparison, Finding, ReportTable, pct, rate


@dataclass
class Requirement:
    iri: URIRef
    belt: str
    low: Decimal
    high: Decimal
    bins: int
    min_episodes: int

    @property
    def valid(self) -> bool:
        return self.low < self.high and self.bins >= 1

    def bin_of(self, speed: Decimal) -> int:
        """The bin that holds ``speed``; below 0 or from ``bins`` up when it is outside the range."""
        return lattice_index(speed, self.low, self.high, self.bins)

    def inside(self, i: int) -> bool:
        return 0 <= i < self.bins

    def bounds(self, i: int) -> tuple[float, float]:
        return float(cell_edge(self.low, self.high, self.bins, i)), float(cell_edge(self.low, self.high, self.bins, i + 1))

    def cell_iri(self, i: int) -> URIRef:
        return URIRef(f"{self.iri}/cell/{i}")

    def range_text(self) -> str:
        return cm_s(float(self.low), float(self.high))


def cm_s(low: float, high: float) -> str:
    return f"{100 * low:.4g}..{100 * high:.4g} cm/s"


def requirements(graph: Graph, dataset: URIRef) -> list[Requirement]:
    found = []
    for axis in graph.objects(dataset, CP.hasGeneralizationAxis):
        for req in graph.objects(axis, CP.hasRequirement):
            if (req, RDF.type, CP.BeltSpeedRequirement) not in graph:
                continue
            values = [graph.value(req, p) for p in (CP.beltName, CP.speedMin, CP.speedMax, CP.numBinsSpeed, CP.minEpisodesPerCell)]
            if None not in values:  # the SHACL shape reports a missing value
                belt, low, high, bins, minimum = values
                found.append(Requirement(req, str(belt), dec(low), dec(high), int(bins), int(minimum)))
    return sorted(found, key=lambda r: r.belt)


def _speeds(graph: Graph, owner: URIRef) -> dict[str, Decimal]:
    """Belt name -> speed, for one episode or run."""
    return {str(graph.value(m, CP.name)): dec(graph.value(m, CP.beltSpeed)) for m in graph.objects(owner, CP.hasBeltMotion)}


def bin_counts(graph: Graph, dataset: URIRef, req: Requirement) -> list[int]:
    """Number of episodes in each bin."""
    counts: Counter = Counter()
    for episode in graph.objects(dataset, CP.hasEpisode):
        speed = _speeds(graph, episode).get(req.belt)
        if speed is not None:
            counts[req.bin_of(speed)] += 1
    return [counts[i] for i in range(req.bins)]


# ---- Dataset check -----------------------------------------------------------


@dataclass
class SpeedCoverage:
    req: Requirement
    counts: list[int]

    @property
    def covered(self) -> int:
        return sum(n >= self.req.min_episodes for n in self.counts)


@dataclass
class BeltSpeedCheck(AxisCheck):
    coverage: list[SpeedCoverage] = field(default_factory=list)

    def lines(self) -> list[str]:
        lines = []
        for c in self.coverage:
            lines.append(f"[{c.req.belt}] speed {c.req.range_text()}  covered {c.covered}/{c.req.bins} bins (>= {c.req.min_episodes} each)")
            lines.append("")
        return lines

    def tables(self) -> list[ReportTable]:
        rows = [
            [c.req.belt, c.req.range_text(), str(c.req.bins), f">= {c.req.min_episodes}", " ".join(map(str, c.counts)), f"{c.covered}/{c.req.bins}",
             "met" if c.covered == c.req.bins else "NOT met"]
            for c in self.coverage
        ]
        columns = ["Belt", "Speed", "Bins", "Episodes per bin", "Episodes found", "Bins covered", "Status"]
        return [ReportTable("Object Motion: belt speed coverage", columns, rows)] if rows else []


def check_belt_speed(graph: Graph, dataset: URIRef, axis: str) -> BeltSpeedCheck:
    """Episodes per bin, a Violation for every bin below the minimum, and the bins as derived nodes."""
    result = BeltSpeedCheck(axis)
    for req in requirements(graph, dataset):
        if not req.valid:
            continue  # the SHACL shape reports it
        counts = bin_counts(graph, dataset, req)
        result.coverage.append(SpeedCoverage(req, counts))
        for i, n in enumerate(counts):
            low, high = req.bounds(i)
            cell = req.cell_iri(i)
            for p, o in (
                (RDF.type, CP.BeltSpeedCell), (CP.ofRequirement, req.iri), (CP["index"], index_literal(i)),
                (CP.cellSpeedMin, decimal_literal(low)), (CP.cellSpeedMax, decimal_literal(high)), (CP.episodeCount, index_literal(n)),
            ):
                result.derived.add((cell, p, o))
            if n < req.min_episodes:
                message = f"'{req.belt}' speed {cm_s(low, high)} has {n} episode(s); needs at least {req.min_episodes}"
                result.findings.append(Finding("Violation", message, [str(cell)], axis))
    return result


# ---- Rollout comparison ------------------------------------------------------


@dataclass
class SpeedBinRuns:
    episodes: int
    covered: bool
    runs: int = 0
    successes: int = 0


@dataclass
class BeltComparison:
    req: Requirement
    counts: list[int]
    """Dataset episodes in each bin."""
    cells: dict[int, SpeedBinRuns] = field(default_factory=dict)
    """The bins that runs fell in, also outside the range."""

    def total(self, what: str, covered: bool) -> int:
        return sum(getattr(c, what) for c in self.cells.values() if c.covered == covered)

    @property
    def runs(self) -> int:
        return sum(c.runs for c in self.cells.values())


@dataclass
class BeltSpeedComparison(AxisComparison):
    belts: list[BeltComparison] = field(default_factory=list)

    def lines(self) -> list[str]:
        lines = []
        for b in self.belts:
            lines.append(f"[{b.req.belt}] speed {b.req.range_text()}, {b.req.bins} bins, >= {b.req.min_episodes} episodes each")
            lines.append(
                f"  covered: {b.total('runs', True)}/{b.runs} runs ({pct(b.total('runs', True), b.runs)})\n"
                f"  success: {rate(b.total('successes', True), b.total('runs', True))} covered vs "
                f"{rate(b.total('successes', False), b.total('runs', False))} not covered"
            )
            lines.append("")
        return lines

    def tables(self) -> list[ReportTable]:
        tables = []
        for b in self.belts:
            rows = []
            for i, c in sorted(b.cells.items()):
                rows.append([b.req.belt, cm_s(*b.req.bounds(i)), str(c.episodes), "seen" if c.covered else "unseen", rate(c.successes, c.runs)])
            rows.append(["all seen", "", "", "", rate(b.total("successes", True), b.total("runs", True))])
            rows.append(["all unseen", "", "", "", rate(b.total("successes", False), b.total("runs", False))])
            tables.append(ReportTable("Object Motion: rollout runs per belt speed", ["Belt", "Speed", "Episodes recorded", "Covered", "Success"], rows))
        return tables

    def hint_lines(self) -> list[str]:
        lines = []
        for b in self.belts:
            for i, c in sorted(b.cells.items(), key=lambda item: -(item[1].runs - item[1].successes)):
                if not c.covered:
                    where = cm_s(*b.req.bounds(i)) + ("" if b.req.inside(i) else ", outside the range of your spec")
                    lines.append(f"  {b.req.belt}: record more episodes at {where} (has {c.episodes}, needs {b.req.min_episodes}; {c.runs} run(s), {c.runs - c.successes} failed)")
        return ["Belt speed: where to record more episodes:", *lines, ""] if lines else []


def compare_belt_speed(graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef, axis: str) -> BeltSpeedComparison:
    result = BeltSpeedComparison(axis, {})
    reqs = [r for r in requirements(graph, dataset) if r.valid]
    if not reqs:
        result.errors.append("The spec has no valid belt speed requirement; nothing to compare")
        return result

    runs = []
    for run in graph.objects(rollout, CP.hasRun):
        status = str(graph.value(run, CP.status))
        if status in ("succeeded", "failed"):
            runs.append((int(graph.value(run, CP["index"])), run, status == "succeeded", _speeds(graph, run)))
    result.run_covered = {index: True for index, *_ in runs}

    for req in reqs:
        counts = bin_counts(graph, dataset, req)
        belt = BeltComparison(req, counts)
        for index, run, succeeded, speeds in sorted(runs, key=lambda r: r[0]):
            if req.belt not in speeds:
                continue  # the rollout shape reports it
            i = req.bin_of(speeds[req.belt])
            episodes = counts[i] if req.inside(i) else 0
            cell = belt.cells.setdefault(i, SpeedBinRuns(episodes, req.inside(i) and episodes >= req.min_episodes))
            cell.runs += 1
            cell.successes += succeeded
            if not cell.covered:
                result.run_covered[index] = False
            placement = URIRef(f"{comparison}/belt_speed/{index}/{req.belt}")
            result.derived.add((comparison, CP.hasPlacement, placement))
            for p, o in (
                (RDF.type, CP.BeltSpeedPlacement), (CP.ofRun, run), (CP.ofRequirement, req.iri),
                (CP.cellI, Literal(i, datatype=XSD.integer)), (CP.covered, Literal(cell.covered)),
            ):
                result.derived.add((placement, p, o))
            if req.inside(i):
                result.derived.add((placement, CP.inBeltSpeedCell, req.cell_iri(i)))
        result.belts.append(belt)
        missed = belt.total("runs", False)
        if missed:
            message = f"'{req.belt}': {missed} run(s) had a belt speed the dataset does not cover ({missed - belt.total('successes', False)} failed)"
            result.findings.append(Finding("Warning", message, [f"{req.belt}/bin/{i}" for i, c in sorted(belt.cells.items()) if not c.covered], axis))
    return result
