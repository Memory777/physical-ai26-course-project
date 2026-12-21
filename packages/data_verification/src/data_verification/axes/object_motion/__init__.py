"""Object Motion axis, factor belt speed: were demos recorded at all the belt speeds the spec asks for?

Our own addition for the conveyor-pick task; it is not one of the three axes of the course. Built like the
Image Augmentations axis, with one range (speed) instead of two.

Files:
  ontology.ttl        ObjectMotionAxis, its requirement, the belt's motion, speed bins, run placements
  shapes.ttl          SHACL rules on the dataset (every episode has a belt speed, spec well-formed)
  rollout_shapes.ttl  SHACL rules on a rollout (every finished run has a belt speed)
  coverage.py         episodes per speed bin (verify) and run placements (compare)
"""

from __future__ import annotations

import math
from pathlib import Path

from rdflib import Graph, Literal, URIRef

from ...dataset import BELT_SPEED_KEY_PREFIX, BELT_SPEED_NAMES, read_first_frame_vectors
from ...graph import CP, add_belt_motion
from ...rollout_log import RolloutLog
from ...spec_template import number, todo_fields, value_type_errors
from ...verifier import AxisCheck, AxisComparison, Verifier
from .coverage import check_belt_speed, compare_belt_speed, requirements

_NUMBER_FIELDS = [CP.speedMin, CP.speedMax]
_WHOLE_FIELDS = [CP.numBinsSpeed, CP.minEpisodesPerCell]


class ObjectMotionVerifier(Verifier):
    name = "object_motion"
    axis_class = CP.ObjectMotionAxis
    package = __name__

    def recorded_names(self, graph: Graph, dataset: URIRef) -> list[str]:
        return sorted(str(n) for n in graph.objects(dataset, CP.recordedBelt))

    def ingest_dataset(self, root: Path, graph: Graph, dataset: URIRef) -> list[str]:
        errors = []
        for belt, episodes in sorted(read_first_frame_vectors(root, BELT_SPEED_KEY_PREFIX, len(BELT_SPEED_NAMES)).items()):
            graph.add((dataset, CP.recordedBelt, Literal(belt)))
            for index, (speed,) in sorted(episodes.items()):
                if math.isfinite(speed):
                    add_belt_motion(graph, URIRef(f"{dataset}/episode/{index}"), belt, speed)
                else:
                    errors.append(f"Episode {index}: non-finite speed for '{belt}'")
        return errors

    def ingest_rollout(self, log: RolloutLog, graph: Graph, rollout: URIRef) -> list[str]:
        for run in log.runs:
            for belt, speed in run.belt_speeds.items():
                add_belt_motion(graph, URIRef(f"{rollout}/run/{run.index}"), belt, speed)
        return []

    def spec_errors(self, spec: Graph) -> list[str]:
        if not any(spec.subjects(None, CP.ObjectMotionAxis)):
            return []

        def label(node):
            return spec.value(node, CP.beltName)

        todo = todo_fields(spec, label)
        if todo:
            return ["Spec still has TODO values: " + ", ".join(todo)]
        errors = value_type_errors(spec, _NUMBER_FIELDS, _WHOLE_FIELDS, label)
        if errors:
            return errors
        found = list(spec.subjects(None, CP.BeltSpeedRequirement))
        for req in found:
            low, high = (number(spec, req, field) for field in _NUMBER_FIELDS)
            if None not in (low, high) and not low < high:
                errors.append(f"{label(req) or req}: speedMin must be < speedMax, got {low:g}..{high:g}")
            for field in _WHOLE_FIELDS:
                value = number(spec, req, field)
                if value is not None and value < 1:
                    errors.append(f"{label(req) or req}: {field.split('#')[-1]} must be at least 1, got {value:g}")
        if not found:
            errors.append("Spec declares no cp:BeltSpeedRequirement; nothing to check")
        return sorted(errors)

    def dataset_errors(self, graph: Graph, dataset: URIRef) -> list[str]:
        missing = {r.belt for r in requirements(graph, dataset)} - set(self.recorded_names(graph, dataset))
        return [f"Dataset has no 'belt_speed.{name}' column, which the spec requires (record the conveyor-pick task)" for name in sorted(missing)]

    def check(self, graph: Graph, dataset: URIRef) -> AxisCheck:
        return check_belt_speed(graph, dataset, self.name)

    def compare(self, graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef) -> AxisComparison:
        return compare_belt_speed(graph, rollout, dataset, comparison, self.name)
