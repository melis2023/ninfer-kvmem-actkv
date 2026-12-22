"""Plan expert order from layer requests. Emit a permutation for pack --order."""

import argparse
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from .reader import Artifact
from .schema import ArtifactError


def banks(directory):
    layers = defaultdict(list)
    for name in directory.bindings:
        m = re.fullmatch(r"(.*/moe)/experts/(\d+)/gate", name)
        if m:
            layers[m[1]].append(int(m[2]))
    if not layers:
        raise ArtifactError("no per-expert MoE bindings")
    return {layer: sorted(ids) for layer, ids in layers.items()}


def plan(layers, records, strategy):
    """Use a deterministic greedy path. Count a pair at most once per request."""
    freq = defaultdict(Counter)
    edges = defaultdict(Counter)
    selected = 0
    for event in records:
        layer = event["layer"]
        ids = event["misses" if strategy == "misses" else "experts"]
        if layer not in layers or any(
            type(i) is not int or i not in layers[layer] for i in ids
        ):
            raise ArtifactError("trace refers to an unknown layer or expert")
        freq[layer].update(ids)
        selected += len(ids)
        if strategy != "popularity":
            edges[layer].update(combinations(sorted(set(ids)), 2))
    if not selected:
        raise ArtifactError("no matching expert requests")
    result = {}
    for layer, ids in layers.items():
        counts = freq[layer]
        weights = edges[layer]
        remaining = set(ids)
        path = []
        while remaining:

            def priority(i, weights=weights, path=path, counts=counts):
                score = weights[tuple(sorted((path[-1], i)))] if path else 0
                return score, counts[i], -i

            best = max(remaining, key=priority)
            path.append(best)
            remaining.remove(best)
        result[layer] = path
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact")
    parser.add_argument("trace", type=Path)
    parser.add_argument(
        "--strategy", choices=["popularity", "affinity", "misses"], required=True
    )
    parser.add_argument("--phase", choices=["prefill", "decode", "verify"])
    args = parser.parse_args()
    with (
        Artifact(args.artifact) as package,
        args.trace.open(encoding="utf-8") as events,
    ):

        def records():
            for line in events:
                event = json.loads(line)
                if event["artifact_id"] != package.artifact_id.hex():
                    raise ArtifactError("trace belongs to another package")
                if args.phase is None or event["phase"] == args.phase:
                    yield event

        print(json.dumps(plan(banks(package.directory), records(), args.strategy)))


if __name__ == "__main__":
    main()
