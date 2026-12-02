#!/usr/bin/env python3
"""Expose Lingua SELF/DESC and screen local structure without changing the input."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
from unicodedata import category

from subgraph_rules import DependencyEvidence, local_rule_findings
from validate_graph import extract_graph, load_items, node_token_indexes, normalize_edge


LOCAL_ROLES = {"body", "variable", "func.arg", *(f"pred.arg.{i}" for i in range(1, 5))}


class GraphView:
    def __init__(self, sample: dict) -> None:
        words, self.nodes, raw_edges = extract_graph(sample)
        self.words = words or []
        self.input_has_words = words is not None
        self.use_spaced_display = not any(char.isspace() for word in self.words for char in word)
        self.own_ids = [set(node_token_indexes(node)) for node in self.nodes]
        self.edges = []
        self.outgoing = [[] for _ in self.nodes]
        self.incoming = [[] for _ in self.nodes]
        for index, raw in enumerate(raw_edges):
            edge = normalize_edge(raw)
            start, end = edge.get("start"), edge.get("end")
            if not all(type(node) is int and 0 <= node < len(self.nodes) for node in (start, end)):
                raise ValueError(f"edge {index} has an invalid endpoint")
            indexed = {"index": index, "start": start, "end": end, "label": edge["label"]}
            self.edges.append(indexed)
            self.outgoing[start].append(indexed)
            self.incoming[end].append(indexed)
        self._descendants: dict[int, set[int]] = {}

    def token_view(self, token_ids: set[int]) -> dict:
        ordered = sorted(token_ids)
        tokens = [self.words[i] for i in ordered if 0 <= i < len(self.words)]
        separator = " " if self.use_spaced_display else ""
        return {"token_ids": ordered, "tokens": tokens, "text": separator.join(tokens).strip()}

    def descendants(self, index: int) -> set[int]:
        if index not in self._descendants:
            seen: set[int] = set()
            todo = [index]
            while todo:
                node = todo.pop()
                if node in seen:
                    continue
                seen.add(node)
                todo.extend(edge["end"] for edge in self.outgoing[node])
            self._descendants[index] = seen
        return self._descendants[index]

    def desc_tokens(self, index: int) -> set[int]:
        return set().union(*(self.own_ids[node] for node in self.descendants(index)))

    def node_view(self, index: int) -> dict:
        desc = self.descendants(index)
        return {
            "index": index,
            "self": {"type": self.nodes[index]["type"], "spans": self.nodes[index]["spans"],
                     **self.token_view(self.own_ids[index])},
            "desc": {**self.token_view(self.desc_tokens(index)), "node_ids": sorted(desc),
                     "edge_ids": sorted(edge["index"] for node in desc for edge in self.outgoing[node])},
            "incoming": self.incoming[index],
            "outgoing": self.outgoing[index],
        }

    def findings(self, indexes: list[int]) -> list[dict]:
        results = []
        for index in indexes:
            node = self.nodes[index]
            own = self.own_ids[index]
            if self.input_has_words and own and all(0 <= i < len(self.words) for i in own):
                visible = [char for i in own for char in self.words[i] if not char.isspace()]
                if node["type"].endswith("Predicator") and visible and all(
                    category(char)[0] in {"P", "S"} for char in visible
                ):
                    results.append({"code": "PUNCTUATION_OR_SYMBOL_PREDICATOR", "severity": "error",
                                    "rule": "R-PRED-09", "node": index, "self": self.token_view(own)})

            direct_edges = [edge for edge in self.outgoing[index] if edge["label"] in LOCAL_ROLES]
            for left_edge, right_edge in combinations(direct_edges, 2):
                left = self.desc_tokens(left_edge["end"])
                right = self.desc_tokens(right_edge["end"])
                shared = left & right
                left_only, right_only = left - shared, right - shared
                if not left_only or not right_only:
                    continue
                if not (min(left_only) < min(right_only) < max(left_only) < max(right_only)
                        or min(right_only) < min(left_only) < max(right_only) < max(left_only)):
                    continue
                results.append({"code": "INTERLEAVED_SIBLING_DESC", "severity": "review", "node": index,
                                "left_edge": left_edge, "right_edge": right_edge,
                                "left_exclusive": self.token_view(left_only),
                                "right_exclusive": self.token_view(right_only),
                                "shared": self.token_view(shared)})
        return results


def inspect(line: int | None, sample: dict, indexes: list[int] | None, findings_only: bool) -> dict:
    view = GraphView(sample)
    selected = sorted(set(indexes)) if indexes is not None else list(range(len(view.nodes)))
    if any(index < 0 or index >= len(view.nodes) for index in selected):
        raise ValueError(f"node selection is outside 0–{len(view.nodes) - 1}")
    dependency = DependencyEvidence(sample, view)
    result = {"line_number": line, "task_id": sample.get("task_id"), "sentence": sample.get("sentence"),
              "root_nodes": [i for i, edges in enumerate(view.incoming) if not edges],
              "dependency_evidence_status": dependency.status,
              "findings": view.findings(selected) + local_rule_findings(sample, view, selected, dependency)}
    if not findings_only:
        # A selected node can refer to descendants and incoming sources outside the selection.
        result.update({"words": view.words, "graph_nodes": view.nodes, "graph_edges": view.edges,
                       "node_views": [view.node_view(i) for i in selected]})
    return result


def read_records(path: Path, selected_line: int | None):
    if path.suffix.lower() != ".jsonl":
        yield from ((line, sample) for line, sample in load_items(path)
                    if selected_line is None or selected_line == line)
        return
    with path.open(encoding="utf-8-sig") as stream:
        for line, text in enumerate(stream, 1):
            if selected_line is not None and line > selected_line:
                break
            if text.strip() and (selected_line is None or selected_line == line):
                try:
                    yield line, json.loads(text)
                except ValueError as exc:
                    raise ValueError(f"record {line}: {exc}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="a JSON graph, JSON array, or JSONL dataset")
    parser.add_argument("--line", type=int, help="one-based record number for JSONL or a JSON array")
    parser.add_argument("--node", type=int, action="append", help="inspect this zero-based node; repeat to select more")
    parser.add_argument("--findings-only", action="store_true", help="omit node views in batch screening")
    args = parser.parse_args()

    try:
        found = False
        for line, sample in read_records(args.input, args.line):
            found = True
            try:
                result = inspect(line, sample, args.node, args.findings_only)
            except (TypeError, KeyError, ValueError) as exc:
                parser.error(f"record {line or 1}: {exc}")
            print(json.dumps(result, ensure_ascii=False))
        if not found:
            parser.error("no matching graph records")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
