"""Local Lingua screening rules with original edge and character evidence."""

from __future__ import annotations

from collections import Counter, deque
from itertools import permutations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from inspect_subgraphs import GraphView


PURPOSE_ROLES = "FIXED_PURPOSE_ROLES"
SENTENCE_SUBJECT = "SENTENCE_CLOSE_AS_FACTUAL_SUBJECT"
COORDINATION = "COORDINATION_NESTED_SIBLING"
RELATIVE_ROLE = "RELATIVE_MARKER_MISSING_IN_ROLE"
SCREEN_CODES = {PURPOSE_ROLES, SENTENCE_SUBJECT, COORDINATION, RELATIVE_ROLE}
PURPOSE_MARKERS = {"in order to", "so as to"}
RELATIVE_MARKERS = {"who", "whom", "that", "which"}
RELATIVE_ROLES = {"nsubj": "pred.arg.1", "nsubjpass": "pred.arg.1", "dobj": "pred.arg.2"}


def token_span(token: dict) -> tuple[int, int]:
    return token["start"], token["end"]


class DependencyEvidence:
    """Align an optional saved spaCy/PTB parse and its alternatives to Lingua words."""

    def __init__(self, sample: dict, view: GraphView) -> None:
        self.status = "absent"
        self.parses: list[list[dict]] = []
        self.character_owners: dict[int, int] = {}
        selected = sample.get("dependency")
        alternatives = sample.get("dependency_candidates", [])
        if not selected and not alternatives:
            return
        if not isinstance(alternatives, list) or any(not isinstance(x, dict) for x in alternatives):
            self.status = "invalid_dependencies"
            return
        supplied = ([selected] if selected is not None else []) + [x.get("tokens") for x in alternatives]
        sentence = sample.get("sentence")
        if not isinstance(sentence, str) or not view.words or "".join(sentence.split()) != "".join("".join(view.words).split()):
            self.status = "unaligned_sentence"
            return
        if not all(self.valid_tokens(tokens, sentence) for tokens in supplied):
            self.status = "invalid_dependencies"
            return
        for tokens in supplied:
            if tokens not in self.parses:
                self.parses.append(tokens)
        positions = iter(i for i, char in enumerate(sentence) if not char.isspace())
        for index, word in enumerate(view.words):
            for char in word:
                if not char.isspace():
                    self.character_owners[next(positions)] = index
        self.status = "aligned"

    @staticmethod
    def valid_tokens(tokens: object, sentence: str) -> bool:
        if not isinstance(tokens, list) or not tokens:
            return False
        previous_end = 0
        has_root = False
        for index, token in enumerate(tokens):
            if not isinstance(token, dict):
                return False
            start, stop, head = (token.get(key) for key in ("start", "end", "head"))
            relation = token.get("dependency")
            if (type(start) is not int or type(stop) is not int or type(head) is not int
                    or not isinstance(relation, str) or not (0 <= head < len(tokens))
                    or token.get("index") != index or not (previous_end <= start < stop <= len(sentence))
                    or sentence[start:stop] != token.get("text") or sentence[previous_end:start].strip()
                    or (relation.lower() == "root") != (head == index)):
                return False
            previous_end = stop
            has_root |= head == index
        if not has_root or sentence[previous_end:].strip():
            return False
        resolved = {i for i, token in enumerate(tokens) if token["head"] == i}
        for index in range(len(tokens)):
            pending = set()
            while index not in resolved:
                if index in pending:
                    return False
                pending.add(index)
                index = tokens[index]["head"]
            resolved.update(pending)
        return True

    def word_ids(self, span: tuple[int, int]) -> set[int]:
        return {self.character_owners[i] for i in range(*span) if i in self.character_owners}

    def arcs_at(self, spans: set[tuple[int, int]]) -> list[dict]:
        evidence = []
        for index, tokens in enumerate(self.parses):
            arcs = []
            for token in tokens:
                if token_span(token) not in spans:
                    continue
                head = tokens[token["head"]]
                arcs.append({"index": token["index"], "text": token["text"], "span": token_span(token),
                             "dependency": token["dependency"], "head": head["index"],
                             "head_text": head["text"], "head_span": token_span(head)})
            evidence.append({"parse_index": index, "arcs": arcs})
        return evidence

    def matrix_spans(self) -> set[tuple[int, int]]:
        if not self.parses:
            return set()
        return set.intersection(*[{token_span(token) for token in tokens if token["dependency"].lower() == "root"}
                                  for tokens in self.parses])

    def relative_bindings(self) -> set[tuple[tuple[int, int], tuple[int, int], str]]:
        if not self.parses:
            return set()
        return set.intersection(*[
            {(token_span(token), token_span(head), RELATIVE_ROLES[token["dependency"]])
             for token in tokens
             if token["text"].lower() in RELATIVE_MARKERS and token["dependency"] in RELATIVE_ROLES
             for head in [tokens[token["head"]]] if head["dependency"] == "relcl"}
            for tokens in self.parses
        ])

    def factual_nodes(self, view: GraphView, span: tuple[int, int]) -> list[int]:
        words = self.word_ids(span)
        return [i for i, node in enumerate(view.nodes)
                if node["type"] == "FactualPredicator" and words and words <= view.own_ids[i]]


def terminal_closes(view: GraphView) -> set[int]:
    if not view.words or view.words[-1].strip() not in {".", "!", "?"}:
        return set()
    return {i for i, node in enumerate(view.nodes)
            if node["type"] == "PunctuationalConstant" and view.own_ids[i] == {len(view.words) - 1}
            and any(edge["label"] == "as:punctuation" for edge in view.outgoing[i])}


def path_edges(view: GraphView, source: int, target: int) -> list[dict]:
    """Return a short witness path in the unmodified graph."""
    queue = deque([source])
    previous = {source: None}
    while queue:
        node = queue.popleft()
        if node == target:
            path = []
            while previous[node] is not None:
                edge = previous[node]
                path.append(edge)
                node = edge["start"]
            return path[::-1]
        for edge in view.outgoing[node]:
            if edge["end"] not in previous:
                previous[edge["end"]] = edge
                queue.append(edge["end"])
    return []


def finding(view: GraphView, code: str, rule: str, node: int, nodes: set[int], edges: list[dict], **evidence) -> dict:
    unique_edges = {edge["index"]: edge for edge in edges}
    nodes = nodes | {end for edge in edges for end in (edge["start"], edge["end"])} | {node}
    return {"code": code, "severity": "review", "rule": rule, "node": node,
            "nodes": [view.node_view(i) for i in sorted(nodes)],
            "edges": [unique_edges[i] for i in sorted(unique_edges)], "evidence": evidence}


def local_rule_findings(sample: dict, view: GraphView, indexes: list[int], dependency: DependencyEvidence) -> list[dict]:
    results = []
    selected = set(indexes)
    final_wrappers = terminal_closes(view)
    matrix = sorted(dependency.matrix_spans())
    sentence = sample.get("sentence") or ""
    for index in indexes:
        node = view.nodes[index]
        outgoing = view.outgoing[index]
        own = sorted(view.own_ids[index])
        words = view.token_view(view.own_ids[index])["tokens"]
        anchor = " ".join(" ".join(word.split()) for word in words).strip().lower()
        if (node["type"] == "ModificationalFunctor" and anchor in PURPOSE_MARKERS and own
                and len(own) == own[-1] - own[0] + 1 and len(words) == len(own)):
            roles = Counter(edge["label"] for edge in outgoing)
            if roles["variable"] != 1 or roles["body"] != 1:
                results.append(finding(view, PURPOSE_ROLES, "Lingua §6.1.1; R-MOD-01", index, set(),
                                       [*view.incoming[index], *outgoing], anchor=anchor,
                                       role_counts={role: roles[role] for role in ("variable", "body")}))
        if node["type"] == "FactualPredicator" and matrix:
            for edge in outgoing:
                target = edge["end"]
                if edge["label"] != "pred.arg.1" or target not in final_wrappers:
                    continue
                target_words = view.desc_tokens(target)
                roots = [span for span in matrix if dependency.word_ids(span) and dependency.word_ids(span) <= target_words]
                if roots:
                    results.append(finding(view, SENTENCE_SUBJECT, "R-PRED-02; R-PUNCT-02", index, set(),
                                           [edge, *view.outgoing[target]],
                                           matrix_roots=[{"span": span, "text": sentence[slice(*span)]} for span in roots],
                                           agreed_dependency_parses=len(dependency.parses),
                                           dependency_arcs=dependency.arcs_at(set(roots))))
        if node["type"] == "ConjunctionalFunctor" and isinstance(node["spans"], list):
            children = [edge for edge in outgoing if edge["label"] == "func.arg"]
            for outer, nested in permutations(children, 2):
                if outer["end"] == nested["end"]:
                    continue
                path = path_edges(view, outer["end"], nested["end"])
                if path:
                    results.append(finding(view, COORDINATION, "Lingua §6.10", index, set(), [outer, nested, *path],
                                           direct_child_edge_ids=[outer["index"], nested["index"]],
                                           containing_child=outer["end"], nested_child=nested["end"],
                                           descendant_path_edge_ids=[edge["index"] for edge in path]))

    for marker, predicate, role in sorted(dependency.relative_bindings()):
        marker_words = dependency.word_ids(marker)
        if not marker_words:
            continue
        marker_nodes = {i for i, own in enumerate(view.own_ids) if own & marker_words}
        for node in dependency.factual_nodes(view, predicate):
            if node not in selected:
                continue
            role_edges = [edge for edge in view.outgoing[node] if edge["label"] == role]
            if not any(marker_words <= view.desc_tokens(edge["end"]) for edge in role_edges):
                context_edges = [*view.incoming[node], *(edge for i in marker_nodes for edge in view.incoming[i])]
                results.append(finding(view, RELATIVE_ROLE, "R-REF-01; R-PRED-02; Lingua §6.5", node,
                                       marker_nodes, role_edges + context_edges, expected_role=role,
                                       role_edge_ids=[edge["index"] for edge in role_edges],
                                       marker={"span": marker, "text": sentence[slice(*marker)],
                                               "word_ids": sorted(marker_words), "node_ids": sorted(marker_nodes)},
                                       predicate={"span": predicate, "text": sentence[slice(*predicate)]},
                                       agreed_dependency_parses=len(dependency.parses),
                                       dependency_arcs=dependency.arcs_at({marker, predicate})))
    return results
