"""A real implementation of Pearl's backdoor criterion for a given causal
DAG, treatment, outcome, and candidate adjustment set -- not a lookup
table. Verified against the three canonical textbook DAGs (confounder,
mediator, collider) in tests.
"""


class DAG:
    def __init__(self, edges):
        """edges: list of (parent, child) tuples."""
        self.edges = list(edges)
        self.nodes = sorted({n for e in edges for n in e})
        self.children = {n: set() for n in self.nodes}
        self.parents = {n: set() for n in self.nodes}
        for a, b in edges:
            self.children[a].add(b)
            self.parents[b].add(a)

    def neighbors(self, n):
        return self.parents[n] | self.children[n]

    def is_collider_on_path(self, prev_node, node, next_node):
        """A node is a collider on a path if both adjacent path edges
        point INTO it."""
        into_from_prev = node in self.children[prev_node]
        into_from_next = node in self.children[next_node]
        return into_from_prev and into_from_next

    def descendants(self, n):
        seen, stack = set(), [n]
        while stack:
            cur = stack.pop()
            for c in self.children[cur]:
                if c not in seen:
                    seen.add(c)
                    stack.append(c)
        return seen

    def all_simple_paths(self, start, end):
        """All simple (no repeated node) undirected paths start..end,
        used as candidate backdoor paths."""
        paths = []

        def dfs(node, visited, path):
            if node == end:
                paths.append(list(path))
                return
            for nxt in self.neighbors(node):
                if nxt not in visited:
                    visited.add(nxt)
                    path.append(nxt)
                    dfs(nxt, visited, path)
                    path.pop()
                    visited.remove(nxt)

        dfs(start, {start}, [start])
        return paths

    def is_path_blocked(self, path, Z):
        """A path is blocked (d-separated) given conditioning set Z if
        ANY intermediate node either is a non-collider in Z, or is a
        collider that is NOT in Z and has no descendant in Z.
        """
        Z = set(Z)
        for i in range(1, len(path) - 1):
            prev_node, node, next_node = path[i - 1], path[i], path[i + 1]
            collider = self.is_collider_on_path(prev_node, node, next_node)
            if collider:
                opened = node in Z or bool(self.descendants(node) & Z)
                if not opened:
                    return True
            else:
                if node in Z:
                    return True
        return False

    def backdoor_paths(self, treatment, outcome):
        """Backdoor paths: simple paths from treatment to outcome whose
        first edge points INTO treatment (i.e. starts with an arrowhead
        at treatment), excluding the direct treatment->outcome edge.
        """
        candidates = self.all_simple_paths(treatment, outcome)
        backdoor = []
        for path in candidates:
            if len(path) < 2:
                continue
            first_step = path[1]
            starts_into_treatment = first_step in self.parents[treatment]
            if starts_into_treatment and path != [treatment, outcome]:
                backdoor.append(path)
        return backdoor

    def check_backdoor_criterion(self, treatment, outcome, adjustment_set):
        Z = set(adjustment_set)
        treat_descendants = self.descendants(treatment)
        violating_nodes = Z & treat_descendants
        if violating_nodes:
            return {
                "valid": False,
                "reason": f"adjustment set contains {sorted(violating_nodes)}, which is a "
                          f"descendant of the treatment '{treatment}' -- conditioning on it "
                          f"can introduce bias (e.g. collider/mediator bias), violating the "
                          f"backdoor criterion's first condition.",
                "blocked_paths": [], "unblocked_paths": [],
            }
        paths = self.backdoor_paths(treatment, outcome)
        blocked, unblocked = [], []
        for path in paths:
            (blocked if self.is_path_blocked(path, Z) else unblocked).append(path)
        valid = len(unblocked) == 0
        reason = (
            "no backdoor paths remain unblocked -- the adjustment set satisfies the backdoor criterion."
            if valid else
            f"{len(unblocked)} backdoor path(s) remain open: {unblocked}."
        )
        return {"valid": valid, "reason": reason, "blocked_paths": blocked, "unblocked_paths": unblocked}


CANONICAL_EXAMPLES = {
    "confounder": {
        "edges": [["Z", "T"], ["Z", "Y"], ["T", "Y"]],
        "treatment": "T", "outcome": "Y",
        "description": "Z confounds T and Y (classic confounder). Must adjust for Z.",
        "valid_adjustment": ["Z"], "invalid_adjustment": [],
    },
    "mediator": {
        "edges": [["T", "M"], ["M", "Y"], ["T", "Y"]],
        "treatment": "T", "outcome": "Y",
        "description": "M mediates T's effect on Y. No backdoor path exists; the empty set is valid, "
                        "but adjusting for M would block part of the real causal effect.",
        "valid_adjustment": [], "invalid_adjustment": ["M"],
    },
    "collider": {
        "edges": [["T", "C"], ["Y", "C"], ["T", "Y"]],
        "treatment": "T", "outcome": "Y",
        "description": "C is a collider (both T and Y point into it). The empty set is already valid; "
                        "adjusting for C would wrongly OPEN a path and bias the estimate.",
        "valid_adjustment": [], "invalid_adjustment": ["C"],
    },
}
