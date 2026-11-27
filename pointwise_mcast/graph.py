"""Weighted undirected graph with explicit link up/down state.

The graph is the physical topology.  The controller derives every forwarding
decision from it, so a link going down is enough to make the next recompute
route around the failure.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple

INF = 10**9


@dataclass(frozen=True, order=True)
class Link:
    """An undirected link; ``Link(x, y) == Link(y, x)``."""

    a: str
    b: str

    def __post_init__(self) -> None:
        if self.a > self.b:  # canonical orientation; swap via a temp
            lo, hi = self.b, self.a
            object.__setattr__(self, "a", lo)
            object.__setattr__(self, "b", hi)

    def other(self, end: str) -> str:
        if end == self.a:
            return self.b
        if end == self.b:
            return self.a
        raise ValueError(f"{end!r} is not an endpoint of {self}")

    def __str__(self) -> str:
        return f"{self.a}-{self.b}"


class Graph:
    """Small undirected graph with integer weights and up/down links."""

    def __init__(self, nodes: Iterable[str] = ()) -> None:
        self._adj: Dict[str, List[Link]] = {}
        self._links: Dict[Link, int] = {}
        self._up: Set[Link] = set()
        for node in nodes:
            self.add_node(node)

    # -- construction -----------------------------------------------------
    @property
    def nodes(self) -> Tuple[str, ...]:
        return tuple(sorted(self._adj))

    def add_node(self, node: str) -> None:
        self._adj.setdefault(node, [])

    def add_link(self, a: str, b: str, weight: int = 1) -> Link:
        if a == b:
            raise ValueError("self loop")
        self.add_node(a)
        self.add_node(b)
        link = Link(a, b)
        if link in self._links:
            raise KeyError(f"duplicate link {link}")
        self._links[link] = weight
        self._up.add(link)
        self._adj[a].append(link)
        self._adj[b].append(link)
        return link

    def set_up(self, a: str, b: str, up: bool) -> Link:
        link = Link(a, b)
        if link not in self._links:
            raise KeyError(f"unknown link {link}")
        if up:
            self._up.add(link)
        else:
            self._up.discard(link)
        return link

    def set_weight(self, a: str, b: str, weight: int) -> Link:
        if weight <= 0:
            raise ValueError("weight must be positive")
        link = Link(a, b)
        if link not in self._links:
            raise KeyError(f"unknown link {link}")
        self._links[link] = weight
        return link

    def links(self, up_only: bool = True) -> List[Link]:
        return sorted(self._up if up_only else self._links)

    def is_up(self, link: Link) -> bool:
        return link in self._up

    def weight(self, link: Link) -> int:
        return self._links[link]

    def neighbors(self, node: str, up_only: bool = True) -> List[str]:
        return sorted(
            link.other(node)
            for link in self._adj.get(node, [])
            if not up_only or link in self._up
        )

    def degree(self, node: str, up_only: bool = False) -> int:
        return sum(1 for link in self._adj.get(node, []) if not up_only or link in self._up)


    # -- search -----------------------------------------------------------
    def dijkstra(
        self, source: str, forbidden: Optional[Set[Link]] = None
    ) -> Tuple[Dict[str, int], Dict[str, Optional[str]]]:
        """Deterministic shortest-path tree rooted at ``source`` over live links.

        Links in ``forbidden`` are treated as absent.  Returns
        ``(distance, parent)``; unreachable nodes have ``INF`` / ``None``.
        """
        if source not in self._adj:
            raise KeyError(source)
        forbidden = forbidden or set()
        dist: Dict[str, int] = {n: INF for n in self._adj}
        parent: Dict[str, Optional[str]] = {n: None for n in self._adj}
        dist[source] = 0
        heap: List[Tuple[int, str]] = [(0, source)]
        done: Set[str] = set()

        while heap:
            d, node = heapq.heappop(heap)
            if node in done or d != dist[node]:
                continue
            done.add(node)
            for link in sorted(self._adj[node], key=str):
                if link not in self._up or link in forbidden:
                    continue
                nxt = link.other(node)
                nd = d + self._links[link]
                if nd < dist[nxt]:  # strict: first shortest discovery wins
                    dist[nxt] = nd
                    parent[nxt] = node
                    heapq.heappush(heap, (nd, nxt))
        return dist, parent

    def reachable_from(self, source: str) -> Set[str]:
        dist, _ = self.dijkstra(source)
        return {n for n, d in dist.items() if d < INF}
