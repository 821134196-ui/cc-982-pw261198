"""A per-(group, ingress) multicast forwarding controller for a tiny topology.

Model
-----
Sites are vertices of a weighted graph.  Each *virtual group* has one
publisher site and any number of subscriber sites.  For every group the
controller keeps a forwarding table keyed by ``(group, node, ingress)``: an
entry says from which neighbour a frame arrives and on which neighbours it
must be forwarded.  This is the classic ``(S,G)`` source-tree entry with the
ingress port made explicit.  The table is a single source-rooted tree; a site
therefore appears with exactly one ingress key, which is the structural
reason a frame can never be delivered twice by the controller.

The active tree is the shortest-path tree from the publisher, pruned to the
nodes on the way to at least one subscriber.  "Reclaim only paths without
receivers" follows from the pruning: when a leaf leaves, its branch vanishes
from the parent entry, while a shared branch stays as long as another
subscriber is below it.  Recompute happens on join, leave, link up/down and
weight change.

Failover and the overlap window
-------------------------------
A topology change is committed atomically for *new* frames.  The superseded
table is kept as the group's ``stale`` table for ``overlap_frames`` publishes,
because the old forwarding state has not converged yet: for those frames the
old and the new tree genuinely coexist.  A frame is forwarded over exactly one
of the two tables -- the active one -- so two copies can never reach the same
leaf.  The delivery record also reports ``stale_extra``: the leaves the stale
tree *would* additionally have reached for that frame.  Those are the leaves a
naive dual-flood would have duplicated (or leaked to, if they are no longer
members).  Tests assert that ``stale_extra`` is non-empty during the window
(the coexistence is real, not vacuous) while ``copies`` still shows one copy
per leaf.

Delivery is checked against members actually reachable in the live graph at
publish time, not against what the forwarding table intended.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Set, Tuple

from .graph import Graph, Link, INF

# Ingress value for the publisher's own local traffic.
SOURCE_INGRESS = "<source>"

EntryKey = Tuple[str, str]  # (node, ingress)
Table = Dict[EntryKey, Tuple[str, ...]]


@dataclass
class GroupState:
    source: str
    counts: Dict[str, int] = field(default_factory=dict)
    table: Table = field(default_factory=dict)
    stale: Optional[Table] = None
    stale_left: int = 0
    seq: int = 0

    def members(self) -> Set[str]:
        return {site for site, count in self.counts.items() if count > 0}


@dataclass(frozen=True)
class Delivery:
    """What actually happened to one frame, identified by sequence number.

    ``copies`` counts raw copies on every node, relays included, so a host
    that also relays is still caught if it ever receives twice.  ``accepted``
    are the member sites that received -- the real recipients.  A frame is
    injected on exactly one table, so the controller cannot duplicate it by
    itself.

    During the overlap window the superseded tree is also walked for this
    same frame.  ``stale_dup_targets`` are recipients that the stale tree
    would have reached as well (a dual-flood would hand them two copies);
    ``stale_leak_targets`` are non-member end hosts it would have reached
    that the active tree does not (a leak that was suppressed).
    """

    group: str
    seq: int
    accepted: frozenset[str]
    copies: Mapping[str, int]
    unexpected: frozenset[str]          # non-member end hosts that got a copy
    expected: frozenset[str]            # reachable members for this frame
    stale_reached: frozenset[str] = frozenset()
    stale_dup_targets: frozenset[str] = frozenset()
    stale_leak_targets: frozenset[str] = frozenset()
    stale_frame: bool = False           # stale table was still in the window

    def double_delivered(self) -> frozenset[str]:
        return frozenset(site for site, n in self.copies.items() if n > 1)

    def would_have_duplicated(self) -> frozenset[str]:
        return self.stale_dup_targets

    def would_have_leaked(self) -> frozenset[str]:
        return self.stale_leak_targets

    def ok(self) -> bool:
        return (
            not self.double_delivered()
            and not self.unexpected
            and self.accepted == self.expected
        )

    def describe(self) -> str:
        tail = f" stale_reached={sorted(self.stale_reached)}" if self.stale_frame else ""
        return (
            f"[{self.group}#{self.seq}] accepted={sorted(self.accepted)} "
            f"expected={sorted(self.expected)} copies={dict(self.copies)} "
            f"unexpected={sorted(self.unexpected)}{tail}"
        )


@dataclass(frozen=True)
class Overlap:
    """A recorded old/new tree coexistence for one group."""

    group: str
    at_seq: int                       # sequence number current when it happened
    old_members: frozenset[str]
    new_members: frozenset[str]

    @property
    def shared(self) -> frozenset[str]:
        return self.old_members & self.new_members

    @property
    def only_old(self) -> frozenset[str]:
        return self.old_members - self.new_members

    @property
    def only_new(self) -> frozenset[str]:
        return self.new_members - self.old_members


class Controller:
    """Forwarding state for several groups over one small topology."""

    def __init__(self, graph: Graph, overlap_frames: int = 2) -> None:
        self.graph = graph
        self.overlap_frames = overlap_frames
        self._groups: Dict[str, GroupState] = {}
        self._overlaps: List[Overlap] = []
        self.history: List[str] = []

    # ------------------------------------------------------------------
    # configuration
    # ------------------------------------------------------------------
    def add_group(self, name: str, source: str) -> None:
        if name in self._groups:
            raise KeyError(f"duplicate group {name}")
        if source not in self.graph.nodes:
            raise KeyError(f"unknown publisher {source}")
        self._groups[name] = GroupState(source=source)

    def groups(self) -> Tuple[str, ...]:
        return tuple(sorted(self._groups))

    def source(self, group: str) -> str:
        return self._state(group).source

    def transmitters(self) -> Set[str]:
        return {state.source for state in self._groups.values()}

    def receiver_leaves(self) -> frozenset[str]:
        """Structural leaf sites that are not publishers: true end hosts.

        A copy here can only come from the tree actually reaching it, and a
        non-member leaf is never kept by the pruning, so such a copy is a
        genuine leak.
        """
        leaves = {n for n in self.graph.nodes if self.graph.degree(n) == 1}
        return frozenset(leaves - self.transmitters())

    def member_count(self, group: str, site: str) -> int:
        return self._state(group).counts.get(site, 0)

    def members(self, group: str) -> Set[str]:
        return self._state(group).members()

    def overlaps(self) -> List[Overlap]:
        return list(self._overlaps)

    def stale_table(self, group: str) -> Optional[Table]:
        state = self._state(group)
        return None if state.stale is None else dict(state.stale)

    def _state(self, group: str) -> GroupState:
        try:
            return self._groups[group]
        except KeyError:
            raise KeyError(f"unknown group {group}") from None

    # ------------------------------------------------------------------
    # membership
    # ------------------------------------------------------------------
    def join(self, group: str, site: str, times: int = 1) -> None:
        """Add a subscriber.  Repeated joins stack: each needs a leave.
        Forwarding is idempotent -- the branch appears once."""
        if site not in self.graph.nodes:
            raise KeyError(f"unknown site {site}")
        if times <= 0:
            raise ValueError("times must be positive")
        state = self._state(group)
        state.counts[site] = state.counts.get(site, 0) + times
        self._recompute(group, topology_change=False)
        self.history.append(f"join {group} {site} (count={state.counts[site]})")

    def leave(self, group: str, site: str, times: int = 1) -> int:
        """Remove a subscription; returns the remaining count.

        Leaving when not a member is a no-op: it cannot tear down a branch
        that another subscriber still needs.
        """
        if times <= 0:
            raise ValueError("times must be positive")
        state = self._state(group)
        remaining = state.counts.get(site, 0)
        if remaining == 0:
            self.history.append(f"leave {group} {site} (not a member)")
            return 0
        remaining = max(0, remaining - times)
        if remaining:
            state.counts[site] = remaining
        else:
            del state.counts[site]
        self._recompute(group, topology_change=False)
        self.history.append(f"leave {group} {site} (count={remaining})")
        return remaining

    # ------------------------------------------------------------------
    # topology changes
    # ------------------------------------------------------------------
    def link_down(self, a: str, b: str) -> None:
        self.graph.set_up(a, b, False)
        self.history.append(f"link down {a}-{b}")
        self._topology_changed()

    def link_up(self, a: str, b: str) -> None:
        self.graph.set_up(a, b, True)
        self.history.append(f"link up {a}-{b}")
        self._topology_changed()

    def set_weight(self, a: str, b: str, weight: int) -> None:
        self.graph.set_weight(a, b, weight)
        self.history.append(f"weight {a}-{b}={weight}")
        self._topology_changed()

    def _topology_changed(self) -> None:
        for group in sorted(self._groups):
            self._recompute(group, topology_change=True)

    def settle(self) -> None:
        """Close the overlap window immediately."""
        for state in self._groups.values():
            state.stale = None
            state.stale_left = 0

    # ------------------------------------------------------------------
    # forwarding table
    # ------------------------------------------------------------------
    def forwarding_table(self, group: str) -> Table:
        return dict(self._state(group).table)

    def entries(self) -> Dict[Tuple[str, str, str], Tuple[str, ...]]:
        out: Dict[Tuple[str, str, str], Tuple[str, ...]] = {}
        for group, state in sorted(self._groups.items()):
            for (node, ingress), egress in state.table.items():
                out[(group, node, ingress)] = egress
        return out

    def expected_members(self, group: str) -> frozenset[str]:
        state = self._state(group)
        reachable = self.graph.reachable_from(state.source)
        return frozenset(state.members() & reachable)

    def unreachable_members(self, group: str) -> frozenset[str]:
        state = self._state(group)
        reachable = self.graph.reachable_from(state.source)
        return frozenset(state.members() - reachable)

    # ------------------------------------------------------------------
    # publishing and delivery accounting
    # ------------------------------------------------------------------
    def publish(self, group: str) -> Delivery:
        """Send one frame on the active tree and record its real delivery.

        The frame uses exactly one table, so it cannot reach a leaf twice even
        while the old tree is still recorded as stale.  ``stale_extra`` says
        which leaves the old tree would have added, i.e. the duplicates the
        controller prevented.
        """
        state = self._state(group)
        state.seq += 1
        seq = state.seq

        active = state.table
        stale = state.stale if state.stale_left > 0 else None

        walked = self._walk(state.source, active)
        raw: Dict[str, int] = {}
        for node, _ingress in walked:
            raw[node] = raw.get(node, 0) + 1
        copies = dict(sorted(raw.items()))
        members = state.members()
        leaves = self.receiver_leaves()
        # Only members are recipients; passing through a relay is not
        # delivery, but a non-member end host that gets the frame is a leak.
        accepted = frozenset(s for s in copies if s in members)
        unexpected = frozenset(
            s for s in copies if s in leaves and s not in members
        )

        stale_reached = frozenset()
        stale_dup: frozenset[str] = frozenset()
        stale_leak: frozenset[str] = frozenset()
        if stale is not None:
            stale_nodes = frozenset(n for n, _i in self._walk(state.source, stale))
            stale_reached = stale_nodes
            # A recipient the stale tree also reaches would have got two
            # copies under a naive dual-flood.
            stale_dup = accepted & stale_nodes
            # A non-member end host the stale tree reaches but the active one
            # does not is a leak that was suppressed.
            stale_leak = (stale_nodes - set(copies)) & (leaves - members)

        delivery = Delivery(
            group=group,
            seq=seq,
            accepted=accepted,
            copies=copies,
            unexpected=unexpected,
            expected=self.expected_members(group),
            stale_reached=stale_reached,
            stale_dup_targets=stale_dup,
            stale_leak_targets=stale_leak,
            stale_frame=stale is not None,
        )
        self.history.append("deliver " + delivery.describe())

        if stale is not None:
            state.stale_left -= 1
            if state.stale_left == 0:
                state.stale = None
        return delivery

    def publish_verified(self, group: str) -> Delivery:
        delivery = self.publish(group)
        self.verify(delivery)
        return delivery

    def verify(self, delivery: Delivery) -> None:
        """Raise unless the frame's real delivery matches its contract."""
        if delivery.double_delivered():
            raise AssertionError(
                f"a site got two copies of {delivery.group}#{delivery.seq}: "
                f"{sorted(delivery.double_delivered())}"
            )
        if delivery.unexpected:
            raise AssertionError(
                f"non-member hosts received {delivery.group}#{delivery.seq}: "
                f"{sorted(delivery.unexpected)}"
            )
        if delivery.accepted != delivery.expected:
            raise AssertionError(
                f"delivery mismatch for {delivery.group}#{delivery.seq}: accepted "
                f"{sorted(delivery.accepted)} != expected {sorted(delivery.expected)}"
            )

    # ------------------------------------------------------------------
    # internal: recompute, keeping the superseded tree as the stale table
    # ------------------------------------------------------------------
    def _recompute(self, group: str, topology_change: bool) -> None:
        state = self._state(group)
        new = self._build_table(state)
        old = state.table

        if topology_change and old and new != old:
            old_members = self._members_reached(state, old)
            new_members = self._members_reached(state, new)
            state.stale = old
            state.stale_left = self.overlap_frames
            self._overlaps.append(
                Overlap(
                    group=group,
                    at_seq=state.seq,
                    old_members=frozenset(old_members),
                    new_members=frozenset(new_members),
                )
            )
            self.history.append(
                f"overlap {group} at seq {state.seq}: old {sorted(old_members)} "
                f"new {sorted(new_members)}"
            )
        state.table = new

    def _members_reached(self, state: GroupState, table: Table) -> Set[str]:
        members = state.members()
        return {n for n, _i in self._walk(state.source, table) if n in members}

    def _build_table(self, state: GroupState) -> Table:
        dist, parent = self.graph.dijkstra(state.source)
        reachable = {node for node, d in dist.items() if d < INF}
        members = state.members() & reachable

        children: Dict[str, List[str]] = {node: [] for node in self.graph.nodes}
        for node, par in parent.items():
            if par is not None:
                children[par].append(node)
        for node in children:
            children[node].sort()

        # A node stays iff it is a member or a child needs it.  Distance
        # strictly increases along parent links, hence descending distance is
        # a valid post-order.
        needed: Dict[str, bool] = {}
        for node in sorted(self.graph.nodes, key=lambda n: (-dist[n], n)):
            needed[node] = node in members or any(needed[c] for c in children[node])

        if not members or not needed.get(state.source, False):
            return {}

        table: Table = {
            (state.source, SOURCE_INGRESS): tuple(
                c for c in children[state.source] if needed[c]
            )
        }
        for node in self.graph.nodes:
            if node == state.source or not needed.get(node, False):
                continue
            par = parent[node]
            if par is None:
                continue
            table[(node, par)] = tuple(c for c in children[node] if needed[c])
        return table

    def _walk(self, source: str, table: Table) -> List[Tuple[str, str]]:
        """Walk a frame over ``table`` across the live links.

        ``(node, ingress)`` is visited at most once, which makes this a tree
        traversal rather than a flood.
        """
        if not table or (source, SOURCE_INGRESS) not in table:
            return []
        visited: List[Tuple[str, str]] = []
        stack: List[Tuple[str, str]] = [(source, SOURCE_INGRESS)]
        seen: Set[Tuple[str, str]] = set()
        while stack:
            node, ingress = stack.pop()
            if (node, ingress) in seen:
                continue
            seen.add((node, ingress))
            visited.append((node, ingress))
            egress = table.get((node, ingress))
            if egress is None:
                continue
            for nxt in reversed(egress):
                if self.graph.is_up(Link(node, nxt)):
                    stack.append((nxt, node))
        return visited

    # ------------------------------------------------------------------
    # structural invariants
    # ------------------------------------------------------------------
    def validate(self, group: str) -> None:
        """Check the table is a clean, connected, receiver-pruned tree."""
        state = self._state(group)
        table = state.table
        members = state.members()
        reachable = self.graph.reachable_from(state.source)
        expected = members & reachable

        if not expected:
            if table:
                raise AssertionError(f"{group}: table non-empty with no reachable members")
            return
        if (state.source, SOURCE_INGRESS) not in table:
            raise AssertionError(f"{group}: missing publisher ingress entry")

        ingress_of: Dict[str, str] = {}
        for (node, ingress) in table:
            if node in ingress_of:
                raise AssertionError(f"{group}: node {node} has >1 ingress entry")
            ingress_of[node] = ingress

        for (node, _ingress), egress in table.items():
            for nxt in egress:
                if nxt not in ingress_of:
                    raise AssertionError(f"{group}: {node}->{nxt} but {nxt} has no entry")
                if ingress_of[nxt] != node:
                    raise AssertionError(
                        f"{group}: {nxt} expects upstream {ingress_of[nxt]}, got {node}"
                    )

        reached = self._table_nodes(table, state.source, ingress_of)
        if reached != set(ingress_of):
            raise AssertionError(
                f"{group}: unreachable entries {sorted(set(ingress_of) - reached)}"
            )

        for (node, _ingress), egress in table.items():
            for nxt in egress:
                below = self._table_nodes(table, nxt, ingress_of)
                if not (below & members):
                    raise AssertionError(f"{group}: branch {node}->{nxt} has no receiver")

        if not expected <= set(ingress_of):
            raise AssertionError(
                f"{group}: members missing from tree {sorted(expected - set(ingress_of))}"
            )
        edges = sum(len(e) for e in table.values())
        if edges != len(table) - 1:
            raise AssertionError(
                f"{group}: {edges} egress edges for {len(table)} entries is not a tree"
            )

    def _table_nodes(
        self, table: Table, root: str, ingress_of: Optional[Dict[str, str]] = None
    ) -> Set[str]:
        if ingress_of is None:
            ingress_of = {}
            for (node, ingress) in table:
                ingress_of.setdefault(node, ingress)
        seen: Set[str] = set()
        stack = [root]
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            ingress = ingress_of.get(node)
            if ingress is None:
                continue
            stack.extend(table[(node, ingress)])
        return seen
