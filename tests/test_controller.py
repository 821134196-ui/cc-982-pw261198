"""Tests for the (group, ingress)-keyed multicast forwarding controller.

Run from the repo root with:  python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import random
import unittest

from pointwise_mcast import Controller, Graph


def build(nodes, edges):
    g = Graph(nodes)
    for edge in edges:
        if len(edge) == 3:
            g.add_link(edge[0], edge[1], edge[2])
        else:
            g.add_link(edge[0], edge[1])
    return g


def trunk_fork():
    """s -> a -> b, with hosts r1 off b and r2 off a."""
    return build(
        ["s", "a", "b", "r1", "r2"],
        [("s", "a"), ("a", "b"), ("b", "r1"), ("a", "r2")],
    )


def diamond():
    """Two disjoint s..r paths so one can fail over to the other."""
    return build(
        ["s", "a", "r", "b"],
        [("s", "a", 1), ("a", "r", 1), ("s", "b", 5), ("b", "r", 5)],
    )


def two_trees():
    """Primary tree reaches r1 and r2 via a; standby reaches both via c.

    s-a-r1+r2 has weight 3; s-c-{r1,r2} has weight 6, so a is primary.
    """
    return build(
        ["s", "a", "b", "c", "r1", "r2"],
        [
            ("s", "a", 1), ("a", "r1", 1), ("a", "b", 1), ("b", "r2", 1),
            ("s", "c", 3), ("c", "r1", 3), ("c", "r2", 3),
        ],
    )


class Harness:
    """Publishes, verifies, and tracks per-(seq, site) delivery uniqueness."""

    def __init__(self, testcase, controller):
        self.t = testcase
        self.c = controller
        self.seen: set[tuple[str, int, str]] = set()

    def publish(self, group):
        d = self.c.publish_verified(group)
        self.t.assertTrue(d.ok(), d.describe())
        self.t.assertEqual(d.double_delivered(), frozenset(), d.describe())
        for site in d.copies:
            key = (d.group, d.seq, site)
            self.t.assertNotIn(key, self.seen, "same frame reached a site twice")
            self.seen.add(key)
        return d


class MembershipTests(unittest.TestCase):
    def setUp(self):
        self.c = Controller(trunk_fork())
        self.c.add_group("G", "s")
        self.h = Harness(self, self.c)

    def test_join_builds_tree_and_delivers(self):
        self.c.join("G", "r1")
        self.c.join("G", "r2")
        self.c.validate("G")
        d = self.h.publish("G")
        self.assertEqual(d.accepted, frozenset({"r1", "r2"}))
        # copies includes relays; each node appears exactly once.
        self.assertEqual(d.copies, {"s": 1, "a": 1, "b": 1, "r1": 1, "r2": 1})
        self.assertEqual(d.double_delivered(), frozenset())
        self.assertFalse(d.stale_frame)

    def test_leave_reclaims_only_dead_branch(self):
        self.c.join("G", "r1")
        self.c.join("G", "r2")
        self.assertEqual(self.c.leave("G", "r2"), 0)
        self.c.validate("G")
        table = self.c.forwarding_table("G")
        # a->r2 is gone; a->b->r1 must remain.
        self.assertEqual(table[("a", "s")], ("b",))
        self.assertEqual(table[("b", "a")], ("r1",))
        d = self.h.publish("G")
        self.assertEqual(d.accepted, frozenset({"r1"}))
        # Removing r1 too empties the table entirely.
        self.c.leave("G", "r1")
        self.assertEqual(self.c.forwarding_table("G"), {})
        self.c.validate("G")

    def test_shared_branch_survives_one_leave(self):
        self.c.join("G", "r1")
        self.c.join("G", "r2")
        self.c.leave("G", "r1")
        self.c.validate("G")
        table = self.c.forwarding_table("G")
        self.assertEqual(table[("s", "<source>")], ("a",))
        self.assertEqual(table[("a", "s")], ("r2",))
        d = self.h.publish("G")
        self.assertEqual(d.accepted, frozenset({"r2"}))

    def test_duplicate_join_needs_matching_leaves(self):
        self.c.join("G", "r1")
        self.c.join("G", "r1")
        self.assertEqual(self.c.member_count("G", "r1"), 2)
        self.assertEqual(self.c.leave("G", "r1"), 1)
        self.c.validate("G")
        d = self.h.publish("G")
        self.assertEqual(d.accepted, frozenset({"r1"}))
        self.assertEqual(self.c.leave("G", "r1"), 0)
        self.assertEqual(self.c.forwarding_table("G"), {})

    def test_leave_from_non_member_is_noop(self):
        self.c.join("G", "r1")
        self.c.leave("G", "r1")
        self.c.leave("G", "r1")  # duplicate leave
        self.c.validate("G")
        self.assertEqual(self.c.forwarding_table("G"), {})
        d = self.h.publish("G")
        self.assertEqual(d.accepted, frozenset())

    def test_membership_change_does_not_create_overlap(self):
        # Join/leave are authoritative; only topology changes drain a table.
        self.c.join("G", "r1")
        self.c.join("G", "r2")
        self.c.leave("G", "r1")
        self.assertIsNone(self.c.stale_table("G"))

    def test_multiple_groups_share_topology_not_state(self):
        c = Controller(trunk_fork())
        h = Harness(self, c)
        c.add_group("G1", "s")
        c.add_group("G2", "s")
        c.join("G1", "r1")
        c.join("G2", "r2")
        c.validate("G1")
        c.validate("G2")
        d1 = h.publish("G1")
        d2 = h.publish("G2")
        self.assertEqual(d1.accepted, frozenset({"r1"}))
        self.assertEqual(d2.accepted, frozenset({"r2"}))
        self.assertEqual(c.leave("G1", "r1"), 0)
        c.validate("G2")
        self.assertEqual(h.publish("G2").accepted, frozenset({"r2"}))
        self.assertEqual(h.publish("G1").accepted, frozenset())


class FailoverTests(unittest.TestCase):
    def test_primary_break_moves_to_standby(self):
        c = Controller(diamond())
        h = Harness(self, c)
        c.add_group("G", "s")
        c.join("G", "r")
        self.assertEqual(c.forwarding_table("G")[("s", "<source>")], ("a",))
        c.link_down("s", "a")
        c.validate("G")
        self.assertEqual(c.forwarding_table("G")[("s", "<source>")], ("b",))
        for _ in range(3):
            d = h.publish("G")
            self.assertEqual(d.accepted, frozenset({"r"}))

    def test_primary_comes_back_while_standby_still_up(self):
        c = Controller(diamond(), overlap_frames=2)
        h = Harness(self, c)
        c.add_group("G", "s")
        c.join("G", "r")
        c.link_down("s", "a")
        h.publish("G")
        c.link_up("s", "a")
        c.validate("G")
        self.assertEqual(c.forwarding_table("G")[("s", "<source>")], ("a",))
        d1 = h.publish("G")
        d2 = h.publish("G")
        self.assertEqual(d1.double_delivered(), frozenset())
        self.assertEqual(d2.double_delivered(), frozenset())
        self.assertTrue(d1.stale_frame)
        self.assertTrue(c.overlaps())
        self.assertEqual(c.overlaps()[-1].shared, frozenset({"r"}))
        # The stale tree also reaches r: a dual-flood would duplicate it.
        self.assertEqual(d1.would_have_duplicated(), frozenset({"r"}))
        h.publish("G")
        self.assertIsNone(c.stale_table("G"))

    def test_leaf_link_break_drops_that_member_only(self):
        c = Controller(trunk_fork(), overlap_frames=2)
        h = Harness(self, c)
        c.add_group("G", "s")
        c.join("G", "r1")
        c.join("G", "r2")
        c.link_down("a", "r2")
        c.validate("G")
        d = h.publish("G")
        self.assertEqual(d.accepted, frozenset({"r1"}))
        self.assertEqual(c.unreachable_members("G"), frozenset({"r2"}))
        # The stale table could still reach r2, but the live link is down, so
        # the frame must not appear there at all.
        self.assertNotIn("r2", d.copies)
        c.link_up("a", "r2")
        d = h.publish("G")
        self.assertEqual(d.accepted, frozenset({"r1", "r2"}))

    def test_all_receivers_lost_empties_table_but_keeps_members(self):
        c = Controller(diamond())
        h = Harness(self, c)
        c.add_group("G", "s")
        c.join("G", "r")
        c.link_down("s", "a")
        c.link_down("s", "b")
        c.validate("G")
        self.assertEqual(c.forwarding_table("G"), {})
        d = h.publish("G")
        self.assertEqual(d.accepted, frozenset())
        self.assertEqual(c.members("G"), {"r"})


class OverlapTests(unittest.TestCase):
    def test_overlap_window_would_duplicate_without_single_table(self):
        c = Controller(two_trees(), overlap_frames=2)
        h = Harness(self, c)
        c.add_group("G", "s")
        c.join("G", "r1")
        c.join("G", "r2")
        h.publish("G")
        # Make the c tree strictly shorter for both leaves, so the whole
        # primary moves from a to c.  Both trees still reach r1 and r2.
        for edge, w in [
            (("s", "a"), 2), (("a", "r1"), 2),
            (("a", "b"), 2), (("b", "r2"), 2),
            (("s", "c"), 1), (("c", "r1"), 1), (("c", "r2"), 1),
        ]:
            c.set_weight(*edge, w)
        c.validate("G")
        self.assertEqual(c.forwarding_table("G")[("s", "<source>")], ("c",))
        d = h.publish("G")
        self.assertTrue(d.stale_frame)
        self.assertEqual(d.accepted, frozenset({"r1", "r2"}))
        self.assertEqual(d.double_delivered(), frozenset())
        self.assertEqual(d.would_have_duplicated(), frozenset({"r1", "r2"}))
        self.assertEqual(c.overlaps()[-1].shared, frozenset({"r1", "r2"}))
        # Second overlap frame, then the window closes.
        d = h.publish("G")
        self.assertTrue(d.stale_frame)
        d = h.publish("G")
        self.assertFalse(d.stale_frame)
        self.assertIsNone(c.stale_table("G"))

    def test_stale_tree_leak_is_counted_but_not_delivered(self):
        # Record a stale tree while r1 and r2 are members, then drop r2's
        # membership.  The stale tree still points at both, but only the
        # active table delivers -- and that one is pruned to the live members.
        c = Controller(trunk_fork(), overlap_frames=2)
        h = Harness(self, c)
        c.add_group("G", "s")
        c.join("G", "r1")
        c.join("G", "r2")
        h.publish("G")
        c.link_down("a", "b")        # r1 unreachable; stale tree keeps it
        h.publish("G")               # opens the overlap window
        c.leave("G", "r2")           # now no reachable member at all
        c.validate("G")
        self.assertEqual(c.forwarding_table("G"), {})
        d = h.publish("G")
        self.assertEqual(d.accepted, frozenset())
        self.assertTrue(d.stale_frame)
        # The stale tree still points at r2; r1 sits behind the cut link a-b,
        # so even the stale walk over live links cannot reach it.
        self.assertEqual(d.would_have_leaked(), frozenset({"r2"}))
        self.assertEqual(d.would_have_duplicated(), frozenset())
        self.assertEqual(d.double_delivered(), frozenset())

    def test_stale_table_does_not_reach_unsubscribed_leaf(self):
        c = Controller(trunk_fork(), overlap_frames=2)
        h = Harness(self, c)
        c.add_group("G", "s")
        c.join("G", "r1")
        c.join("G", "r2")
        c.leave("G", "r1")
        d = h.publish("G")
        self.assertNotIn("r1", d.copies)


class ValidationTests(unittest.TestCase):
    def test_validate_rejects_orphan_branch(self):
        c = Controller(trunk_fork())
        c.add_group("G", "s")
        c.join("G", "r1")
        c.join("G", "r2")
        table = c._state("G").table
        table[("b", "a")] = ("r1", "ghost")
        with self.assertRaises(AssertionError):
            c.validate("G")

    def test_validate_accepts_empty_group(self):
        c = Controller(trunk_fork())
        c.add_group("G", "s")
        c.validate("G")
        self.assertEqual(c.forwarding_table("G"), {})

    def test_validate_rejects_cycle(self):
        c = Controller(diamond())
        c.add_group("G", "s")
        c.join("G", "r")
        table = c._state("G").table
        table[("r", "a")] = ("b",)
        with self.assertRaises(AssertionError):
            c.validate("G")


class RandomizedTests(unittest.TestCase):
    """Fuzz membership, topology and weights against the verifier."""

    def test_random_churn_keeps_delivery_sound(self):
        rng = random.Random(1234)
        nodes = ["s", "n1", "n2", "n3", "h1", "h2", "h3", "h4"]
        g = build(
            nodes,
            [
                ("s", "n1", 1), ("s", "n2", 3), ("n1", "n2", 2),
                ("n1", "n3", 1), ("n2", "n3", 1),
                ("n1", "h1", 1), ("n1", "h2", 1),
                ("n2", "h3", 1), ("n3", "h4", 1), ("n3", "h2", 4),
            ],
        )
        c = Controller(g, overlap_frames=2)
        h = Harness(self, c)
        c.add_group("A", "s")
        c.add_group("B", "s")
        groups = ["A", "B"]
        hosts = ["h1", "h2", "h3", "h4"]
        edges = [
            ("s", "n1"), ("s", "n2"), ("n1", "n2"), ("n1", "n3"),
            ("n2", "n3"), ("n1", "h1"), ("n1", "h2"), ("n2", "h3"),
            ("n3", "h4"), ("n3", "h2"),
        ]
        up = {e: True for e in edges}

        for step in range(120):
            action = rng.random()
            if action < 0.45:
                group = rng.choice(groups)
                host = rng.choice(hosts)
                if rng.random() < 0.55:
                    c.join(group, host, times=rng.choice([1, 1, 2]))
                else:
                    c.leave(group, host)
            elif action < 0.85:
                edge = rng.choice(edges)
                a, b = edge
                up[edge] = not up[edge]
                if up[edge]:
                    c.link_up(a, b)
                else:
                    c.link_down(a, b)
            else:
                edge = rng.choice(edges)
                c.set_weight(edge[0], edge[1], rng.randint(1, 6))

            for group in groups:
                c.validate(group)
                d = h.publish(group)
                self.assertNotIn(
                    d.double_delivered(), frozenset(),
                    f"step {step}: {d.describe()}",
                )
                # Every delivered member must be reachable in the live graph.
                self.assertTrue(d.accepted <= c.expected_members(group))

        # And the model still agrees with a from-scratch expectation.
        for group in groups:
            d = h.publish(group)
            self.assertEqual(d.accepted, c.expected_members(group), d.describe())


if __name__ == "__main__":
    unittest.main()
