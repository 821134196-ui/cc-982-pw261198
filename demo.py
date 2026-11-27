"""Walkthrough: groups, churn, duplicate joins, overlap, and failover.

Run with:  python3 -m demo
"""

from __future__ import annotations

from pointwise_mcast import Controller, Graph


def rule(title: str) -> None:
    print(f"\n=== {title} " + "=" * (62 - len(title)))


def show_table(controller: Controller, group: str) -> None:
    table = controller.forwarding_table(group)
    if not table:
        print(f"  {group}: <empty>")
        return
    print(f"  {group} forwarding table (node, ingress) -> egress:")
    for (node, ingress), egress in sorted(table.items()):
        egress_s = ", ".join(egress) if egress else "-"
        print(f"    ({node}, {ingress}) -> {egress_s}")


def show(controller: Controller, group: str) -> None:
    d = controller.publish_verified(group)
    print(f"  {d.describe()}")
    return d


def main() -> None:
    # s publishes.  Two trees: the short one goes s-a-{r1,r2}; the standby
    # goes s-c-{r1,r2}.  n1/n2 are pure relays without hosts.
    g = Graph()
    edges = [
        ("s", "a", 1), ("a", "r1", 1), ("a", "n1", 1), ("n1", "r2", 1),
        ("s", "c", 4), ("c", "r1", 4), ("c", "r2", 4),
    ]
    for a, b, w in edges:
        g.add_link(a, b, w)
    c = Controller(g, overlap_frames=2)
    c.add_group("G", "s")

    rule("Initial join: two subscribers build one tree")
    c.join("G", "r1")
    c.join("G", "r2")
    c.validate("G")
    show_table(c, "G")
    show(c, "G")

    rule("Duplicate join stacks; the branch is built once")
    c.join("G", "r2")          # second join, still one branch
    print(f"  r2 subscription count = {c.member_count('G', 'r2')}")
    c.validate("G")
    show(c, "G")

    rule("One leave only decrements; the branch stays")
    c.leave("G", "r2")         # count 2 -> 1
    print(f"  r2 subscription count = {c.member_count('G', 'r2')}")
    c.validate("G")
    show(c, "G")

    rule("Primary link breaks: same members, path moves to the standby")
    c.link_down("s", "a")
    c.validate("G")
    show_table(c, "G")
    show(c, "G")

    rule("Overlap window: old and new trees coexist for different frames")
    c.link_up("s", "a")        # bring the short tree back while c is up
    c.validate("G")
    first = show(c, "G")       # new frame on the new tree
    print(f"  stale tree reachable for the earlier frame: "
          f"{sorted(first.stale_reached)}")
    print(f"  would duplicate under dual-flood: "
          f"{sorted(first.would_have_duplicated())}")
    second = show(c, "G")      # second overlap frame
    third = show(c, "G")       # window closed
    assert not third.stale_frame
    print("  overlap window closed; a single tree is used again")

    rule("Leaf leaves: only its branch is reclaimed")
    c.leave("G", "r1")
    c.validate("G")
    show_table(c, "G")
    show(c, "G")

    rule("Second group shares the topology but not the forwarding state")
    c.add_group("H", "s")
    c.join("H", "r2")
    c.validate("H")
    show_table(c, "H")
    show(c, "H")
    c.validate("G")            # G unchanged by H's join
    show(c, "G")


if __name__ == "__main__":
    main()
