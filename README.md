# pointwise_mcast

A small controller that keeps multicast forwarding state as **(group, ingress)**
entries for a handful of sites, and verifies what each publish actually delivers.

## Model

* Sites are vertices of a weighted, undirected graph (`pointwise_mcast/graph.py`).
* A *virtual group* has one publisher site and any number of subscribers.
* Per group the controller holds a forwarding table keyed by
  `(group, node, ingress)`; each entry lists the egress neighbours. This is the
  familiar `(S,G)` source-tree entry with the ingress port made explicit.
* The active tree is the shortest-path tree from the publisher, **pruned to the
  nodes that lie on the way to at least one subscriber**.

Pruning is what produces the required reclaim behaviour:

| event | table effect |
|---|---|
| leaf joins | its branch (and any shared trunk) appears |
| leaf leaves (count hits 0) | only its branch disappears |
| leaf leaves but others share the branch | branch stays |
| link fails | tree reroutes; dead branches drop |
| publisher cannot reach any member | table becomes empty, memberships kept |

## Membership bookkeeping

* Joins stack per `(group, site)`; each join needs its own leave.
* Forwarding state is idempotent: joining twice builds one branch.
* A leave from a non-member, including a duplicate leave, is a no-op, so it can
* never tear down a branch another subscriber still needs.

## Failover and the overlap window

Topology changes (link down/up, weight change) commit atomically: the next frame
uses the new table. The superseded table is retained as the group's **stale**
table for `overlap_frames` publishes, because old forwarding state has not yet
converged. The two trees genuinely coexist during that window.

A frame is always injected on **exactly one** table, so the controller never
delivers two copies of a frame to the same site. What the stale table *would*
have reached is reported alongside each delivery:

* `stale_dup_targets` — recipients the stale tree also reaches; a naive
  dual-flood would hand these sites a duplicate.
* `stale_leak_targets` — non-member end hosts the stale tree reaches but the
  active tree does not; a suppressed leak.

Copies are counted on **every** node, relays included, so a site that both
relays and receives is still caught if it ever gets the frame twice.

## Verification

`Controller.publish_verified` / `verify()` compare real delivery against the
members reachable over the *live* graph at publish time, not against the
table's intention:

* every reachable member is accepted;
* no node holds two copies of one sequence;
* no non-member end host is leaked a copy.

`validate(group)` checks the table is a connected, single-upstream, receiver-
pruned tree (one entry per node, egress agreements, no orphan branches, no
cycles, `edges == entries - 1`).

## Run

```bash
python3 -m unittest discover -s tests -v   # 18 tests, incl. 120-step fuzz
python3 demo.py                            # narrated walkthrough
```

## Files

* `pointwise_mcast/graph.py` — graph, deterministic Dijkstra.
* `pointwise_mcast/controller.py` — table maintenance, failover, delivery proof.
* `tests/test_controller.py` — membership, failover, overlap, validation, fuzz.
* `demo.py` — end-to-end walkthrough.
