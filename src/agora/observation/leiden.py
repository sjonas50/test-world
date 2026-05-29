"""Faction detection via Leiden community detection.

FalkorDB only ships CDLP (label propagation), not Leiden (per the research
brief), so real Leiden runs in-process here over an igraph snapshot built from
the social edges. Watching communities form/merge/fracture is the clearest
signal that "a society" is happening versus N parallel monologues.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from agora.observation.graph_sync import SocialEdge


@dataclass
class CommunityAssignment:
    """The output of one Leiden run on a social-graph snapshot."""

    communities: dict[str, int]  # agent_id -> community index
    n_communities: int
    modularity: float


def run_leiden(edges: Iterable[SocialEdge]) -> CommunityAssignment:
    """Detect communities over the social graph using igraph + leidenalg."""
    import igraph as ig
    import leidenalg

    edge_list = list(edges)
    nodes = sorted({e.src for e in edge_list} | {e.dst for e in edge_list})
    if not nodes:
        return CommunityAssignment(communities={}, n_communities=0, modularity=0.0)

    index = {node: i for i, node in enumerate(nodes)}
    graph = ig.Graph(directed=False)
    graph.add_vertices(len(nodes))
    graph.add_edges([(index[e.src], index[e.dst]) for e in edge_list if e.src != e.dst])

    partition = leidenalg.find_partition(graph, leidenalg.ModularityVertexPartition, seed=0)
    communities = {nodes[v]: partition.membership[v] for v in range(len(nodes))}
    return CommunityAssignment(
        communities=communities,
        n_communities=len(set(partition.membership)),
        modularity=float(partition.modularity),
    )
