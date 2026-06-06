"""Graph-based duplicate group builder using networkx."""

from __future__ import annotations

import uuid

import networkx as nx

from dedup.models import VulnerabilityRecord


class GroupBuilder:
    """Builds duplicate groups from confirmed duplicate pairs.

    Each node is a record index; each edge means "these two are duplicates".
    Connected components become duplicate groups.  Within each group the
    record with the earliest timestamp is elected as the base record.
    """

    def build(
        self,
        records: list[VulnerabilityRecord],
        duplicate_edges: list[tuple[int, int]],
    ) -> dict[int, str | None]:
        """Return a mapping {record_index → duplicate_group_id | None}.

        Records that are unique (no edges) get *None*.
        """
        n = len(records)
        g = nx.Graph()
        g.add_nodes_from(range(n))
        g.add_edges_from(duplicate_edges)

        group_map: dict[int, str | None] = {i: None for i in range(n)}

        for component in nx.connected_components(g):
            if len(component) == 1:
                # Isolated node — not a duplicate
                continue
            group_id = str(uuid.uuid4())
            for idx in component:
                group_map[idx] = group_id

        return group_map

    def base_records(
        self,
        records: list[VulnerabilityRecord],
        group_map: dict[int, str | None],
    ) -> set[int]:
        """Return indices of the base (earliest) record per group."""
        # group_id → list of (timestamp, index)
        groups: dict[str, list[tuple]] = {}
        for idx, group_id in group_map.items():
            if group_id is None:
                continue
            groups.setdefault(group_id, []).append((records[idx].timestamp, idx))

        base_indices: set[int] = set()
        for entries in groups.values():
            entries.sort(key=lambda x: x[0])
            base_indices.add(entries[0][1])

        return base_indices
