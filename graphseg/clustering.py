from collections import deque
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union
from scipy.sparse import issparse, spmatrix


def _build_fast_lookup(
    similarity_matrix: Union[spmatrix, Dict[Tuple[int, int], float]]
) -> Tuple[Dict[Tuple[int, int], float], int]:
    """Converts a sparse matrix once into a fast O(1) dict lookup of upper-triangular entries."""
    if issparse(similarity_matrix):
        dim, dim2 = similarity_matrix.shape
        if dim != dim2:
            raise ValueError("similarity_matrix must be square")
        coo = similarity_matrix.tocoo()
        lookup: Dict[Tuple[int, int], float] = {}
        for r, c, v in zip(
            coo.row.tolist(), coo.col.tolist(), coo.data.tolist()
        ):
            if r < c:
                lookup[(r, c)] = v
            elif c < r:
                lookup[(c, r)] = v
        return lookup, dim

    dim = max((max(k) for k in similarity_matrix.keys()), default=-1) + 1
    return dict(similarity_matrix), dim


def average_cluster_similarity(
    first: Sequence[int],
    second: Sequence[int],
    sim_lookup: Dict[Tuple[int, int], float],
) -> float:
    total = 0.0
    for a in first:
        for b in second:
            key = (a, b) if a < b else (b, a)
            total += sim_lookup.get(key, 0.0)
    return total / (len(first) * len(second))


def similarity_node_cluster(
    node: int,
    cluster: Sequence[int],
    sim_lookup: Dict[Tuple[int, int], float],
) -> float:
    total = 0.0
    for n2 in cluster:
        key = (node, n2) if node < n2 else (n2, node)
        total += sim_lookup.get(key, 0.0)
    return total / len(cluster)


def _find_insert_pos(clusters: List[deque[int]], start_node: int) -> int:
    """Binary search for insertion index of a new cluster starting at `start_node`."""
    lo, hi = 0, len(clusters)
    while lo < hi:
        mid = (lo + hi) // 2
        if clusters[mid][0] < start_node:
            lo = mid + 1
        else:
            hi = mid
    return lo


def get_sequential_clusters(
    cliques_or_active_nodes: Union[Iterable[Sequence[int]], Set[int]],
    similarity_matrix: Union[spmatrix, Dict[Tuple[int, int], float]],
    minimum_cluster_size: int,
    threshold: Optional[float] = None,
) -> List[List[int]]:
    """
    Drop-in replacement for get_sequential_clusters.
    - Eliminates exponential memory explosion from clique enumeration.
    - Runs in O(N) time instead of O(N^2 * |cliques|).
    """
    sim_lookup, dim = _build_fast_lookup(similarity_matrix)
    if dim == 0:
        return []

    if isinstance(cliques_or_active_nodes, set):
        active_nodes = cliques_or_active_nodes
    else:
        active_nodes = set(range(dim))

    clusters: List[deque[int]] = []
    node_to_cluster_idx: List[int] = [-1] * dim
    thresh = threshold if threshold is not None else 0.0

    # Step 1: Merge consecutive connected sentences
    i = 0
    while i < dim - 1:
        if sim_lookup.get((i, i + 1), 0.0) > thresh:
            run: deque[int] = deque([i, i + 1])
            c_idx = len(clusters)
            node_to_cluster_idx[i] = c_idx
            node_to_cluster_idx[i + 1] = c_idx
            i += 2
            while i < dim and sim_lookup.get((i - 1, i), 0.0) > thresh:
                run.append(i)
                node_to_cluster_idx[i] = c_idx
                i += 1
            clusters.append(run)
        else:
            i += 1

    # Step 2: Merge singletons into neighboring clusters or pairs
    for node in range(dim):
        if node not in active_nodes or node_to_cluster_idx[node] != -1:
            continue

        prev_c_idx = node_to_cluster_idx[node - 1] if node > 0 else -1
        next_c_idx = node_to_cluster_idx[node + 1] if node < dim - 1 else -1

        if node == 0:
            similarity_prev = -1.0
        elif prev_c_idx != -1:
            similarity_prev = similarity_node_cluster(
                node, clusters[prev_c_idx], sim_lookup
            )
        else:
            similarity_prev = sim_lookup.get((node - 1, node), 0.0)

        if node == dim - 1:
            similarity_next = -1.0
        elif next_c_idx != -1:
            similarity_next = similarity_node_cluster(
                node, clusters[next_c_idx], sim_lookup
            )
        else:
            similarity_next = sim_lookup.get((node, node + 1), 0.0)

        previous = similarity_prev >= similarity_next

        if previous:
            if prev_c_idx != -1:
                clusters[prev_c_idx].append(node)
                node_to_cluster_idx[node] = prev_c_idx
            else:
                new_run = deque([node - 1, node])
                insert_pos = _find_insert_pos(clusters, node - 1)
                clusters.insert(insert_pos, new_run)
                for idx in range(insert_pos, len(clusters)):
                    for member in clusters[idx]:
                        node_to_cluster_idx[member] = idx
        else:
            if next_c_idx != -1:
                clusters[next_c_idx].appendleft(node)
                node_to_cluster_idx[node] = next_c_idx
            else:
                new_run = deque([node, node + 1])
                insert_pos = _find_insert_pos(clusters, node)
                clusters.insert(insert_pos, new_run)
                for idx in range(insert_pos, len(clusters)):
                    for member in clusters[idx]:
                        node_to_cluster_idx[member] = idx

    sequential_clusters: List[List[int]] = [list(c) for c in clusters]

    # Step 3: Merge small sequences (< minimum_cluster_size)
    merge_small_sequences(
        sequential_clusters, sim_lookup, minimum_cluster_size
    )
    return sequential_clusters


def merge_small_sequences(
    sequential_clusters: List[List[int]],
    sim_lookup: Dict[Tuple[int, int], float],
    minimum_cluster_size: int = 1,
) -> None:
    if minimum_cluster_size <= 1:
        return

    i = 0
    while i < len(sequential_clusters) and len(sequential_clusters) > 1:
        if len(sequential_clusters[i]) >= minimum_cluster_size:
            i += 1
            continue

        if i == 0:
            similarity_prev = -1.0
        else:
            similarity_prev = average_cluster_similarity(
                sequential_clusters[i - 1], sequential_clusters[i], sim_lookup
            )

        if i == len(sequential_clusters) - 1:
            similarity_next = -1.0
        else:
            similarity_next = average_cluster_similarity(
                sequential_clusters[i], sequential_clusters[i + 1], sim_lookup
            )

        if similarity_prev > similarity_next:
            sequential_clusters[i - 1].extend(sequential_clusters[i])
            del sequential_clusters[i]
            i = max(0, i - 1)
        else:
            sequential_clusters[i].extend(sequential_clusters[i + 1])
            del sequential_clusters[i + 1]
