# Apache-2.0; see LICENSE. Unmodified function from JingLiuchang/hnsw-merge
# 854e68eb8065b2fc70dbade3384030fcf5808476, py/centroid_2hopgraph.py.
from collections import deque
import numpy as np

def build_two_hop_graph(C: np.ndarray, R: int) -> np.ndarray:
    C = np.asarray(C, dtype=float)
    n = C.shape[0]
    assert C.shape == (n, n)
    assert np.allclose(C, C.T), "C must be symmetric"
    assert R >= 0 and isinstance(R, (int, np.integer)), "R must be a non-negative integer"

    # ---------- construct order ----------
    order_scores = []
    for i in range(n):
        d = np.delete(C[i], i)
        k = min(R, n - 1)
        if k == 0:
            score = 0.0
        else:
            score = np.partition(d, k - 1)[:k].mean()
        order_scores.append((score, i))
    order = [i for _, i in sorted(order_scores, key=lambda x: (x[0], x[1]))]

    # ---------- init ----------
    S = np.zeros_like(C)
    deg = np.zeros(n, dtype=int)
    E = 0

    # min distance matrix
    INF = 10**9
    dist = np.full((n, n), INF, dtype=int)
    for i in range(n):
        dist[i, i] = 0

    # adjacency list
    nbrs = [set() for _ in range(n)]

    def add_edge(u, v):
        nonlocal E
        if u == v or v in nbrs[u]:
            return False
        nbrs[u].add(v)
        nbrs[v].add(u)
        S[u, v] = S[v, u] = C[u, v]
        deg[u] += 1
        deg[v] += 1
        E += 1
        # incrementally update dist matrix
        bfs_update(u)
        bfs_update(v)
        return True

    def bfs_update(src):
        # using BFS to update dist[src,*]
        q = deque()

        visited = set()
        q.append(src)
        visited.add(src)
        dist[src, src] = 0
        while q:
            x = q.popleft()
            dx = dist[src, x]
            for y in nbrs[x]:
                if dist[src, y] > dx + 1:
                    dist[src, y] = dx + 1
                    dist[y, src] = dx + 1
                    if y not in visited:
                        visited.add(y)
                        q.append(y)

    target_edges = (n * R + 1) // 2  # target number of edges

    # ---------- main ----------
    for v in order:
        # early stop
        if E >= target_edges:
            break

        # any node at distance >= 3 from v
        far_nodes = [x for x in range(n) if x != v and dist[v, x] >= 3]
        far_nodes.sort(key=lambda x: C[v, x])

        for x in far_nodes:
            if E >= target_edges:
                break
            if v == x or x in nbrs[v]:
                continue

            v_cap = deg[v] < R
            x_cap = deg[x] < R

            if v_cap and x_cap:
                add_edge(v, x)
                continue

            # 1-hop relay
            candidate_edge_done = False
            if v_cap and not x_cap:
                candidates = [y for y in nbrs[x] if deg[y] < R and y != v and y not in nbrs[v]]
                if candidates:
                    y = min(candidates, key=lambda y: (dist[v, y], C[v, y], y))
                    add_edge(v, y)
                    candidate_edge_done = True

            # 1-hop relay (symmetric)
            if not candidate_edge_done and not v_cap and x_cap:
                candidates = [y for y in nbrs[v] if deg[y] < R and y != x and x not in nbrs[y]]
                if candidates:
                    y = min(candidates, key=lambda y: (dist[x, y], C[x, y], y))
                    add_edge(x, y)
                    candidate_edge_done = True

            if not candidate_edge_done:
                add_edge(v, x)

    np.fill_diagonal(S, 0.0)
    return S
