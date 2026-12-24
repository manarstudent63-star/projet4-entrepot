"""Étape 2 - Graphes : BFS, Dijkstra et A* sur la grille.

La grille est un graphe implicite : V = cases libres, E <= 4V.
"""
import heapq
from collections import deque, namedtuple

# path vaut None si l'arrivée est inaccessible.
Result = namedtuple("Result", "path cost steps expanded")


def _build(grid, parent, goal, expanded):
    """Remonte parent[] depuis l'arrivée pour reconstruire le chemin."""
    if goal not in parent:
        return Result(None, None, None, expanded)
    path, node = [], goal
    while node is not None:
        path.append(node)
        node = parent[node]
    path.reverse()
    return Result(path, grid.path_cost(path), len(path) - 1, expanded)


def bfs(grid, start, goal):
    """Chemin au nombre de PAS minimal (ignore la congestion). O(V + E)."""
    grid.check(start, "départ")
    grid.check(goal, "arrivée")
    parent, queue, expanded = {start: None}, deque([start]), 0
    while queue:
        node = queue.popleft()
        expanded += 1
        if node == goal:
            break
        for nxt in grid.neighbors(node):
            if nxt not in parent:
                parent[nxt] = node
                queue.append(nxt)
    return _build(grid, parent, goal, expanded)


def manhattan(p, q):
    return abs(p[0] - q[0]) + abs(p[1] - q[1])


def _best_first(grid, start, goal, h):
    """Boucle commune : Dijkstra si h = 0, A* sinon. O(E log V).

    Un noeud est « développé » quand il sort du tas pour la première fois.
    À f égal, le plus petit h passe en premier : A* évite ainsi d'explorer
    toutes les cases ex aequo.
    """
    grid.check(start, "départ")
    grid.check(goal, "arrivée")
    dist, parent, closed = {start: 0}, {start: None}, set()
    heap = [(h(start), h(start), start)]
    while heap:
        _, _, node = heapq.heappop(heap)
        if node in closed:                  # entrée périmée du tas
            continue
        closed.add(node)
        if node == goal:
            break
        for nxt in grid.neighbors(node):
            d = dist[node] + grid.cost(nxt)
            if d < dist.get(nxt, float("inf")):
                dist[nxt], parent[nxt] = d, node
                heapq.heappush(heap, (d + h(nxt), h(nxt), nxt))
    return _build(grid, parent, goal, len(closed))


def dijkstra(grid, start, goal):
    return _best_first(grid, start, goal, lambda p: 0)


def astar(grid, start, goal):
    """A* avec h = distance de Manhattan.

    h est admissible et cohérente car chaque pas coûte au moins 1 et ne
    réduit la distance de Manhattan que de 1 : le chemin trouvé est optimal.
    """
    return _best_first(grid, start, goal, lambda p: manhattan(p, goal))


ALGORITHMS = {"bfs": bfs, "dijkstra": dijkstra, "astar": astar}
