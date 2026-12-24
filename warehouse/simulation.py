"""Simulation d'une journée : combien de robots faut-il ?

Des commandes arrivent au hasard et sont servies dans l'ordre d'arrivée. Pour
chacune, le KD-Tree choisit le robot libre le plus proche, puis A* donne le
coût du trajet robot -> article -> station. Une unité de temps correspond à
une unité de coût. Les robots ne se gênent pas : count_conflicts mesure ce que
cette simplification cache.
"""
from functools import lru_cache

from .kdtree import KDTree
from .pathfinding import astar


def make_orders(grid, count, gap, rng):
    """Commandes (instant, case), séparées de gap unités en moyenne."""
    cells, now, orders = grid.free_cells(), 0.0, []
    for _ in range(count):
        now += rng.expovariate(1 / gap)
        orders.append((now, rng.choice(cells)))
    return orders


def trip_cost(grid):
    """Coût A* entre deux cases, calculé une seule fois par paire."""
    return lru_cache(maxsize=None)(lambda a, b: astar(grid, a, b).cost)


def run_day(grid, robots, orders, cost):
    """Joue une journée. Renvoie (délai de chaque commande, taux d'occupation).

    Le délai va de l'arrivée de la commande à son dépôt à la station.
    Si tous les robots sont pris, la commande attend le premier libéré.
    """
    place, free_at = list(robots), [0.0] * len(robots)
    delays, work = [], 0
    for arrival, item in orders:
        now = max(arrival, min(free_at))
        busy = {i for i, t in enumerate(free_at) if t > now}
        i = KDTree(place).nearest(item, busy)
        station = min(grid.stations, key=lambda s: cost(item, s))
        duration = cost(place[i], item) + cost(item, station)
        free_at[i], place[i] = now + duration, station
        delays.append(free_at[i] - arrival)
        work += duration
    return delays, work / (len(robots) * max(free_at))


def _timeline(grid, path):
    """Case occupée à chaque instant (une case congestionnée dure 3)."""
    cells = [path[0]]
    for p in path[1:]:
        cells += [p] * grid.cost(p)
    return cells


def count_conflicts(grid, paths):
    """Deux robots sur la même case, ou qui échangent leurs cases."""
    lines, total = [_timeline(grid, p) for p in paths], 0
    for t in range(max(map(len, lines))):
        here = [x[t] for x in lines if t < len(x)]
        total += len(here) - len(set(here))
        moves = {(x[t], x[t + 1]) for x in lines
                 if t + 1 < len(x) and x[t] != x[t + 1]}
        total += sum((b, a) in moves for a, b in moves) // 2
    return total
