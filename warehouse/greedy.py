"""Étape 3 - Glouton : tournée de collecte et mise en cartons."""
from itertools import permutations

from .grid import GridError
from .pathfinding import astar


def _leg(grid, a, b):
    res = astar(grid, a, b)
    if res.path is None:
        raise GridError(f"aucun chemin entre {a} et {b}")
    return res


def nearest_neighbor_tour(grid, start, items, station):
    """À chaque étape, va à l'article le plus proche (distance A*).

    O(k²) calculs de distance. Renvoie (ordre des arrêts, chemin, coût) ;
    le chemin se termine à la station d'emballage.
    """
    remaining, order, path, total = list(items), [], [start], 0
    current = start
    while remaining:
        legs = [(_leg(grid, current, p), p) for p in remaining]
        best, target = min(legs, key=lambda x: (x[0].cost, x[1]))
        remaining.remove(target)
        order.append(target)
        path += best.path[1:]
        total += best.cost
        current = target
    back = _leg(grid, current, station)
    return order, path + back.path[1:], total + back.cost


def two_opt(grid, start, items, station):
    """Améliore la tournée du plus proche voisin par recherche locale.

    On inverse un morceau de la tournée et on garde l'inversion si le coût
    baisse, jusqu'à ce qu'aucune inversion n'aide. Un passage teste O(k²)
    morceaux et recalcule chaque coût en O(k). Le coût ne peut que baisser,
    mais l'optimum n'est pas garanti. Renvoie (ordre, chemin, coût).
    """
    order = nearest_neighbor_tour(grid, start, items, station)[0]
    points = [start, *order, station]
    legs = {(a, b): _leg(grid, a, b) for a in points for b in points}

    def cost(tour):
        return sum(legs[a, b].cost
                   for a, b in zip((start, *tour), (*tour, station)))

    best, improved = cost(order), True
    while improved:
        improved = False
        for i in range(len(order) - 1):
            for j in range(i + 2, len(order) + 1):
                tour = order[:i] + order[i:j][::-1] + order[j:]
                total = cost(tour)
                if total < best:
                    order, best, improved = tour, total, True
    path = [start]
    for a, b in zip((start, *order), (*order, station)):
        path += legs[a, b].path[1:]
    return order, path, best


def optimal_tour_cost(grid, start, items, station):
    """Coût optimal par force brute, O(k!). Réservé à k <= 8 (référence)."""
    if len(items) > 8:
        raise ValueError("force brute limitée à 8 articles")
    points = [start, *items, station]
    d = {(a, b): _leg(grid, a, b).cost for a in points for b in points}
    return min(sum(d[a, b] for a, b in zip((start, *p), (*p, station)))
               for p in permutations(items))


def _check_items(items, capacity):
    if capacity < 0:
        raise ValueError("la capacité doit être positive ou nulle")
    for name, weight in items:
        if weight <= 0:
            raise ValueError(f"poids invalide pour {name} : {weight}")


def ffd_naive(items, capacity):
    """First-Fit Decreasing direct, O(n x nombre de cartons).

    items : liste de (nom, poids). Renvoie (cartons, refusés) ; un article
    plus lourd que la capacité est refusé.
    """
    _check_items(items, capacity)
    bins, left, rejected = [], [], []
    for item in sorted(items, key=lambda x: -x[1]):
        if item[1] > capacity:
            rejected.append(item)
            continue
        for i, room in enumerate(left):
            if item[1] <= room:
                break
        else:
            i = len(bins)
            bins.append([])
            left.append(capacity)
        bins[i].append(item)
        left[i] -= item[1]
    return bins, rejected


def ffd(items, capacity):
    """First-Fit Decreasing en O(n log n) grâce à un arbre de maximums.

    La feuille i contient la place libre du carton i, chaque noeud interne
    le maximum de ses deux fils : on descend à gauche dès que c'est possible
    pour trouver le PREMIER carton assez grand. Même résultat que ffd_naive.
    """
    _check_items(items, capacity)
    ordered = sorted(items, key=lambda x: -x[1])
    rejected = [it for it in ordered if it[1] > capacity]
    ordered = [it for it in ordered if it[1] <= capacity]
    if not ordered:
        return [], rejected
    size = 1
    while size < len(ordered):
        size *= 2
    tree = [capacity] * (2 * size)
    bins = [[] for _ in ordered]
    for item in ordered:
        node = 1
        while node < size:
            node *= 2
            if tree[node] < item[1]:
                node += 1
        bins[node - size].append(item)
        tree[node] -= item[1]
        while node > 1:
            node //= 2
            tree[node] = max(tree[2 * node], tree[2 * node + 1])
    return [b for b in bins if b], rejected
