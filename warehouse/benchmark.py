"""Étape 6 - Mesures empiriques : un CSV et une courbe par expérience.

Les temps sont mesurés avec time.perf_counter, la mémoire (pic d'allocation
Python) avec tracemalloc dans une exécution séparée, car il ralentit le code.
"""
import csv
import gc
import math
import os
import random
import time
import tracemalloc
from statistics import mean, median

from .dynamic import (edit_distance, edit_distance_two_rows, greedy_by_ratio,
                      knapsack, knapsack_1d)
from .greedy import (ffd, ffd_naive, nearest_neighbor_tour, optimal_tour_cost,
                     two_opt)
from .grid import generate
from .kdtree import KDTree, linear_nearest
from .pathfinding import ALGORITHMS, astar, manhattan
from .simulation import count_conflicts, make_orders, run_day, trip_cost


def timed(func, *args, repeat=3):
    """Meilleur temps sur plusieurs essais, en millisecondes."""
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        func(*args)
        best = min(best, time.perf_counter() - t)
    return best * 1000


def peak_kb(func, *args):
    tracemalloc.start()
    func(*args)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak / 1024


def _compare_paths(grid, pairs):
    out = {}
    for name, algo in ALGORITHMS.items():
        res = [algo(grid, a, b) for a, b in pairs]
        out[name] = (mean(r.expanded for r in res), mean(r.cost for r in res),
                     mean(timed(algo, grid, a, b) for a, b in pairs))
    return out


def _far_pairs(grid, count, rng):
    cells, pairs = grid.free_cells(), []
    while len(pairs) < count:
        a, b = rng.sample(cells, 2)
        if manhattan(a, b) >= grid.height // 2:
            pairs.append((a, b))
    return pairs


def bench_paths(quick):
    rows = []
    for n in ([20, 40, 60] if quick else [20, 40, 60, 80, 100, 150, 200]):
        g = generate(n, n, robots=0, congestion=0.10, seed=n)
        r = _compare_paths(g, _far_pairs(g, 5 if quick else 30, random.Random(n)))
        rows.append([n, len(g.free_cells())]
                    + [r[a][k] for k in (0, 2, 1) for a in ALGORITHMS])
    return (["cote", "cases_libres"]
            + [f"{m}_{a}" for m in ("noeuds", "ms", "cout") for a in ALGORITHMS], rows)


def bench_congestion(quick):
    rows, n = [], 40 if quick else 100
    for c in (0.0, 0.1, 0.3, 0.6, 1.0):
        g = generate(n, n, robots=0, congestion=c, seed=1)
        r = _compare_paths(g, _far_pairs(g, 5 if quick else 30, random.Random(1)))
        rows.append([c, r["dijkstra"][0], r["astar"][0],
                     r["bfs"][1], r["astar"][1]])
    return ["congestion", "noeuds_dijkstra", "noeuds_astar",
            "cout_bfs", "cout_astar"], rows


def bench_edit(quick):
    rows, rng = [], random.Random(0)
    for n in ([100, 200, 400] if quick else [125, 250, 500, 1000, 2000]):
        a, b = ([rng.randrange(20) for _ in range(n)] for _ in "ab")
        rows.append([n, n * n, timed(edit_distance, a, b),
                     timed(edit_distance_two_rows, a, b),
                     peak_kb(edit_distance, a, b),
                     peak_kb(edit_distance_two_rows, a, b)])
    return ["longueur", "a_fois_b", "ms_2D", "ms_2lignes",
            "ko_2D", "ko_2lignes"], rows


def bench_knapsack(quick):
    rows, rng = [], random.Random(0)
    sizes = ([(50, 500), (100, 500), (100, 1000)] if quick else
             [(50, 1000), (100, 1000), (200, 1000), (400, 1000),
              (100, 2000), (100, 4000), (100, 8000)])
    for n, cap in sizes:
        items = [(i, rng.randint(1, 100), rng.randint(1, 100)) for i in range(n)]
        rows.append([n, cap, n * cap, timed(knapsack, items, cap),
                     timed(knapsack_1d, items, cap),
                     peak_kb(knapsack, items, cap),
                     peak_kb(knapsack_1d, items, cap)])
    return ["n", "W", "n_fois_W", "ms_2D", "ms_1D", "ko_2D", "ko_1D"], rows


def bench_carton(quick):
    """Un seul carton : premier carton FFD, glouton par ratio et DP exact."""
    rows, rng = [], random.Random(0)
    for n in (10, 20, 50, 100):
        loss_ffd, loss_ratio, optimal = [], [], 0
        trials = 20 if quick else 200
        for _ in range(trials):
            items = [(i, rng.randint(5, 40), rng.randint(5, 100)) for i in range(n)]
            best, _ = knapsack(items, 100)
            value = {i: v for i, _, v in items}
            first = ffd([(i, w) for i, w, _ in items], 100)[0][0]
            loss_ffd.append(100 * (1 - sum(value[i] for i, _ in first) / best))
            ratio = greedy_by_ratio(items, 100)[0]
            loss_ratio.append(100 * (1 - ratio / best))
            optimal += ratio == best
        rows.append([n, mean(loss_ffd), mean(loss_ratio), max(loss_ratio),
                     100 * optimal / trials])
    return ["n", "perte_ffd_pct", "perte_ratio_pct", "perte_ratio_max_pct",
            "ratio_optimal_pct"], rows


def bench_ffd(quick):
    rows, rng = [], random.Random(0)
    for n in ([100, 1000] if quick else [100, 300, 1000, 3000, 10000, 20000]):
        items = [(i, rng.randint(1, 70)) for i in range(n)]
        bins, _ = ffd(items, 100)
        rows.append([n, len(bins), math.ceil(sum(w for _, w in items) / 100),
                     timed(ffd_naive, items, 100, repeat=1 if n > 5000 else 3),
                     timed(ffd, items, 100)])
    return ["n", "cartons", "borne_inf", "ms_naif", "ms_arbre"], rows


def bench_tour(quick):
    rows, rng = [], random.Random(0)
    for k in (2, 3, 4, 5, 6, 7):
        gaps = []
        for t in range(5 if quick else 40):
            g = generate(30, 30, robots=1, congestion=0.10, seed=t)
            items = rng.sample(g.free_cells(), k)
            args = (g, g.robots[0], items, g.stations[0])
            gaps.append(100 * (nearest_neighbor_tour(*args)[2]
                               / optimal_tour_cost(*args) - 1))
        rows.append([k, mean(gaps), max(gaps),
                     100 * sum(x < 1e-9 for x in gaps) / len(gaps)])
    return ["k", "ecart_moyen_pct", "ecart_max_pct", "optimal_pct"], rows


def bench_two_opt(quick):
    """Mêmes tournées que bench_tour, avant et après 2-opt."""
    rows, rng = [], random.Random(0)
    for k in (2, 3, 4, 5, 6, 7):
        before, after = [], []
        for t in range(5 if quick else 40):
            g = generate(30, 30, robots=1, congestion=0.10, seed=t)
            items = rng.sample(g.free_cells(), k)
            args = (g, g.robots[0], items, g.stations[0])
            best = optimal_tour_cost(*args)
            before.append(100 * (nearest_neighbor_tour(*args)[2] / best - 1))
            after.append(100 * (two_opt(*args)[2] / best - 1))
        rows.append([k, mean(before), mean(after), max(after),
                     100 * sum(x < 1e-9 for x in after) / len(after)])
    return ["k", "ecart_glouton_pct", "ecart_2opt_pct", "max_2opt_pct",
            "optimal_2opt_pct"], rows


def bench_kd_memory(quick):
    """Construction du KD-Tree avec et sans ramasse-miettes de Python.

    Temps médian ; les deux cas alternent pour subir le même bruit.
    """
    rows, rng = [], random.Random(0)
    for n in ([1000, 10000] if quick else [10000, 30000, 100000]):
        pts = [(rng.random() * 1000, rng.random() * 1000) for _ in range(n)]
        times = {True: [], False: []}
        for _ in range(3 if quick else 9):
            for active in times:
                gc.collect()
                if not active:
                    gc.disable()
                try:
                    times[active].append(timed(KDTree, pts, repeat=1))
                finally:
                    gc.enable()
        on, off = median(times[True]), median(times[False])
        rows.append([n, on, off, 100 * (1 - off / on)])
    return ["R", "ms_normal", "ms_sans_gc", "gain_pct"], rows


def bench_kdtree(quick):
    rows, rng = [], random.Random(0)
    for n in ([100, 1000] if quick else
              [100, 300, 1000, 3000, 10000, 30000, 100000]):
        pts = [(rng.random() * 1000, rng.random() * 1000) for _ in range(n)]
        queries = [(rng.random() * 1000, rng.random() * 1000) for _ in range(5000)]
        tree = KDTree(pts)
        visited = []
        for q in queries:
            tree.nearest(q)
            visited.append(tree.visited)
        # 5 000 requêtes partout, sauf le balayage linéaire au-delà de 10 000
        few = queries if n <= 10000 and not quick else queries[:100]
        kd = timed(lambda: [tree.nearest(q) for q in queries]) / len(queries)
        lin = timed(lambda: [linear_nearest(pts, q) for q in few], repeat=1) / len(few)
        same = all(tree.nearest(q) == linear_nearest(pts, q) for q in few[:500])
        rows.append([n, timed(KDTree, pts), tree.height(), mean(visited),
                     kd * 1000, lin * 1000, lin / kd, int(same)])
    return ["R", "ms_construction", "hauteur", "noeuds_visites", "us_kdtree",
            "us_lineaire", "acceleration", "resultats_identiques"], rows


def bench_metric(quick):
    """Le robot le plus proche à vol d'oiseau l'est-il aussi par les allées ?"""
    rows = []
    for robots in (5, 20, 40):
        g = generate(40, 40, robots=robots, congestion=0.10, seed=robots)
        tree, extra, same = KDTree(g.robots), [], 0
        orders = random.Random(0).sample(g.free_cells(), 10 if quick else 100)
        for o in orders:
            cost = [astar(g, r, o).cost for r in g.robots]
            got = cost[tree.nearest(o)]
            same += got == min(cost)
            extra.append(got - min(cost))
        rows.append([robots, 100 * same / len(orders), mean(extra)])
    return ["robots", "meme_choix_pct", "surcout_moyen"], rows


def fleet_rows(fleets, days, count=200, gap=8):
    """Délai, occupation et trajet moyens, sur les mêmes journées."""
    grid = generate(40, 40, robots=0, congestion=0.10, seed=1)
    cost, rows = trip_cost(grid), []
    for robots in fleets:
        delays, usage, late = [], [], []
        for day in range(days):
            rng = random.Random(day)
            orders = make_orders(grid, count, gap, rng)
            start = rng.sample(grid.free_cells(), robots)
            delay, busy = run_day(grid, start, orders, cost)
            delays.append(mean(delay))
            late.append(sorted(delay)[int(0.95 * count)])
            usage.append(100 * busy)
        rows.append([robots, mean(delays), mean(late), mean(usage)])
    return rows


def bench_fleet(quick):
    return (["robots", "delai_moyen", "delai_95pct", "occupation_pct"],
            fleet_rows((3, 4, 5, 6, 8, 10, 15, 20), 2 if quick else 10))


def bench_conflicts(quick):
    """Trajets simultanés au hasard : combien de robots se gênent ?"""
    grid = generate(40, 40, robots=0, congestion=0.10, seed=1)
    rows, trials = [], 20 if quick else 200
    for robots in (2, 5, 10, 20):
        found = []
        for t in range(trials):
            ends = random.Random(t).sample(grid.free_cells(), 2 * robots)
            found.append(count_conflicts(grid, [
                astar(grid, a, b).path for a, b in zip(ends[::2], ends[1::2])]))
        rows.append([robots, mean(found),
                     100 * sum(x > 0 for x in found) / trials])
    return ["robots", "conflits_moyens", "essais_avec_conflit_pct"], rows


EXPERIMENTS = {
    "chemins": bench_paths, "congestion": bench_congestion,
    "edition": bench_edit, "sac_a_dos": bench_knapsack,
    "carton_unique": bench_carton, "ffd": bench_ffd, "tournee": bench_tour,
    "kdtree": bench_kdtree, "metrique": bench_metric,
    "deux_opt": bench_two_opt, "memoire_kdtree": bench_kd_memory,
    "flotte": bench_fleet, "conflits": bench_conflicts,
}


def run(folder, quick=False, only=None):
    unknown = set(only or ()) - set(EXPERIMENTS)
    if unknown:
        raise ValueError(f"mesure inconnue : {', '.join(sorted(unknown))} "
                         f"(choix : {', '.join(EXPERIMENTS)})")
    os.makedirs(folder, exist_ok=True)
    tables = {}
    for name, bench in EXPERIMENTS.items():
        if only and name not in only:
            continue
        header, rows = bench(quick)
        tables[name] = {h: [r[i] for r in rows] for i, h in enumerate(header)}
        with open(os.path.join(folder, name + ".csv"), "w", newline="") as f:
            csv.writer(f).writerows([header] + rows)
        print(f"\n--- {name} ---")
        width = max(12, *(len(h) + 2 for h in header))
        print("".join(h.rjust(width) for h in header))
        for r in rows:
            print("".join((f"{x:.2f}" if isinstance(x, float) else str(x))
                          .rjust(width) for x in r))
    if only:
        print(f"\nCSV écrits dans {folder}")
        return
    try:
        from .plots import draw
    except ImportError:
        print("\nmatplotlib absent : CSV écrits, courbes non tracées.")
        return
    draw(tables, folder)
    print(f"\nCSV et courbes écrits dans {folder}")
