#!/usr/bin/env python3
"""Interface en ligne de commande du projet 4. Aide : python main.py -h"""
import argparse
import os
import sys

from warehouse import data
from warehouse.dynamic import (apply_operations, edit_distance, greedy_by_ratio,
                               knapsack, knapsack_1d)
from warehouse.greedy import (ffd, nearest_neighbor_tour, optimal_tour_cost,
                              two_opt)
from warehouse.grid import Grid
from warehouse.kdtree import dispatch, linear_nearest
from warehouse.pathfinding import ALGORITHMS, astar

HERE = os.path.dirname(os.path.abspath(__file__))
SMALL = os.path.join(HERE, "data", "small")


def position(text):
    try:
        r, c = text.split(",")
        return int(r), int(c)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} : format attendu ligne,colonne (ex. 3,12)") from None


def title(text):
    print(f"\n=== {text} ===")


def first_station(grid):
    if not grid.stations:
        raise ValueError("la carte ne contient aucune station 'S'")
    return grid.stations[0]


def default_start(grid, start):
    if start:
        return start
    if not grid.robots:
        raise ValueError("aucun robot 'R' sur la carte : précisez --start")
    return grid.robots[0]


def cmd_generate(a):
    data.make_dataset(a.out, a.height, a.width, a.robots, a.items, a.orders,
                      a.congestion, a.seed)
    print(f"Jeu de données {a.height} x {a.width} écrit dans {a.out}")


def cmd_route(a):
    grid = Grid.load(a.map)
    start = default_start(grid, a.start)
    goal = a.goal or first_station(grid)
    title(f"Itinéraire {start} -> {goal}")
    names = list(ALGORITHMS) if a.algo == "all" else [a.algo]
    results = {n: ALGORITHMS[n](grid, start, goal) for n in names}
    if results[names[0]].path is None:
        print("Aucun chemin : l'arrivée est inaccessible.")
        return
    print(f"{'algorithme':<12}{'pas':>6}{'coût':>7}{'noeuds développés':>20}")
    for n, r in results.items():
        print(f"{n:<12}{r.steps:>6}{r.cost:>7}{r.expanded:>20}")
    shown = names[-1]
    print(f"\nChemin {shown} (D = départ, A = arrivée) :")
    print(grid.render(results[shown].path, {start: "D", goal: "A"}))
    if a.verbose:
        print("Cases :", " ".join(f"({r},{c})" for r, c in results[shown].path))


def cmd_pick(a):
    if a.k < 1:
        raise ValueError("-k doit être au moins 1")
    grid = Grid.load(a.map)
    start, station = default_start(grid, a.start), first_station(grid)
    items = data.load_items(a.items)[:a.k]
    names = {}
    for sku, _, _, p in items:
        grid.check(p, f"article {sku}")
        names.setdefault(p, []).append(sku)
    title(f"Tournée de collecte, {len(items)} articles (plus proche voisin)")
    order, path, cost = nearest_neighbor_tour(grid, start, list(names), station)
    print(f"Robot {start}")
    for i, p in enumerate(order, 1):
        print(f"  {i}. {', '.join(names[p])} en {p}")
    print(f"  -> station {station}\nCoût total : {cost}")
    better, _, total = two_opt(grid, start, list(names), station)
    if len(names) <= 8:
        best = optimal_tour_cost(grid, start, list(names), station)
        print(f"Coût optimal (force brute) : {best}, "
              f"écart {100 * (cost - best) / max(best, 1):.1f} %")
    print(f"Après 2-opt : {total}, ordre "
          + " > ".join("/".join(names[p]) for p in better))
    marks = {p: str(i % 10) for i, p in enumerate(order, 1)}
    print(grid.render(path, {**marks, start: "D", station: "A"}))


def cmd_cartons(a):
    items = [(s, w) for s, w, _, _ in data.load_items(a.items)]
    title(f"Mise en cartons FFD, capacité {a.capacity}")
    bins, rejected = ffd(items, a.capacity)
    for i, b in enumerate(bins, 1):
        load = sum(w for _, w in b)
        print(f"  Carton {i} ({load}/{a.capacity}) : "
              + ", ".join(f"{s}[{w}]" for s, w in b))
    total = sum(w for b in bins for _, w in b)
    bound = -(-total // a.capacity) if a.capacity else 0
    print(f"{len(bins)} cartons, borne inférieure {bound}")
    if rejected:
        print("Articles trop lourds :", ", ".join(s for s, _ in rejected))


def cmd_pack(a):
    items = [(s, w, v) for s, w, v, _ in data.load_items(a.items)]
    title(f"Carton express, capacité {a.capacity} (sac à dos 0/1)")
    best, chosen = knapsack(items, a.capacity)
    for s, w, v in chosen:
        print(f"  {s}  poids {w:>3}  valeur {v:>3}")
    print(f"Valeur optimale {best}, poids {sum(i[1] for i in chosen)}/{a.capacity}")
    print(f"Vérification par la version 1D : {knapsack_1d(items, a.capacity)}")
    greedy, _ = greedy_by_ratio(items, a.capacity)
    print(f"Glouton valeur/poids : {greedy}")


def cmd_shelf(a):
    for shelf, current, target in data.load_shelves(a.shelves):
        dist, ops = edit_distance(current, target)
        title(f"Étagère {shelf} : {dist} opération(s)")
        print("Actuel :", " ".join(current) or "(vide)")
        print("Cible  :", " ".join(target) or "(vide)")
        for kind, old, new in ops:
            detail = {"GARDER": old, "SUPPRIMER": old, "INSERER": new,
                      "REMPLACER": f"{old} -> {new}"}[kind]
            print(f"  {kind:<10} {detail}")
        ok = apply_operations(ops) == target
        print("Séquence rejouée :", "conforme à la cible" if ok else "ERREUR")


def cmd_dispatch(a):
    grid = Grid.load(a.map)
    orders = data.load_orders(a.orders)
    for name, p in orders:
        grid.check(p, f"commande {name}")
    title(f"Affectation de {len(orders)} commandes à {len(grid.robots)} robots")
    busy = set()
    for (name, _), (p, i) in zip(orders, dispatch(grid.robots, [p for _, p in orders])):
        if i is None:
            print(f"  {name} {p} : en attente, plus de robot libre")
            continue
        same = (linear_nearest(grid.robots, p, busy) == i)
        busy.add(i)
        route = astar(grid, grid.robots[i], p)
        trip = "inaccessible" if route.path is None else f"coût {route.cost}"
        print(f"  {name} {p} -> robot {i + 1} en {grid.robots[i]}, {trip}"
              f"{'' if same else '  (ex aequo avec le balayage linéaire)'}")


def cmd_simulate(a):
    from warehouse.benchmark import fleet_rows
    if min(a.robots) < 1 or a.days < 1:
        raise ValueError("il faut au moins un robot et une journée")
    title(f"Combien de robots ? {a.days} journées de 200 commandes")
    print(f"{'robots':>6}{'délai moyen':>13}{'occupation':>12}")
    for robots, delay, _, usage in fleet_rows(a.robots, a.days):
        print(f"{robots:>6}{delay:>13.0f}{usage:>10.0f} %  "
              + "#" * max(1, round(delay / 10)))


def cmd_bench(a):
    from warehouse.benchmark import run
    run(a.out, quick=a.quick, only=a.only)


def cmd_demo(_):
    """Enchaîne tous les modules sur le petit jeu de données."""
    for argv in (["route"], ["pick"], ["cartons"], ["pack"], ["shelf"],
                 ["dispatch"]):
        args = build_parser().parse_args(argv)
        args.func(args)


def build_parser():
    p = argparse.ArgumentParser(description="Entrepôt autonome : routage, "
                                "collecte, emballage et affectation de robots")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, func, text, **files):
        s = sub.add_parser(name, help=text)
        s.set_defaults(func=func)
        for opt, default in files.items():
            s.add_argument(f"--{opt}", default=os.path.join(SMALL, default))
        return s

    add("demo", cmd_demo, "tous les modules sur data/small")
    s = add("generate", cmd_generate, "créer un jeu de données")
    s.add_argument("--out", required=True)
    for opt, val in (("height", 40), ("width", 40), ("robots", 10),
                     ("items", 30), ("orders", 8), ("seed", 0)):
        s.add_argument(f"--{opt}", type=int, default=val)
    s.add_argument("--congestion", type=float, default=0.10)
    s = add("route", cmd_route, "BFS, Dijkstra et A*", map="map.txt")
    s.add_argument("--start", type=position, help="ligne,colonne")
    s.add_argument("--goal", type=position, help="ligne,colonne")
    s.add_argument("--algo", choices=[*ALGORITHMS, "all"], default="all")
    s.add_argument("--verbose", action="store_true", help="lister les cases")
    s = add("pick", cmd_pick, "tournée du plus proche voisin",
            map="map.txt", items="items.csv")
    s.add_argument("--start", type=position)
    s.add_argument("-k", type=int, default=6, help="nombre d'articles")
    s = add("cartons", cmd_cartons, "First-Fit Decreasing", items="items.csv")
    s.add_argument("--capacity", type=int, default=50)
    s = add("pack", cmd_pack, "sac à dos 0/1", items="items.csv")
    s.add_argument("--capacity", type=int, default=65)
    add("shelf", cmd_shelf, "distance d'édition", shelves="shelves.csv")
    add("dispatch", cmd_dispatch, "KD-Tree : robot le plus proche",
        map="map.txt", orders="orders.csv")
    s = add("simulate", cmd_simulate, "journée d'entrepôt : taille de la flotte")
    s.add_argument("--robots", type=int, nargs="+", default=[5, 6, 8, 10, 15, 20])
    s.add_argument("--days", type=int, default=10)
    s = add("bench", cmd_bench, "mesures et courbes")
    s.add_argument("--quick", action="store_true", help="version réduite")
    s.add_argument("--only", nargs="+", metavar="MESURE",
                   help="mesures choisies, par ex. deux_opt memoire_kdtree")
    s.add_argument("--out", default=os.path.join(HERE, "results"))
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    try:
        args.func(args)
    except (ValueError, OSError) as e:
        sys.exit(f"Erreur : {e}")
