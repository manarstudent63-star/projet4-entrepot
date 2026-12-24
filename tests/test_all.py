"""Tests : python -m unittest discover -s tests -v"""
import os
import random
import sys
import tempfile
import unittest
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from warehouse import data
from warehouse.dynamic import (apply_operations, edit_distance,
                               edit_distance_two_rows, greedy_by_ratio,
                               knapsack, knapsack_1d)
from warehouse.greedy import (ffd, ffd_naive, nearest_neighbor_tour,
                              optimal_tour_cost, two_opt)
from warehouse.grid import Grid, GridError, generate
from warehouse.kdtree import KDTree, dispatch, dist2, linear_nearest
from warehouse.pathfinding import astar, bfs, dijkstra
from warehouse.simulation import count_conflicts, run_day, trip_cost


class TestGrid(unittest.TestCase):
    def test_invalid_maps(self):
        for rows in ([], [""], ["..", "."], [".X"]):
            with self.assertRaises(GridError):
                Grid(rows)

    def test_generator_is_connected(self):
        for size in (5, 20, 47, 100):
            g = generate(size, size, robots=3, seed=size)
            cells = g.free_cells()
            seen, stack = {cells[0]}, [cells[0]]
            while stack:
                for n in g.neighbors(stack.pop()):
                    if n not in seen:
                        seen.add(n)
                        stack.append(n)
            self.assertEqual(len(seen), len(cells))


class TestPaths(unittest.TestCase):
    def valid(self, g, path, a, b):
        self.assertEqual((path[0], path[-1]), (a, b))
        for p, q in zip(path, path[1:]):
            self.assertIn(q, list(g.neighbors(p)))

    def test_bfs_ignores_congestion(self):
        g = Grid(["...", ".C.", "..."])
        self.assertEqual(bfs(g, (1, 0), (1, 2)).steps, 2)
        self.assertEqual(astar(g, (1, 0), (1, 2)).cost, 4)
        g = Grid([".....", ".CCC."])       # détour plus long mais moins cher
        self.assertEqual((bfs(g, (1, 0), (1, 4)).steps,
                          bfs(g, (1, 0), (1, 4)).cost), (4, 10))
        self.assertEqual((astar(g, (1, 0), (1, 4)).steps,
                          astar(g, (1, 0), (1, 4)).cost), (6, 6))

    def test_random_grids(self):
        """A* = Dijkstra = Bellman-Ford sur des grilles aléatoires."""
        rng = random.Random(1)
        for _ in range(150):
            g = Grid(["".join(rng.choice("...CC#") for _ in range(9))
                      for _ in range(8)])
            cells = g.free_cells()
            a, b = rng.sample(cells, 2)
            dist = {a: 0}
            changed = True
            while changed:
                changed = False
                for p in cells:
                    for q in g.neighbors(p):
                        if p in dist and dist[p] + g.cost(q) < dist.get(q, 1e9):
                            dist[q], changed = dist[p] + g.cost(q), True
            d, s, w = dijkstra(g, a, b), astar(g, a, b), bfs(g, a, b)
            self.assertEqual(d.cost, dist.get(b))
            self.assertEqual(s.cost, dist.get(b))
            self.assertEqual(w.path is None, b not in dist)
            if d.path:
                for r in (d, s, w):
                    self.valid(g, r.path, a, b)
                self.assertLessEqual(w.steps, s.steps)
                self.assertGreaterEqual(w.cost, s.cost)
                self.assertLessEqual(s.expanded, d.expanded)

    def test_edge_cases(self):
        g = Grid([".#."])
        self.assertIsNone(astar(g, (0, 0), (0, 2)).path)
        self.assertEqual(astar(g, (0, 0), (0, 0)).cost, 0)
        for bad in ((0, 1), (0, 9), (-1, 0)):
            with self.assertRaises(GridError):
                bfs(g, (0, 0), bad)


class TestGreedy(unittest.TestCase):
    def test_tour(self):
        g = generate(20, 20, robots=1, seed=3)
        items = random.Random(0).sample(g.free_cells(), 5)
        start, station = g.robots[0], g.stations[0]
        order, path, cost = nearest_neighbor_tour(g, start, items, station)
        self.assertEqual(sorted(order), sorted(items))
        self.assertEqual(g.path_cost(path), cost)
        self.assertEqual(path[-1], station)
        self.assertGreaterEqual(cost, optimal_tour_cost(g, start, items, station))
        for seed in range(30):      # 2-opt : entre l'optimum et le glouton
            g = generate(20, 20, robots=1, seed=seed)
            items = random.Random(seed).sample(g.free_cells(), 6)
            args = (g, g.robots[0], items, g.stations[0])
            order, path, better = two_opt(*args)
            self.assertEqual(sorted(order), sorted(items))
            self.assertEqual(g.path_cost(path), better)
            self.assertLessEqual(better, nearest_neighbor_tour(*args)[2])
            self.assertGreaterEqual(better, optimal_tour_cost(*args))

    def test_nearest_neighbor_counterexample(self):
        """Le plus proche voisin n'est pas toujours optimal."""
        g = Grid(["S........."])
        start, items = (0, 3), [(0, 5), (0, 2), (0, 9)]
        _, _, cost = nearest_neighbor_tour(g, start, items, (0, 0))
        self.assertEqual(cost, 1 + 3 + 4 + 9)
        self.assertEqual(optimal_tour_cost(g, start, items, (0, 0)), 6 + 9)
        self.assertEqual(two_opt(g, start, items, (0, 0))[2], 6 + 9)

    def test_ffd(self):
        rng = random.Random(2)
        for _ in range(200):
            cap = rng.randint(1, 40)
            items = [(i, rng.randint(1, 45)) for i in range(rng.randint(0, 40))]
            bins, rejected = ffd(items, cap)
            self.assertEqual((bins, rejected), ffd_naive(items, cap))
            self.assertTrue(all(sum(w for _, w in b) <= cap for b in bins))
            self.assertEqual(sorted(x for b in [*bins, rejected] for x in b), items)

    def test_ffd_counterexample(self):
        """FFD utilise 3 cartons alors que 2 suffisent (4+2+2 et 3+3+2)."""
        items = list(enumerate([4, 3, 3, 2, 2, 2]))
        self.assertEqual(len(ffd(items, 8)[0]), 3)


class TestDynamic(unittest.TestCase):
    def test_knapsack_brute_force(self):
        rng = random.Random(3)
        for _ in range(100):
            n, cap = rng.randint(0, 9), rng.randint(0, 30)
            items = [(i, rng.randint(1, 15), rng.randint(0, 20)) for i in range(n)]
            best = max(sum(x[2] for x in sub) for k in range(n + 1)
                       for sub in combinations(items, k)
                       if sum(x[1] for x in sub) <= cap)
            value, chosen = knapsack(items, cap)
            self.assertEqual(value, best)
            self.assertEqual(knapsack_1d(items, cap), best)
            self.assertEqual(sum(x[2] for x in chosen), best)
            self.assertLessEqual(sum(x[1] for x in chosen), cap)

    def test_ratio_counterexample(self):
        items = [("A", 10, 60), ("B", 20, 100), ("C", 30, 120)]
        self.assertEqual(greedy_by_ratio(items, 50)[0], 160)
        self.assertEqual(knapsack(items, 50)[0], 220)

    def test_invalid(self):
        for items, cap in (([], -1), ([("A", 0, 1)], 5), ([("A", 1, -1)], 5)):
            with self.assertRaises(ValueError):
                knapsack(items, cap)

    def test_edit_distance(self):
        self.assertEqual(edit_distance("kitten", "sitting")[0], 3)
        self.assertEqual(edit_distance("", "abc")[0], 3)
        self.assertEqual(edit_distance("", ""), (0, []))
        rng = random.Random(4)

        def rec(a, b):
            if not a or not b:
                return len(a) + len(b)
            return min(rec(a[1:], b) + 1, rec(a, b[1:]) + 1,
                       rec(a[1:], b[1:]) + (a[0] != b[0]))
        for _ in range(150):
            a, b = ([rng.choice("ABC") for _ in range(rng.randint(0, 6))]
                    for _ in "ab")
            d, ops = edit_distance(a, b)
            self.assertEqual(d, rec(a, b))
            self.assertEqual(d, edit_distance_two_rows(a, b))
            self.assertEqual(d, sum(k != "GARDER" for k, _, _ in ops))
            self.assertEqual(apply_operations(ops), b)
            self.assertEqual([o for _, o, _ in ops if o is not None], a)


class TestKDTree(unittest.TestCase):
    def test_against_linear(self):
        rng = random.Random(5)
        for n in (1, 2, 3, 10, 500):
            for side in (4, 1000):          # côté 4 : beaucoup de doublons
                pts = [(rng.randrange(side), rng.randrange(side)) for _ in range(n)]
                tree = KDTree(pts)
                self.assertLessEqual(tree.height(), n.bit_length())
                busy = set(rng.sample(range(n), n // 3))
                for _ in range(100):
                    q = (rng.randrange(-5, side + 5), rng.randrange(-5, side + 5))
                    for b in ((), busy):
                        self.assertEqual(
                            dist2(pts[tree.nearest(q, b)], q),
                            dist2(pts[linear_nearest(pts, q, b)], q))

    def test_empty_and_dispatch(self):
        self.assertIsNone(KDTree([]).nearest((0, 0)))
        plan = dispatch([(0, 0), (5, 5)], [(0, 1), (0, 2), (9, 9)])
        self.assertEqual([i for _, i in plan], [0, 1, None])
        # simulation : 1 robot dans un couloir, délais calculés à la main
        g = Grid(["S........."])
        orders = [(0, (0, 3)), (1, (0, 2))]
        self.assertEqual(run_day(g, [(0, 0)], orders, trip_cost(g)),
                         ([6, 6 + 4 - 1], 1.0))
        self.assertEqual(run_day(g, [(0, 0)] * 2, orders, trip_cost(g))[0], [6, 4])
        ways = [[(0, 1), (0, 2)], [(0, 2), (0, 1)]]     # face à face
        self.assertEqual(count_conflicts(g, ways), 1)
        self.assertEqual(count_conflicts(g, ways[:1]), 0)

    def test_zones_are_balanced(self):
        pts = [(random.random(), random.random()) for _ in range(1000)]
        sizes = [s for _, s in KDTree(pts).zones(3)]
        self.assertEqual(len(sizes), 8)
        self.assertLessEqual(max(sizes) - min(sizes), 1)


class TestData(unittest.TestCase):
    def test_dataset_and_errors(self):
        with tempfile.TemporaryDirectory() as d:
            g = data.make_dataset(d, 20, 20, 4, 10, 5)
            self.assertEqual(Grid.load(os.path.join(d, "map.txt")).rows, g.rows)
            items = data.load_items(os.path.join(d, "items.csv"))
            self.assertEqual(len(items), 10)
            self.assertTrue(all(g.is_free(i[3]) for i in items))
            bad = os.path.join(d, "bad.csv")
            for text in ("", "sku,weight\n", "sku,weight,value,row,col\n",
                         "sku,weight,value,row,col\nA,x,1,1,1\n",
                         "sku,weight,value,row,col\nA,-2,1,1,1\n"):
                with open(bad, "w") as f:
                    f.write(text)
                with self.assertRaises(ValueError):
                    data.load_items(bad)


if __name__ == "__main__":
    unittest.main()
