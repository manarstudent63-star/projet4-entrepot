"""Lecture / écriture des fichiers CSV et génération de jeux de données."""
import csv
import os
import random

from .grid import generate


def _read(path, columns):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = set(columns) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} : colonnes manquantes {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path} : aucune donnée")
    return rows


def _int(row, column, path, line):
    try:
        return int(row[column])
    except (TypeError, ValueError):
        raise ValueError(f"{path}, ligne {line} : {column} doit être un "
                         f"entier, reçu {row[column]!r}") from None


def load_items(path):
    """items.csv -> [(sku, poids, valeur, (ligne, colonne))]."""
    out = []
    for n, r in enumerate(_read(path, ["sku", "weight", "value", "row", "col"]), 2):
        weight, value, row, col = (_int(r, c, path, n)
                                   for c in ("weight", "value", "row", "col"))
        if weight <= 0 or value < 0:
            raise ValueError(f"{path}, ligne {n} : poids > 0 et valeur >= 0 requis")
        out.append((r["sku"], weight, value, (row, col)))
    return out


def load_orders(path):
    """orders.csv -> [(identifiant, (ligne, colonne))]."""
    return [(r["order_id"], (_int(r, "row", path, n), _int(r, "col", path, n)))
            for n, r in enumerate(_read(path, ["order_id", "row", "col"]), 2)]


def load_shelves(path):
    """shelves.csv -> [(étagère, SKU actuels, SKU cibles)]."""
    return [(r["shelf_id"], (r["current"] or "").split(), (r["target"] or "").split())
            for r in _read(path, ["shelf_id", "current", "target"])]


def _write(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def make_dataset(folder, height, width, robots, items, orders,
                 congestion=0.10, seed=0):
    """Écrit map.txt, items.csv, orders.csv et shelves.csv dans folder."""
    os.makedirs(folder, exist_ok=True)
    grid = generate(height, width, robots, congestion, seed)
    grid.save(os.path.join(folder, "map.txt"))
    rng = random.Random(seed + 1)
    cells = [p for p in grid.free_cells() if grid.rows[p[0]][p[1]] in ".C"]
    if items + orders > len(cells):
        raise ValueError("trop d'articles et de commandes pour cette carte")
    spots = rng.sample(cells, items + orders)
    _write(os.path.join(folder, "items.csv"),
           ["sku", "weight", "value", "row", "col"],
           [[f"SKU{i + 1:03d}", rng.randint(2, 30), rng.randint(5, 100), *p]
            for i, p in enumerate(spots[:items])])
    _write(os.path.join(folder, "orders.csv"), ["order_id", "row", "col"],
           [[f"CMD{i + 1:03d}", *p] for i, p in enumerate(spots[items:])])
    shelves = []
    for s in range(3):
        current = [f"SKU{rng.randint(1, max(items, 1)):03d}" for _ in range(8)]
        target = list(current)
        target[rng.randrange(8)] = f"SKU{rng.randint(1, max(items, 1)):03d}"
        del target[rng.randrange(8)]
        target.insert(rng.randrange(8), f"SKU{rng.randint(1, max(items, 1)):03d}")
        shelves.append([f"E{s + 1}", " ".join(current), " ".join(target)])
    _write(os.path.join(folder, "shelves.csv"),
           ["shelf_id", "current", "target"], shelves)
    return grid
