"""Étape 1 - Grille de l'entrepôt : lecture, validation, génération, affichage.

Symboles : '.' allée (coût 1), '#' étagère infranchissable, 'C' zone
congestionnée (coût 3), 'S' station d'emballage, 'R' robot.
Une position est un couple (ligne, colonne), numéroté à partir de 0.
Le coût d'un chemin est la somme des coûts des cases où l'on ENTRE
(la case de départ n'est donc pas comptée).
"""
import random

COST = {".": 1, "C": 3, "S": 1, "R": 1}
WALL = "#"


class GridError(ValueError):
    """Carte ou position invalide."""


class Grid:
    def __init__(self, rows):
        if not rows or not rows[0]:
            raise GridError("carte vide")
        self.height, self.width = len(rows), len(rows[0])
        self.stations, self.robots = [], []
        for r, line in enumerate(rows):
            if len(line) != self.width:
                raise GridError(f"ligne {r + 1} : largeur {len(line)}, "
                                f"attendu {self.width}")
            for c, ch in enumerate(line):
                if ch != WALL and ch not in COST:
                    raise GridError(f"symbole inconnu {ch!r} "
                                    f"en ligne {r + 1}, colonne {c + 1}")
                if ch == "S":
                    self.stations.append((r, c))
                elif ch == "R":
                    self.robots.append((r, c))
        self.rows = list(rows)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls([line.strip() for line in f if line.strip()])

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.rows) + "\n")

    def is_free(self, pos):
        """Vrai si pos est dans la carte et n'est pas une étagère."""
        r, c = pos
        return (0 <= r < self.height and 0 <= c < self.width
                and self.rows[r][c] != WALL)

    def check(self, pos, name="position"):
        if not self.is_free(pos):
            raise GridError(f"{name} {pos} hors de la carte ou sur une étagère")

    def cost(self, pos):
        return COST[self.rows[pos[0]][pos[1]]]

    def neighbors(self, pos):
        """Voisins franchissables : haut, bas, gauche, droite."""
        r, c = pos
        for nxt in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if self.is_free(nxt):
                yield nxt

    def free_cells(self):
        return [(r, c) for r in range(self.height) for c in range(self.width)
                if self.rows[r][c] != WALL]

    def path_cost(self, path):
        return sum(self.cost(p) for p in path[1:])

    def render(self, path=(), marks=None):
        """Carte ASCII avec le chemin en '*'. marks : {position: symbole}."""
        canvas = [list(line) for line in self.rows]
        for r, c in path:
            canvas[r][c] = "*"
        for (r, c), ch in (marks or {}).items():
            canvas[r][c] = ch
        return "\n".join("".join(line) for line in canvas)


def generate(height, width, robots=5, congestion=0.10, seed=0):
    """Entrepôt réaliste : doubles étagères parallèles et allées transversales.

    congestion : fraction approximative des cases libres placées en zone 'C'.
    """
    if height < 5 or width < 5:
        raise GridError("dimensions minimales : 5 x 5")
    if not 0 <= congestion <= 1:
        raise GridError("la congestion doit être comprise entre 0 et 1")
    rng = random.Random(seed)
    g = [["."] * width for _ in range(height)]
    for r in range(1, height - 2):
        if r % 7 == 0:                      # allée transversale
            continue
        for c in range(1, width - 1):
            if c % 3 != 0:                  # deux étagères, puis une allée
                g[r][c] = WALL

    free = [(r, c) for r in range(height - 1) for c in range(width)
            if g[r][c] == "."]
    target, placed = int(congestion * len(free)), 0
    while placed < target:                  # zones rectangulaires
        r0, c0 = rng.choice(free)
        for r in range(r0, min(r0 + 5, height - 1)):
            for c in range(c0, min(c0 + 7, width)):
                if g[r][c] == "." and placed < target:
                    g[r][c] = "C"
                    placed += 1

    for i in range(1, 4):                   # trois stations, en bas
        g[height - 1][i * width // 4] = "S"
    spots = [(r, c) for r in range(height) for c in range(width)
             if g[r][c] == "."]
    if robots < 0 or robots > len(spots):
        raise GridError(f"nombre de robots invalide (maximum {len(spots)})")
    for r, c in rng.sample(spots, robots):
        g[r][c] = "R"
    return Grid(["".join(line) for line in g])
