"""Étape 4 - Programmation dynamique : sac à dos 0/1 et distance d'édition."""


def _check(items, capacity):
    if not isinstance(capacity, int) or capacity < 0:
        raise ValueError("la capacité doit être un entier positif ou nul")
    for name, weight, value in items:
        if not isinstance(weight, int) or weight <= 0:
            raise ValueError(f"poids invalide pour {name} : {weight}")
        if value < 0:
            raise ValueError(f"valeur négative pour {name} : {value}")


def knapsack(items, capacity):
    """Sac à dos 0/1 exact. items : liste de (nom, poids entier, valeur).

    dp[i][w] = valeur maximale avec les i premiers articles et la capacité w.
    Temps et mémoire O(n.W). Renvoie (valeur, articles choisis).
    """
    _check(items, capacity)
    dp = [[0] * (capacity + 1)]
    for _, weight, value in items:
        prev = dp[-1]
        row = prev[:]                       # cas « on ne prend pas »
        for w in range(weight, capacity + 1):
            take = prev[w - weight] + value
            if take > row[w]:
                row[w] = take
        dp.append(row)

    chosen, w = [], capacity                # remontée depuis dp[n][W]
    for i in range(len(items), 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            chosen.append(items[i - 1])
            w -= items[i - 1][1]
    chosen.reverse()
    return dp[-1][capacity], chosen


def knapsack_1d(items, capacity):
    """Même valeur optimale avec une seule ligne : mémoire O(W)."""
    _check(items, capacity)
    dp = [0] * (capacity + 1)
    for _, weight, value in items:
        # w décroît pour ne pas utiliser deux fois le même article
        for w in range(capacity, weight - 1, -1):
            take = dp[w - weight] + value
            if take > dp[w]:
                dp[w] = take
    return dp[capacity]


def greedy_by_ratio(items, capacity):
    """Référence gloutonne (valeur/poids décroissant), non optimale en 0/1."""
    _check(items, capacity)
    chosen, room = [], capacity
    for item in sorted(items, key=lambda x: -x[2] / x[1]):
        if item[1] <= room:
            chosen.append(item)
            room -= item[1]
    return sum(it[2] for it in chosen), chosen


def edit_distance(a, b):
    """Distance de Levenshtein entre deux séquences (chaînes ou listes).

    Temps et mémoire O(a.b). Renvoie (distance, opérations) où chaque
    opération est (type, élément de a ou None, élément de b ou None) avec
    type parmi GARDER, REMPLACER, SUPPRIMER, INSERER, de gauche à droite.
    """
    n, m = len(a), len(b)
    dp = [list(range(m + 1))]
    for i in range(1, n + 1):
        prev, row = dp[-1], [i]
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            row.append(min(prev[j] + 1,             # suppression
                           row[j - 1] + 1,          # insertion
                           prev[j - 1] + cost))     # garder / remplacer
        dp.append(row)

    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            same = a[i - 1] == b[j - 1]
            if dp[i][j] == dp[i - 1][j - 1] + (0 if same else 1):
                ops.append(("GARDER" if same else "REMPLACER",
                            a[i - 1], b[j - 1]))
                i, j = i - 1, j - 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("SUPPRIMER", a[i - 1], None))
            i -= 1
        else:
            ops.append(("INSERER", None, b[j - 1]))
            j -= 1
    ops.reverse()
    return dp[n][m], ops


def edit_distance_two_rows(a, b):
    """Distance seule, mémoire O(min(a, b)) : pas de reconstruction."""
    if len(b) > len(a):
        a, b = b, a                         # la distance est symétrique
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1]


def apply_operations(ops):
    """Rejoue les opérations et renvoie la séquence obtenue (vérification)."""
    return [new for kind, _, new in ops if kind != "SUPPRIMER"]
