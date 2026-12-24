"""Étape 5 - Diviser pour régner : KD-Tree 2D écrit sans bibliothèque."""


def dist2(p, q):
    """Distance euclidienne au carré (évite une racine inutile)."""
    return (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2


def linear_nearest(points, query, busy=()):
    """Référence O(R) : indice du robot libre le plus proche, ou None."""
    best, best_d = None, float("inf")
    for i, p in enumerate(points):
        if i not in busy:
            d = dist2(p, query)
            if d < best_d:
                best, best_d = i, d
    return best


class _Node:
    __slots__ = ("index", "point", "left", "right", "box")

    def __init__(self, index, point, left, right, box):
        self.index, self.point = index, point
        self.left, self.right = left, right
        self.box = box                      # (min0, min1, max0, max1)


class KDTree:
    """Arbre équilibré ; l'axe de coupe alterne à chaque niveau.

    Les points sont triés UNE fois selon chaque axe, puis les listes triées
    sont partagées en temps linéaire à chaque niveau. D'où
    T(R) = 2 T(R/2) + O(R) = O(R log R).
    """

    def __init__(self, points):
        self.points = [tuple(p) for p in points]
        pts, idx = self.points, range(len(self.points))
        # l'indice départage les coordonnées égales : ordre total
        by0 = sorted(idx, key=lambda i: (pts[i][0], pts[i][1], i))
        by1 = sorted(idx, key=lambda i: (pts[i][1], pts[i][0], i))
        self._goes_left = [False] * len(pts)
        self.root = self._build(by0, by1, 0)
        self.visited = 0                    # noeuds vus à la dernière requête

    def _build(self, by0, by1, axis):
        if not by0:
            return None
        pts = self.points
        main, other = (by0, by1) if axis == 0 else (by1, by0)
        box = (pts[by0[0]][0], pts[by1[0]][1],
               pts[by0[-1]][0], pts[by1[-1]][1])
        mid = len(main) // 2
        median, left, right = main[mid], main[:mid], main[mid + 1:]
        for i in left:
            self._goes_left[i] = True
        for i in right:
            self._goes_left[i] = False
        other_left = [i for i in other if i != median and self._goes_left[i]]
        other_right = [i for i in other
                       if i != median and not self._goes_left[i]]
        if axis == 0:
            lo = self._build(left, other_left, 1)
            hi = self._build(right, other_right, 1)
        else:
            lo = self._build(other_left, left, 0)
            hi = self._build(other_right, right, 0)
        return _Node(median, pts[median], lo, hi, box)

    def nearest(self, query, busy=()):
        """Indice du robot libre le plus proche de query (None si aucun).

        On visite d'abord le fils dont la boîte englobante est la plus proche ;
        un sous-arbre est élagué si sa boîte est plus loin que le meilleur
        point connu. O(log R) en moyenne, O(R) au pire.
        """
        q0, q1 = query
        best, best_d, self.visited = None, float("inf"), 0

        def box_dist2(node):
            a0, a1, b0, b1 = node.box
            d0 = a0 - q0 if q0 < a0 else (q0 - b0 if q0 > b0 else 0)
            d1 = a1 - q1 if q1 < a1 else (q1 - b1 if q1 > b1 else 0)
            return d0 * d0 + d1 * d1

        def search(node):
            nonlocal best, best_d
            self.visited += 1
            if node.index not in busy:
                d = dist2(node.point, query)
                if d < best_d:
                    best, best_d = node.index, d
            children = [(box_dist2(c), k, c)
                        for k, c in enumerate((node.left, node.right)) if c]
            children.sort()
            for d, _, child in children:
                if d < best_d:
                    search(child)

        if self.root:
            search(self.root)
        return best

    def height(self):
        def h(node):
            return 0 if node is None else 1 + max(h(node.left), h(node.right))
        return h(self.root)

    def zones(self, depth):
        """Découpe les robots en au plus 2^depth zones équilibrées.

        Renvoie [(boîte englobante, nombre de robots)]. Les médianes des
        niveaux supérieurs servent de frontières et ne sont pas comptées.
        """
        def size(node):
            return 0 if node is None else 1 + size(node.left) + size(node.right)

        def walk(node, d):
            if node is None:
                return []
            if d == 0:
                return [(node.box, size(node))]
            return walk(node.left, d - 1) + walk(node.right, d - 1)
        return walk(self.root, depth)


def dispatch(robots, orders):
    """Affecte à chaque commande, dans l'ordre, le robot libre le plus proche.

    Renvoie [(commande, indice du robot ou None)]. Un robot affecté devient
    occupé ; None signifie qu'il n'y a plus de robot libre.
    """
    tree, busy, plan = KDTree(robots), set(), []
    for order in orders:
        i = tree.nearest(order, busy)
        if i is not None:
            busy.add(i)
        plan.append((order, i))
    return plan
