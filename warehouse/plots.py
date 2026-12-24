"""Tracé des courbes du rapport (matplotlib, seule dépendance externe)."""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

BLUE, ORANGE, GREEN, GREY, INK = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919"
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#b0b0b0", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
    "grid.color": "#e8e8e8", "axes.axisbelow": True, "legend.frameon": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def _number(x, _):
    return f"{x:,.0f}".replace(",", " ") if x >= 1 else f"{x:g}".replace(".", ",")


def _theory(xs, ys, f):
    """Courbe théorique c.f(x), calée sur la dernière mesure."""
    c = ys[-1] / f(xs[-1])
    return [c * f(x) for x in xs]


def _plot(ax, title, xlabel, ylabel, series, theory=(), ticks=None):
    for (xs, ys, label), color, marker in zip(series, (BLUE, ORANGE, GREEN), "osD"):
        ax.plot(xs, ys, color=color, marker=marker, markersize=5, linewidth=2,
                label=label)
    for (xs, ys, label), style in zip(theory, ("--", ":")):
        ax.plot(xs, ys, color=GREY, linestyle=style, linewidth=1.4, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    if ticks:
        ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(_number))
    ax.yaxis.set_major_formatter(FuncFormatter(_number))
    ax.xaxis.set_minor_formatter("")
    ax.yaxis.set_minor_formatter("")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=9)


def draw(t, folder):
    def figure(name, *specs):
        fig, axes = plt.subplots(1, len(specs), figsize=(9.6, 3.7))
        for ax, (args, kw) in zip(axes, specs):
            _plot(ax, *args, **kw)
        fig.tight_layout(w_pad=2.5)
        fig.savefig(os.path.join(folder, name + ".png"), dpi=200)
        plt.close(fig)

    p = t["chemins"]
    v = p["cases_libres"]
    names = (("bfs", "BFS"), ("dijkstra", "Dijkstra"), ("astar", "A*"))
    figure("chemins",
           (("Noeuds développés", "cases libres V", "noeuds (moyenne)",
             [(v, p["noeuds_" + k], n) for k, n in names]), {}),
           (("Temps d'exécution", "cases libres V", "temps (ms)",
             [(v, p["ms_" + k], n) for k, n in names],
             [(v, _theory(v, p["ms_dijkstra"], lambda x: x * math.log(x)),
               "théorie V log V")]), {}))

    e = t["edition"]
    x = e["longueur"]
    figure("edition",
           (("Temps", "longueur a = b", "temps (ms)",
             [(x, e["ms_2D"], "table 2D"), (x, e["ms_2lignes"], "2 lignes")],
             [(x, _theory(x, e["ms_2D"], lambda n: n * n), "théorie a·b")]), {"ticks": x}),
           (("Pic mémoire", "longueur a = b", "mémoire (Ko)",
             [(x, e["ko_2D"], "table 2D"), (x, e["ko_2lignes"], "2 lignes")],
             [(x, _theory(x, e["ko_2D"], lambda n: n * n), "théorie a·b")]), {"ticks": x}))

    k = t["kdtree"]
    r = k["R"]
    figure("kdtree",
           (("Temps par requête", "nombre de robots R", "temps (µs)",
             [(r, k["us_kdtree"], "KD-Tree"), (r, k["us_lineaire"], "linéaire")],
             [(r, _theory(r, k["us_kdtree"], math.log), "théorie log R"),
              (r, _theory(r, k["us_lineaire"], lambda n: n), "théorie R")]), {}),
           (("Construction du KD-Tree", "nombre de robots R", "temps (ms)",
             [(r, k["ms_construction"], "mesure")],
             [(r, _theory(r, k["ms_construction"], lambda n: n * math.log(n)),
               "théorie R log R")]), {}))

    s, f = t["sac_a_dos"], t["ffd"]
    order = sorted(range(len(s["n"])), key=lambda i: s["n_fois_W"][i])
    nw = [s["n_fois_W"][i] for i in order]
    two, one = ([s[c][i] for i in order] for c in ("ms_2D", "ms_1D"))
    n = f["n"]
    figure("emballage",
           (("Sac à dos 0/1", "n × W", "temps (ms)",
             [(nw, two, "table 2D"), (nw, one, "ligne 1D")],
             [(nw, _theory(nw, two, lambda x: x), "théorie n·W")]), {"ticks": sorted(set(nw))}),
           (("First-Fit Decreasing", "nombre d'articles n", "temps (ms)",
             [(n, f["ms_arbre"], "arbre de maximums"), (n, f["ms_naif"], "naïf")],
             [(n, _theory(n, f["ms_arbre"], lambda x: x * math.log(x)),
               "théorie n log n"),
              (n, _theory(n, f["ms_naif"], lambda x: x * x), "théorie n²")]), {}))
