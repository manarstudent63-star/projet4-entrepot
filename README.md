# Projet 4 : entrepôt autonome et routage de robots

Simulation et optimisation d'un entrepôt sur grille 2D : plus courts chemins,
tournées de collecte, mise en cartons, réorganisation d'étagères et affectation
de robots. Tous les algorithmes sont écrits en Python sans bibliothèque externe.

## Installation

Python 3.9 ou plus récent. `matplotlib` ne sert qu'à tracer les courbes.

```
pip install -r requirements.txt
```

## Utilisation

```
python main.py demo                                  # tous les modules, petit jeu
python main.py route --start 1,18 --goal 19,7        # BFS, Dijkstra et A*
python main.py pick -k 6                             # plus proche voisin, puis 2-opt
python main.py cartons --capacity 50                 # First-Fit Decreasing
python main.py pack --capacity 65                    # sac à dos 0/1
python main.py shelf                                 # distance d'édition
python main.py dispatch                              # robot le plus proche (KD-Tree)
python main.py simulate                              # combien de robots faut-il ?
python main.py bench                                 # mesures complètes (environ 2 min)
python main.py bench --quick --out essai             # mesures réduites
python main.py bench --only deux_opt memoire_kdtree  # quelques mesures seulement
python main.py generate --out data/perso --height 80 --width 80
```

Sans option, les commandes utilisent `data/small`. Pour un autre jeu :
`python main.py route --map data/large/map.txt`. Les positions s'écrivent
`ligne,colonne`, à partir de 0. `python main.py <commande> -h` liste les options.

## Tests

```
python -m unittest discover -s tests -v
```

## Organisation

| Fichier | Contenu |
|---|---|
| `warehouse/grid.py` | lecture, validation, génération et affichage des cartes |
| `warehouse/pathfinding.py` | BFS, Dijkstra, A* |
| `warehouse/greedy.py` | plus proche voisin, 2-opt, First-Fit Decreasing |
| `warehouse/dynamic.py` | sac à dos 0/1, distance d'édition |
| `warehouse/kdtree.py` | KD-Tree 2D, affectation des robots |
| `warehouse/simulation.py` | journée d'entrepôt, taille de la flotte, conflits |
| `warehouse/data.py` | fichiers CSV et jeux de données |
| `warehouse/benchmark.py`, `plots.py` | mesures et courbes |
| `data/` | jeux small (20 x 28), medium (60 x 60), large (200 x 200) |
| `results/` | mesures CSV et courbes |

## Formats

- `map.txt` : `.` allée (coût 1), `#` étagère, `C` congestion (coût 3),
  `S` station, `R` robot
- `items.csv` : `sku,weight,value,row,col`
- `orders.csv` : `order_id,row,col`
- `shelves.csv` : `shelf_id,current,target` (SKU séparés par des espaces)

## Le jeu

Huit questions sur le projet : https://manarstudent63-star.github.io/projet4-entrepot/
