# Graph features for a directed social network with NetworkX

[graph_features.py](graph_features.py) builds a directed NetworkX graph
from two synthetic tables, `accounts` and `followers`. Every edge points
from a follower to the account they follow. The script adds six columns
to the eight account records.

| Feature | Interpretation |
| --- | --- |
| In-degree | Number of followers |
| Out-degree | Number of accounts followed |
| Total degree | In-degree plus out-degree |
| Betweenness centrality | Share of shortest paths between other accounts that pass through this account |
| Closeness centrality | Inverse average distance from accounts that can reach this one, adjusted for reachability |
| Eigenvector centrality | A higher score for accounts followed by other high-scoring accounts |

![Graph features for a directed social network with NetworkX · Architecture and data flow](docs/architecture.svg)

## Run

```bash
pip install -r requirements.txt
python graph_features.py
```

Prints the feature-enriched `accounts` DataFrame and saves `social_graph.png`.
