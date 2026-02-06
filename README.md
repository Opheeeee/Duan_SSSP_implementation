# Breaking the Sorting Barrier for Single-Source Shortest Paths

A Python implementation of the $O(m \log^{2/3} n)$ algorithm for directed single-source shortest paths (SSSP) that breaks Dijkstra's sorting barrier.

Code still under construction as sometimes it deems some nodes unreachable while they are reachable by Dijkstra. 

## Overview

This repository contains implementations of shortest path algorithms for directed graphs with non-negative edge weights:

| Algorithm | Time Complexity | Description |
|-----------|----------------|-------------|
| **Dijkstra** | $O(m + n \log n)$ | Classic algorithm using binary heap |
| **BMSSP** | $O(m \log^{2/3} n)$ | Novel algorithm breaking the sorting barrier |

The BMSSP algorithm is based on the research paper:

> **Breaking the Sorting Barrier for Directed Single-Source Shortest Paths**  
> Ran Duan, Jiayi Mao, Xiao Mao, Xinkai Shu, Longhui Yin  
> arXiv:2504.17033v2 (2025)

## Key Innovation

Dijkstra's algorithm is optimal when the output must include vertices sorted by distance from the source. However, if only the distances (not the ordering) are required, the BMSSP algorithm achieves better asymptotic complexity on sparse graphs by:

1. **Reducing frontier size**: Instead of maintaining a fully sorted frontier, the algorithm uses pivot selection to identify a small subset of vertices requiring detailed processing.

2. **Combining Dijkstra and Bellman-Ford**: Uses $k = \log^{1/3} n$ Bellman-Ford relaxation steps to complete vertices dependent on non-pivot nodes, reducing the per-vertex sorting cost.

3. **Batch processing**: The Lemma 3.3 data structure enables efficient extraction of batches of minimum elements without full sorting.

### Requirements

- Python 3.7+
- No external dependencies (uses only `heapq`, `collections`, `math`, `random`, `bisect`)

## Usage

### Dijkstra's Algorithm

```python
from tap_helper import dijkstra_shortest_path

# Graph represented as adjacency list
# adj[u] = [(neighbor_v, edge_index), ...]
N = 4  # Number of nodes
adj = [
    [(1, 0), (2, 1)],  # Node 0 -> Node 1 (edge 0), Node 2 (edge 1)
    [(3, 2)],          # Node 1 -> Node 3 (edge 2)
    [(3, 3)],          # Node 2 -> Node 3 (edge 3)
    []                 # Node 3 (sink)
]
edge_weights = [1.0, 4.0, 2.0, 1.0]  # Weights indexed by edge ID

# Find shortest paths from node 1 (1-indexed input)
distances, predecessors = dijkstra_shortest_path(
    origin_based=1,  # Source node (1-indexed)
    N=N,
    t=edge_weights,
    adj=adj
)

print(f"Distances from source: {distances}")
# Output: [0.0, 1.0, 4.0, 3.0]
```

### BMSSP Algorithm

```python
from tap_helper import BMSSPShortestPath

# Graph represented as edge list
edges = [
    (0, 1, 1.0),  # u, v, weight
    (0, 2, 4.0),
    (1, 3, 2.0),
    (2, 3, 1.0),
]
n_nodes = 4

# Create solver and compute shortest paths
solver = BMSSPShortestPath(edges, n_nodes)
distances, predecessors = solver.solve_sssp(source=0)

print(f"Distances from source: {distances}")
# Output: [0.0, 1.0, 4.0, 3.0]
```

## Algorithm Details

See [ALGORITHM.md](ALGORITHM.md) for a detailed explanation of:
- The Lemma 3.3 data structure
- The FindPivots procedure
- The recursive BMSSP algorithm
- Complexity analysis


The tests use transportation network benchmarks from the [Transportation Networks](https://github.com/bstabler/TransportationNetworks) repository.

## Performance

On sparse graphs where $m = O(n)$:

| Algorithm | Time Complexity | For n = 1M nodes |
|-----------|----------------|------------------|
| Dijkstra  | $O(n \log n)$  | ~20 million ops  |
| BMSSP     | $O(n \log^{2/3} n)$ | ~4 million ops |

The theoretical speedup is most significant on large, sparse graphs.

## Citation

If you use this implementation in your research, please cite:

```bibtex
@article{duan2025breaking,
  title={Breaking the Sorting Barrier for Directed Single-Source Shortest Paths},
  author={Duan, Ran and Mao, Jiayi and Mao, Xiao and Shu, Xinkai and Yin, Longhui},
  journal={arXiv preprint arXiv:2504.17033v2},
  year={2025}
}
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -am 'Add improvement'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Open a Pull Request

## Acknowledgments

- Original algorithm by Duan, Mao, Mao, Shu, and Yin
- Transportation network test data from [bstabler/TransportationNetworks](https://github.com/bstabler/TransportationNetworks)
