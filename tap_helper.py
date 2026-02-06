"""
tap_helpers_documented.py - Shortest Path Algorithms

This module implements shortest path algorithms for directed graphs with 
non-negative edge weights, including:

1. Dijkstra's Algorithm: Classic O(m + n log n) implementation using a binary heap
2. Duan et al. BMSSP Algorithm: A novel O(m log^(2/3) n) algorithm that breaks 
   the sorting barrier for single-source shortest paths

Reference:
    Duan, R., Mao, J., Mao, X., Shu, X., & Yin, L. (2025).
    "Breaking the Sorting Barrier for Directed Single-Source Shortest Paths"
    arXiv:2504.17033v2

Author: Alex
License: MIT
"""

import heapq
import math
import random
import bisect
from collections import deque, defaultdict
from typing import List, Tuple, Any, Optional, Set, Dict
from operator import itemgetter

# ==============================================================================
# DIJKSTRA'S ALGORITHM
# ==============================================================================

def dijkstra_shortest_path(
    origin_based: int, 
    N: int, 
    t: List[float], 
    adj: List[List[Tuple[int, int]]]
) -> Tuple[List[float], List[int]]:
    """
    Compute single-source shortest paths using Dijkstra's algorithm.
    
    This is the classic O(m + n log n) algorithm for finding shortest paths
    from a single source to all other nodes in a graph with non-negative
    edge weights.
    
    Args:
        origin_based: Source node ID (1-indexed).
        N: Total number of nodes in the graph.
        t: List of edge travel times/weights indexed by edge ID.
        adj: Adjacency list where adj[u] contains (neighbor_node, edge_index) tuples.
             Nodes are 0-indexed internally.
    
    Returns:
        dist: List of shortest distances from source to each node (0-indexed).
              dist[i] = inf if node i is unreachable.
        prev_edge: List of predecessor edge indices for each node.
                   prev_edge[i] = -1 if node i is the source or unreachable.
    
    Example:
        >>> # Graph: 1 -> 2 (weight 5), 1 -> 3 (weight 2), 3 -> 2 (weight 1)
        >>> adj = [[(1, 0), (2, 1)], [(2, 2)], []]  # Node 0 -> (1, edge0), (2, edge1)
        >>> t = [5.0, 2.0, 1.0]  # Edge weights
        >>> dist, prev = dijkstra_shortest_path(1, 3, t, adj)
        >>> # dist = [0.0, 3.0, 2.0]  (via path 1->3->2)
    
    Time Complexity: O(m + n log n) where m = edges, n = nodes
    Space Complexity: O(n) for distance and predecessor arrays
    """
    src = int(origin_based) - 1  # Convert to 0-based index
    
    # Initialize distances to infinity, except source
    dist = [float('inf')] * N
    prev_edge = [-1] * N
    dist[src] = 0.0
    
    # Min-heap priority queue: (distance, node)
    pq = [(0.0, src)]
    
    while pq:
        d_u, u = heapq.heappop(pq)
        
        # Skip if we've already found a shorter path to u
        if d_u > dist[u]:
            continue
        
        # Relax all outgoing edges from u
        for (v, eidx) in adj[u]:
            w = float(t[eidx])
            nd = d_u + w  # New distance via u
            
            if nd < dist[v]:
                dist[v] = nd
                prev_edge[v] = eidx
                heapq.heappush(pq, (nd, v))
    
    return dist, prev_edge


# ==============================================================================
# MEDIAN SELECTION ALGORITHMS
# ==============================================================================

# Getter for extracting values from (key, value) pairs
_get_val = itemgetter(1)


def select_kth(arr: List[Tuple[Any, float]], k: int) -> Tuple[Any, float]:
    """
    Find the k-th smallest element by value using randomized quickselect.
    
    This implements a randomized selection algorithm with expected O(n) time
    complexity. For small arrays (≤64 elements), falls back to sorting.
    
    The algorithm is used for partitioning vertices by distance values
    in the BMSSP algorithm, avoiding the O(n log n) cost of full sorting.
    
    Args:
        arr: List of (key, value) tuples to select from.
        k: Rank to find (1-based, so k=1 returns minimum).
    
    Returns:
        The (key, value) tuple that is the k-th smallest by value.
    
    Raises:
        IndexError: If k is out of bounds (k < 1 or k > len(arr)).
    
    Example:
        >>> items = [('a', 5), ('b', 1), ('c', 3)]
        >>> select_kth(items, 2)  # Find 2nd smallest
        ('c', 3)
    
    Time Complexity: O(n) expected, O(n²) worst case
    Space Complexity: O(n) for partitioning
    
    Note:
        A deterministic O(n) version using median-of-medians (BFPRT algorithm)
        is available but commented out for simplicity. The randomized version
        is faster in practice for most inputs.
    """
    # Base case: small arrays are faster to sort
    if len(arr) <= 64:
        return sorted(arr, key=_get_val)[k - 1]
    
    # Random pivot selection for expected O(n) performance
    pivot = arr[random.randrange(len(arr))][1]
    
    # Three-way partition around pivot
    lows, eqs, highs = [], [], []
    for x in arr:
        v = x[1]
        if v < pivot:
            lows.append(x)
        elif v == pivot:
            eqs.append(x)
        else:
            highs.append(x)
    
    # Recurse into the appropriate partition
    if k <= len(lows):
        return select_kth(lows, k)
    if k <= len(lows) + len(eqs):
        return eqs[0]
    return select_kth(highs, k - len(lows) - len(eqs))


def partition_into_chunks(
    arr: List[Tuple[Any, float]], 
    chunk_size: int
) -> List[List[Tuple[Any, float]]]:
    """
    Partition array into chunks of bounded size, ordered by value.
    
    This implements the partitioning procedure from the BMSSP paper,
    which recursively splits the array by median until all subproblems
    fit within the chunk_size bound. The result is a list of chunks
    where elements in earlier chunks have smaller values than later chunks.
    
    This partitioning is key to the BMSSP algorithm's ability to avoid
    fully sorting vertices while still maintaining ordering properties.
    
    Args:
        arr: List of (key, value) tuples to partition.
        chunk_size: Maximum number of elements per chunk.
    
    Returns:
        List of chunks (sublists), each containing at most chunk_size elements.
        Chunks are ordered by value (all values in chunk i ≤ all values in chunk i+1).
    
    Example:
        >>> items = [('a', 5), ('b', 1), ('c', 8), ('d', 3), ('e', 2)]
        >>> chunks = partition_into_chunks(items, 2)
        >>> # Result: [[('b',1),('e',2)], [('d',3),('a',5)], [('c',8)]]
    
    Time Complexity: O(n) expected (each element participates in O(1) median calls)
    Space Complexity: O(n) for storing chunks
    """
    chunks = []
    
    def recurse(sub: List[Tuple[Any, float]]) -> None:
        n = len(sub)
        if n == 0:
            return
        if n <= chunk_size:
            chunks.append(sub)
            return
        
        # Find median for balanced split
        mid = n // 2
        pivot = select_kth(sub, mid)[1]
        
        # Three-way partition around median
        lows, equals, highs = [], [], []
        for it in sub:
            if it[1] < pivot:
                lows.append(it)
            elif it[1] == pivot:
                equals.append(it)
            else:
                highs.append(it)
        
        # Distribute equals to ensure balanced split
        if len(lows) < mid:
            left = lows + equals[:mid - len(lows)]
            right = equals[mid - len(lows):] + highs
        else:
            left = lows
            right = equals + highs
        
        # Recursively partition
        recurse(left)
        recurse(right)
    
    recurse(arr)
    return chunks


# ==============================================================================
# LEMMA 3.3 DATA STRUCTURE
# ==============================================================================

class Block:
    """
    A block of key-value pairs with lazy deletion support.
    
    Blocks are the building blocks of the Lemma 3.3 data structure.
    Each block maintains a collection of (key, value, alive) triples
    where 'alive' indicates whether the element is still active.
    
    Lazy deletion marks elements as dead without removing them,
    providing O(1) deletion while allowing batch cleanup later.
    
    Attributes:
        items: List of (key, value, alive) triples.
        keypos: Dictionary mapping keys to their index in items.
        size: Count of alive elements in this block.
        upper: Upper bound on values in this block (used for block ordering).
    """
    __slots__ = ("items", "keypos", "size", "upper")
    
    def __init__(
        self, 
        items: Optional[List[Tuple[Any, float]]] = None, 
        B: Optional[float] = None
    ) -> None:
        """
        Initialize a block with optional items.
        
        Args:
            items: Initial (key, value) pairs to store.
            B: Upper bound for this block's values.
        """
        # Store as triples with alive flag
        self.items = [(k, v, True) for (k, v) in (items or [])]
        # O(1) key lookup
        self.keypos = {k: i for i, (k, v, a) in enumerate(self.items) if a}
        self.size = len(self.keypos)
        self.upper = B

    def mark_dead(self, key: Any) -> bool:
        """
        Mark an element as deleted (lazy deletion).
        
        Args:
            key: Key of element to delete.
        
        Returns:
            True if element was found and deleted, False otherwise.
        
        Time Complexity: O(1)
        """
        idx = self.keypos.pop(key, None)
        if idx is None:
            return False
        k, v, a = self.items[idx]
        if not a:
            print("key already marked dead in block:", key)
            return False
        self.items[idx] = (k, v, False)
        self.size -= 1
        return True


class Lemma33:
    """
    Priority queue data structure from Lemma 3.3 of the BMSSP paper.
    
    This data structure supports three operations needed by the BMSSP algorithm:
    1. Insert(k, v): Insert key k with priority value v
    2. Delete(k): Remove key k
    3. Pull(): Extract M smallest elements efficiently
    4. BatchPrepend(pairs): Insert multiple elements with small values
    
    The key insight is that we don't need to fully sort elements - we only
    need to efficiently extract batches of the smallest elements. This allows
    amortized O(1) per element for most operations.
    
    Structure:
        - D0: Deque of blocks for recently prepended small-value elements
        - D1: Sorted list of blocks ordered by their upper bounds
        - index: O(1) lookup from key to its block and value
    
    Attributes:
        M: Maximum elements to extract per Pull operation.
        B: Global upper bound on values.
        D0: Deque of prepended blocks (leftmost = smallest values).
        D1: List of blocks sorted by upper bound.
        bounds: Parallel list of upper bounds for binary search.
        index: Dict mapping key -> (block, value) for O(1) access.
        N: Total number of alive elements.
    
    Reference:
        Lemma 3.3 in "Breaking the Sorting Barrier for Directed SSSP"
    """
    
    def __init__(self, M: int, B: float) -> None:
        """
        Initialize the Lemma 3.3 data structure.
        
        Args:
            M: Batch size for Pull operations (typically 2^((l-1)*t)).
            B: Initial upper bound on all values.
        """
        self.M = M
        self.B = B
        self.D0 = deque()  # Prepended blocks (leftmost = smallest)
        self.D1 = [Block([], B)]  # Sorted blocks by upper
        self.bounds = [B]  # Upper bounds for binary search
        self.index: Dict[Any, Tuple[Block, float]] = {}
        self.N = 0  # Total alive elements

    def Insert(self, k: Any, v: float) -> None:
        """
        Insert a key-value pair, updating if key exists with smaller value.
        
        If key k already exists with value v' >= v, the old entry is deleted
        and replaced. If v' < v, the insertion is ignored (existing is better).
        
        Args:
            k: Key to insert.
            v: Priority value (smaller = higher priority).
        
        Time Complexity: O(log M) amortized for finding the right block
        """
        prev = self.index.get(k)
        if prev is not None:
            blk, oldv = prev
            if v >= oldv:
                return  # Existing value is better
            # New value is smaller, delete old and re-insert
            self.Delete(k)
        
        # Find leftmost D1 block with upper >= v using binary search
        i = bisect.bisect_left(self.bounds, v)
        if i >= len(self.D1):
            i = len(self.D1) - 1
        blk = self.D1[i]
        
        # Append to chosen block
        blk.items.append((k, v, True))
        blk.keypos[k] = len(blk.items) - 1
        blk.size += 1
        
        # Update block's upper bound if needed
        if v > blk.upper:
            blk.upper = v
            self.bounds[i] = blk.upper
        
        self.index[k] = (blk, v)
        self.N += 1
        
        # Split block if it exceeds capacity
        if blk.size > self.M:
            self._split_D1(i)

    def Delete(self, key: Any) -> None:
        """
        Delete a key from the data structure.
        
        Uses lazy deletion by marking the element as dead in its block.
        
        Args:
            key: Key to delete.
        
        Time Complexity: O(1)
        """
        prev = self.index.get(key)
        if not prev:
            print("key not found for deletion:", key)
            return
        b, val = prev
        b.mark_dead(key)
        del self.index[key]
        self.N -= 1

    def BatchPrepend(self, pairs: List[Tuple[Any, float]]) -> None:
        """
        Insert multiple elements that are known to have small values.
        
        This is optimized for the BMSSP algorithm's pattern of inserting
        newly discovered vertices with distances in range [B', B).
        Elements are added to D0 (the front) since they have small values.
        
        If len(pairs) > M, elements are partitioned into chunks first.
        
        Args:
            pairs: List of (key, value) pairs to insert.
        
        Time Complexity: O(|pairs|) expected
        """
        L = len(pairs)
        if L <= self.M:
            b = Block(pairs)
            self.D0.appendleft(b)
            for (k, v, a) in b.items:
                # Handle duplicates: delete existing if present
                prev = self.index.get(k)
                if prev is not None:
                    self.Delete(k)
                self.index[k] = (b, v)
                self.N += 1
            return
        
        # Large batch: partition into chunks
        chunk_size = math.ceil(self.M / 2)
        chunks = partition_into_chunks(pairs, chunk_size)
        
        # Prepend chunks in reverse order (smallest values leftmost)
        for items in reversed(chunks):
            b = Block(items)
            self.D0.appendleft(b)
            for (k, v, a) in b.items:
                prev = self.index.get(k)
                if prev is not None:
                    self.Delete(k)
                self.index[k] = (b, v)
                self.N += 1
                
    def Pull(self) -> Tuple[Set[Any], float]:
        """
        Extract up to M smallest elements from the data structure.
        
        Scans D0 and D1 to find candidates, selects the M smallest,
        removes them from the structure, and returns the set of keys
        along with the boundary value.
        
        Returns:
            keys: Set of extracted keys (up to M elements).
            x: Boundary value (all extracted elements have value < x,
               or x = B if fewer than M elements remain).
        
        Time Complexity: O(M) expected
        """
        # Scan D0 for candidates
        S0 = []
        for b in self.D0:
            for idx, (k, v, a) in enumerate(b.items):
                if a:
                    S0.append((k, v, b))
            if len(S0) > self.M:
                break
        
        # Scan D1 for candidates
        S1 = []
        for b in self.D1:
            for idx, (k, v, a) in enumerate(b.items):
                if a:
                    S1.append((k, v, b))
            if len(S1) > self.M:
                break
        
        S = S0 + S1

        if len(S) <= self.M:
            x = self.B
            chosen = S
        else:
            # Find the (M+1)-th smallest to determine boundary
            x = select_kth(S, self.M + 1)[1]
            chosen = []
            equals = []
            for it in S:
                if it[1] < x:
                    chosen.append(it)
                if it[1] == x:
                    equals.append(it)
            # Take exactly M elements
            if len(chosen) < self.M:
                need = self.M - len(chosen)
                chosen += equals[:need]

        # Delete chosen elements and collect keys
        keys = []
        for (k, v, b) in chosen:
            self.Delete(k)
            keys.append(k)

        # Clean up empty blocks
        self._clean_D0()

        return set(keys), x
    
    def _clean_D0(self) -> None:
        """Remove empty blocks from D0 and D1."""
        while self.D0 and self.D0[0].size == 0:
            self.D0.popleft()
        while self.D1 and self.D1[0].size == 0:
            self.D1.pop(0)
            self.bounds.pop(0)
        # Ensure D1 always has at least one block
        if not self.D1:
            self.D1.append(Block([], self.B))
            self.bounds.append(self.B)

    def _split_D1(self, i: int) -> None:
        """
        Split an oversized block in D1 into two blocks.
        
        Uses median partitioning to create two balanced blocks,
        maintaining the sorted-by-upper invariant.
        
        Args:
            i: Index of block to split in D1.
        """
        b = self.D1[i]
        alive = [(k, v) for (k, v, a) in b.items if a]
        n = len(alive)
        mid = n // 2
        
        # Partition around median
        pivot = select_kth(alive, mid)[1]
        lows, equals, highs = [], [], []
        for it in alive:
            if it[1] < pivot:
                lows.append(it)
            elif it[1] > pivot:
                highs.append(it)
            else:
                equals.append(it)
        
        # Distribute equals for balanced split
        if len(lows) < mid:
            left = lows + equals[:mid - len(lows)]
            right = equals[mid - len(lows):] + highs
        else:
            left = lows
            right = equals + highs
        
        # Create new blocks
        left_block = Block(left, max(v for (k, v) in left))
        right_block = Block(right, max(v for (k, v) in right))
        
        # Replace and insert
        self.D1[i] = left_block
        self.D1.insert(i + 1, right_block)
        
        # Update index mapping
        for (k, v, a) in left_block.items:
            self.index[k] = (left_block, v)
        for (k, v, a) in right_block.items:
            self.index[k] = (right_block, v)
        
        # Refresh bounds array
        self.bounds = [blk.upper for blk in self.D1]


# ==============================================================================
# BMSSP ALGORITHM (Breaking the Sorting Barrier)
# ==============================================================================

class BMSSPShortestPath:
    """
    BMSSP: Breaking the Sorting Barrier for Single-Source Shortest Paths.
    
    This class implements the O(m log^(2/3) n) algorithm from:
    "Breaking the Sorting Barrier for Directed Single-Source Shortest Paths"
    by Duan, Mao, Mao, Shu, and Yin (2025).
    
    Key Innovation:
        Traditional Dijkstra's algorithm requires O(n log n) time due to
        maintaining a sorted frontier of vertices. This algorithm reduces
        the frontier size through a recursive partitioning technique that
        combines ideas from Dijkstra and Bellman-Ford.
    
    Algorithm Overview:
        1. The algorithm uses a divide-and-conquer approach with l_max levels
        2. At each level, it identifies "pivot" vertices whose shortest path
           trees are large
        3. Non-pivot vertices are handled via k Bellman-Ford relaxation steps
        4. Pivot vertices are processed recursively at lower levels
        5. The Lemma 3.3 data structure enables efficient batch processing
    
    Parameters:
        - k = log^(1/3)(n): Number of Bellman-Ford steps per level
        - t = log^(2/3)(n): Controls recursion depth and batch sizes
        - l_max = log(n) / t: Number of recursion levels
    
    Attributes:
        n: Number of nodes in the graph.
        graph: Adjacency list representation {u: [(v, weight), ...]}.
        k: Bellman-Ford step parameter.
        t: Recursion depth parameter.
        l_max: Maximum recursion level.
        d_hat: Distance estimates (updated during algorithm).
        pred: Predecessor array for reconstructing paths.
    
    Example:
        >>> edges = [(0, 1, 5.0), (0, 2, 2.0), (2, 1, 1.0)]
        >>> solver = BMSSPShortestPath(edges, n_nodes=3)
        >>> distances, predecessors = solver.solve_sssp(source=0)
        >>> distances  # [0.0, 3.0, 2.0]
    
    Time Complexity: O(m log^(2/3) n)
    Space Complexity: O(n + m)
    """
    
    def __init__(self, graph: List[Tuple[int, int, float]], n_nodes: int) -> None:
        """
        Initialize the BMSSP algorithm.
        
        Args:
            graph: List of edges as (u, v, weight) tuples.
                   Nodes should be 0-indexed integers.
            n_nodes: Total number of nodes in the graph.
        """
        self.n = n_nodes
        self.graph = self._build_adjacency_list(graph)
        
        # Algorithm parameters from the paper
        # k = log^(1/3)(n), t = log^(2/3)(n)
        self.k = max(1, int(math.log2(self.n) ** (1/3)))
        self.t = max(1, int(math.log2(self.n) ** (2/3)))
        self.l_max = math.ceil(math.log2(self.n) / self.t)
        
        # State arrays
        self.d_hat: List[float] = [float('inf')] * self.n
        self.pred: List[int] = [-1] * self.n
        
    def _build_adjacency_list(
        self, 
        edges: List[Tuple[int, int, float]]
    ) -> Dict[int, List[Tuple[int, float]]]:
        """
        Build adjacency list from edge list.
        
        Args:
            edges: List of (u, v, weight) tuples.
        
        Returns:
            Dictionary mapping each node to list of (neighbor, weight) pairs.
        """
        graph = defaultdict(list)
        for u, v, weight in edges:
            graph[u].append((v, weight))
        return dict(graph)

    def base_case(
        self, 
        B: float, 
        S: Set[int]
    ) -> Tuple[float, Set[int]]:
        """
        Base case for BMSSP (Algorithm 2 in paper).
        
        When recursion reaches level 0, fall back to a simplified
        Dijkstra-like algorithm that processes at most k+1 vertices.
        
        This ensures the base case runs in O(k * out-degree) time.
        
        Args:
            B: Upper bound on distances to consider.
            S: Source set (must be singleton for base case).
        
        Returns:
            B': New boundary value (may be < B if k+1 vertices reached).
            U: Set of completed vertices with distance < B'.
        
        Raises:
            ValueError: If S is not a singleton set.
        """
        if len(S) != 1:
            raise ValueError("Base case requires singleton set")
        
        source = list(S)[0]
        U0 = S.copy()
        heap = []
        
        # Initialize heap with source
        heapq.heappush(heap, (self.d_hat[source], source))
        
        while heap and len(U0) < self.k + 1:
            dist_u, u = heapq.heappop(heap)
            U0.add(u)
            
            # Relax outgoing edges
            for v, weight in self.graph.get(u, []):
                new_dist = self.d_hat[u] + weight
                if new_dist <= self.d_hat[v] and new_dist < B:
                    self.d_hat[v] = new_dist
                    
                    # Update heap (remove old entry if exists)
                    if any(item[1] == v for item in heap):
                        heap = [(d, node) for d, node in heap if node != v]
                        heapq.heapify(heap)
                    heapq.heappush(heap, (self.d_hat[v], v))
        
        if len(U0) <= self.k:
            return B, U0
        else:
            # Find boundary as maximum distance in U0
            B_prime = max(self.d_hat[v] for v in U0)
            U = {u for u in U0 if self.d_hat[u] < B_prime}
            return B_prime, U
    
    def find_pivots(
        self, 
        B: float, 
        S: Set[int]
    ) -> Tuple[List[int], Set[int]]:
        """
        FindPivots procedure (Algorithm 1 in paper).
        
        Identifies "pivot" vertices in S whose shortest path trees contain
        at least k vertices. Non-pivot vertices have small subtrees and
        their dependents are completed via Bellman-Ford steps.
        
        The key insight is:
        - If |W| > k|S|, the frontier is already small relative to vertices
        - Otherwise, we identify pivots (vertices with large subtrees)
          and only those need further processing
        
        Args:
            B: Upper bound on distances.
            S: Current source/frontier set.
        
        Returns:
            P: List of pivot vertices (subset of S with large subtrees).
            W: Set of all vertices reached within k Bellman-Ford steps.
        """
        W = S.copy()
        W_prev = S.copy()  # Tracks frontier of previous step
        u_count = defaultdict(int)  # Count vertices reached from each source
        
        # Perform k steps of Bellman-Ford-like relaxation
        for i in range(self.k):
            W_i = set()  # Vertices reached in this step
            
            for u in list(W_prev):
                for v, weight in self.graph.get(u, []):
                    new_dist = self.d_hat[u] + weight
                    if new_dist <= self.d_hat[v]:
                        self.d_hat[v] = new_dist
                        self.pred[v] = u
                        u_count[u] += 1
                        if self.d_hat[v] < B:
                            W_i.add(v)
            
            W = W.union(W_i)
            W_prev = W_i

            # Early termination: frontier too large
            if len(W) > self.k * len(S):
                P = set(S)  # Keep all of S as pivots
                return list(P), W
        
        # Identify pivots: vertices with >= k dependents
        P = [node for node, count in u_count.items() if count >= self.k]
        return P, W
    
    def bmssp(
        self, 
        l: int, 
        B: float, 
        S: Set[int]
    ) -> Tuple[float, Set[int]]:
        """
        Main BMSSP procedure (Algorithm 3 in paper).
        
        Recursively computes shortest paths by:
        1. Finding pivots to reduce frontier size
        2. Using Lemma 3.3 data structure for batch processing
        3. Recursively processing pivot sets at lower levels
        4. Relaxing edges from completed vertices
        
        The recursion has l_max levels when called from solve_sssp().
        At each level, we process 2^(l*t) vertices before returning.
        
        Args:
            l: Current recursion level (l_max at top, 0 at base).
            B: Upper bound on distances to process.
            S: Source set (vertices whose dependents we're computing).
        
        Returns:
            B': Actual boundary achieved (may be < B).
            U: Set of completed vertices with distance < B'.
        
        Time Complexity: O(m * (log n)^(2/3) / 2^l) per level
        """
        # Base case
        if l == 0:
            return self.base_case(B, S)
        
        d_hat = self.d_hat
        graph = self.graph
        pred = self.pred
        
        # Step 1: Find pivots and expand via Bellman-Ford
        P, W = self.find_pivots(B, S)
        
        # Initialize Lemma 3.3 data structure with pivot distances
        M = 2 ** ((l - 1) * self.t)
        D = Lemma33(M=M, B=B)
        for x in P:
            D.Insert(x, self.d_hat[x])
        
        # Track boundary
        if len(P) == 0:
            B_i_prime = B
        else:
            B_i_prime = min(self.d_hat[p] for p in P)
        
        U = set()  # Completed vertices
        limit = self.k * (2 ** (l * self.t))
        
        # Main loop: process batches until done
        while D.N and len(U) < limit:
            # Pull batch of M smallest elements
            S_i, B_i = D.Pull()
            
            # Recursive call at lower level
            B_i_prime, U_i = self.bmssp(l - 1, B_i, S_i)
            
            # Update completed set
            U.update(U_i)
            
            # Relax edges from newly completed vertices
            K = set()  # New discoveries to prepend
            for u in U_i:
                d_u = d_hat[u]
                neighbours = graph.get(u, [])
                if not neighbours:
                    continue
                    
                for v, weight in neighbours:
                    new_dist = d_u + weight
                    if new_dist <= d_hat[v]:
                        self.d_hat[v] = new_dist
                        self.pred[v] = u
                        
                        if new_dist < B:
                            if B_i <= new_dist < B:
                                # Insert into main structure
                                D.Insert(v, new_dist)
                            elif B_i_prime <= new_dist < B_i:
                                # Collect for batch prepend
                                K.add((v, new_dist))
            
            # Collect source vertices in boundary range
            for x in S_i:
                if B_i_prime <= d_hat[x] < B_i:
                    K.add((x, d_hat[x]))
            
            # Batch prepend discoveries
            D.BatchPrepend(list(K))

            # Check termination
            if len(U) >= limit:
                break
        
        # Add any remaining vertices from W below boundary
        final_B = min(B_i_prime, B)
        for w in W:
            if self.d_hat[w] < final_B:
                U.add(w)
        
        return final_B, U
    
    def solve_sssp(self, source: int) -> Tuple[List[float], List[int]]:
        """
        Solve Single-Source Shortest Path from given source.
        
        This is the main entry point. Initializes state and runs BMSSP
        from the maximum recursion level.
        
        Args:
            source: Source node (0-indexed).
        
        Returns:
            d_hat: List of shortest distances from source to each node.
                   d_hat[i] = inf if node i is unreachable.
            pred: List of predecessors for path reconstruction.
                  pred[i] = -1 if i is source or unreachable.
        
        Example:
            >>> solver = BMSSPShortestPath(edges, n_nodes=5)
            >>> distances, preds = solver.solve_sssp(source=0)
        
        Time Complexity: O(m log^(2/3) n)
        """
        # Reset state
        self.d_hat = [float('inf')] * self.n
        self.pred = [-1] * self.n
        self.d_hat[source] = 0

        # Run BMSSP from top level
        final_B, final_U = self.bmssp(self.l_max, float('inf'), {source})
        
        return self.d_hat, self.pred
