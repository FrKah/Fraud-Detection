"""
Core computational tools and anomaly detection algorithms for 02807 Final Project.
Includes scalable ports of team course methods (K-Means, CURE, A-Priori/PCY/SON,
indexed Numba Random-Hyperplane LSH-kNN) and beyond-course methods (from-scratch
Isolation Forest, Extended Isolation Forest, and LSH-Graph Personalized PageRank).
"""

import math
import random
from collections import Counter
from itertools import combinations

import numpy as np
from numba import njit, prange
from scipy import sparse


# =============================================================================
# 1. Scalable Custom K-Means (adapted from Person 1 - Francisco)
# =============================================================================
def kmeans_pp_init(X, k, rng):
    """K-Means++ centroid initialization (avoids poor random starts at scale)."""
    n, d = X.shape
    centroids = np.empty((k, d), dtype=np.float64)
    idx0 = rng.integers(0, n)
    centroids[0] = X[idx0]
    min_d2 = np.sum((X - centroids[0]) ** 2, axis=1)
    for c in range(1, k):
        probs = min_d2 / np.maximum(min_d2.sum(), 1e-12)
        idx = rng.choice(n, p=probs)
        centroids[c] = X[idx]
        d2 = np.sum((X - centroids[c]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    return centroids


def custom_kmeans_scalable(X, k, max_iters=100, tol=1e-4, seed=42, init="k-means++"):
    """Memory-safe vectorized Lloyd K-Means using ||x||^2 + ||c||^2 - 2 x.c."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    n, d = X.shape
    rng = np.random.default_rng(seed)
    if init == "k-means++":
        centroids = kmeans_pp_init(X, k, rng)
    else:
        centroids = X[rng.choice(n, size=k, replace=False)].copy()

    x_norm2 = np.sum(X * X, axis=1, keepdims=True)
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(max_iters):
        c_norm2 = np.sum(centroids * centroids, axis=1)[None, :]
        d2 = np.maximum(x_norm2 + c_norm2 - 2.0 * (X @ centroids.T), 0.0)
        new_labels = np.argmin(d2, axis=1)
        new_centroids = centroids.copy()
        for i in range(k):
            mask = new_labels == i
            if np.any(mask):
                new_centroids[i] = X[mask].mean(axis=0)
        shift = np.max(np.abs(new_centroids - centroids))
        centroids = new_centroids
        labels = new_labels
        if shift < tol:
            break
    return labels, centroids


def kmeans_nearest_dist(X, centroids):
    """Return (nearest_cluster, euclidean_distance_to_nearest_centroid)."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    x_norm2 = np.sum(X * X, axis=1, keepdims=True)
    c_norm2 = np.sum(centroids * centroids, axis=1)[None, :]
    d2 = np.maximum(x_norm2 + c_norm2 - 2.0 * (X @ centroids.T), 0.0)
    labels = np.argmin(d2, axis=1)
    dists = np.sqrt(d2[np.arange(len(X)), labels])
    return labels, dists


# =============================================================================
# 2. CURE Clustering (adapted from Person 2 - Nicolas, extended to out-of-sample)
# =============================================================================
def fit_cure_representatives(X_sample, n_clusters=8, n_reps=10, shrink=0.5, seed=42):
    """
    Fit CURE-style clusters on a reproducible subsample via Ward initialization
    + scattered representative points shrunk toward each cluster centroid.
    Returns list of (cluster_id, rep_points_array).
    """
    from sklearn.cluster import AgglomerativeClustering

    labels = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward").fit_predict(X_sample)
    reps_all = []
    rep_cluster_ids = []
    for cid in range(n_clusters):
        pts = X_sample[labels == cid]
        if len(pts) == 0:
            continue
        centroid = pts.mean(axis=0)
        if len(pts) <= n_reps:
            chosen = pts.copy()
        else:
            # Farthest-point selection starting from point farthest from centroid (Guha et al., 1998)
            d_cent = np.linalg.norm(pts - centroid, axis=1)
            chosen_idx = [int(np.argmax(d_cent))]
            min_d = np.linalg.norm(pts - pts[chosen_idx[0]], axis=1)
            for _ in range(1, n_reps):
                nxt = int(np.argmax(min_d))
                chosen_idx.append(nxt)
                min_d = np.minimum(min_d, np.linalg.norm(pts - pts[nxt], axis=1))
            chosen = pts[chosen_idx]
        # Shrink representatives toward centroid
        shrunk = chosen + shrink * (centroid - chosen)
        reps_all.append(shrunk)
        rep_cluster_ids.extend([cid] * len(shrunk))
    return np.vstack(reps_all), np.array(rep_cluster_ids, dtype=np.int64), labels


def score_cure_out_of_sample(X, rep_points, rep_cluster_ids, batch_size=20000):
    """Assign each point to its nearest CURE representative and return distance score."""
    n = len(X)
    labels = np.empty(n, dtype=np.int64)
    dists = np.empty(n, dtype=np.float64)
    r_norm2 = np.sum(rep_points * rep_points, axis=1)[None, :]
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        Xb = X[s:e]
        x_norm2 = np.sum(Xb * Xb, axis=1, keepdims=True)
        d2 = np.maximum(x_norm2 + r_norm2 - 2.0 * (Xb @ rep_points.T), 0.0)
        best_r = np.argmin(d2, axis=1)
        labels[s:e] = rep_cluster_ids[best_r]
        dists[s:e] = np.sqrt(d2[np.arange(e - s), best_r])
    return labels, dists


# =============================================================================
# 3. Frequent Itemsets: A-Priori, PCY, Multistage, Multihash, SON (Person 3 - David)
# =============================================================================
def count_pairs(baskets, freq_items, is_candidate=lambda pair: True):
    counts = Counter()
    for b in baskets:
        filt = [i for i in b if i in freq_items]
        if len(filt) >= 2:
            counts.update(p for p in combinations(filt, 2) if is_candidate(p))
    return counts


def apriori_pairs(baskets, min_count):
    item_counts = Counter(i for b in baskets for i in b)
    freq = {i for i, c in item_counts.items() if c >= min_count}
    pairs = count_pairs(baskets, freq)
    return {p: c for p, c in pairs.items() if c >= min_count}, len(freq) * (len(freq) - 1) // 2


def make_hash(n_buckets, seed):
    mask = (1 << 64) - 1
    offset = (seed * 0x9E3779B97F4A7C15) & mask

    def h(i, j):
        x = (((i << 32) | j) + offset) & mask
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        return (x ^ (x >> 31)) % n_buckets

    return h


def pcy_pairs(baskets, min_count, n_buckets=1000, variant="pcy", seed=0):
    size = n_buckets // 2 if variant == "multihash" else n_buckets
    hashes = [make_hash(size, seed), make_hash(size, seed + 1)]
    n_tables = 2 if variant == "multihash" else 1

    item_counts = Counter()
    tables = [[0] * size for _ in range(n_tables)]
    for b in baskets:
        item_counts.update(b)
        if len(b) >= 2:
            for p in combinations(b, 2):
                for t in range(n_tables):
                    tables[t][hashes[t](*p)] += 1
    freq = {i for i, c in item_counts.items() if c >= min_count}
    bitmaps = [[c >= min_count for c in table] for table in tables]

    if variant == "multistage":
        second = [0] * size
        for b in baskets:
            filt = [i for i in b if i in freq]
            if len(filt) >= 2:
                for p in combinations(filt, 2):
                    if bitmaps[0][hashes[0](*p)]:
                        second[hashes[1](*p)] += 1
        bitmaps.append([c >= min_count for c in second])

    is_candidate = lambda p: all(bm[hashes[t](*p)] for t, bm in enumerate(bitmaps))
    pairs = count_pairs(baskets, freq, is_candidate)
    n_candidates = sum(map(is_candidate, combinations(sorted(freq), 2)))
    return {p: c for p, c in pairs.items() if c >= min_count}, n_candidates


def apriori_candidates(level, k):
    prev = sorted(level)
    out = set()
    for x in range(len(prev)):
        for y in range(x + 1, len(prev)):
            a, b = prev[x], prev[y]
            if a[:-1] != b[:-1]:
                break
            cand = a + (b[-1],)
            if all(s in level for s in combinations(cand, k - 1)):
                out.add(cand)
    return out


def apriori(baskets, min_count, pair_method=apriori_pairs, max_k=4, **kwargs):
    item_counts = Counter(i for b in baskets for i in b)
    result = {(i,): c for i, c in item_counts.items() if c >= min_count}
    freq = {i for (i,) in result}
    level, k = pair_method(baskets, min_count, **kwargs)[0], 2
    while level and k <= max_k:
        result.update(level)
        if k == max_k:
            break
        k += 1
        cands = apriori_candidates(level, k)
        if not cands:
            break
        counts = Counter()
        for b in baskets:
            filt = [i for i in b if i in freq]
            if len(filt) >= k:
                counts.update(c for c in combinations(filt, k) if c in cands)
        level = {s: c for s, c in counts.items() if c >= min_count}
    return result


def son_apriori(baskets, minsup, n_chunks=4, seed=0, max_k=3):
    shuffled = baskets[:]
    random.Random(seed).shuffle(shuffled)
    size = math.ceil(len(shuffled) / n_chunks)
    cands = set()
    for start in range(0, len(shuffled), size):
        chunk = shuffled[start : start + size]
        cands |= set(apriori(chunk, math.ceil(minsup * len(chunk)), max_k=max_k))
    if not cands:
        return {}, 0
    k_max = max(len(c) for c in cands)
    counts = Counter()
    for b in baskets:
        for k in range(1, min(k_max, len(b)) + 1):
            for c in combinations(b, k):
                if c in cands:
                    counts[c] += 1
    mc = math.ceil(minsup * len(baskets))
    return {c: cnt for c, cnt in counts.items() if cnt >= mc}, len(cands)


# =============================================================================
# 4. Indexed Scalable Random-Hyperplane LSH-kNN (upgraded from Person 5 - Frederic)
# =============================================================================
class ScalableRandomHyperplaneLSH:
    """
    Random-hyperplane LSH (cosine family) using CSR inverted bucket indices.
    Unlike M @ M.T materialization (which blows up O(N * avg_cand) RAM at N=284k),
    this stores only O(b * N_train) integers and queries in parallel via Numba.
    """

    def __init__(self, n_tables=12, n_planes=12, seed=42):
        self.n_tables = n_tables
        self.n_planes = n_planes
        self.seed = seed

    def fit(self, X_train):
        X_train = np.ascontiguousarray(X_train, dtype=np.float64)
        self.X_train = X_train
        n, d = X_train.shape
        rng = np.random.default_rng(self.seed)
        self.planes = rng.normal(size=(self.n_tables, d, self.n_planes))
        self.pow2 = (1 << np.arange(self.n_planes, dtype=np.int64))
        n_buckets = 1 << self.n_planes

        # Build CSR inverted index per table: shape (n_tables, n_buckets + 1) and (n_tables, n)
        self.indptrs = np.zeros((self.n_tables, n_buckets + 1), dtype=np.int64)
        self.indices = np.empty((self.n_tables, n), dtype=np.int64)
        for t in range(self.n_tables):
            bits = (X_train @ self.planes[t]) > 0
            keys = bits @ self.pow2
            counts = np.bincount(keys, minlength=n_buckets)
            self.indptrs[t, 1:] = np.cumsum(counts)
            order = np.argsort(keys, kind="mergesort")
            self.indices[t] = order
        return self

    def query_knn(self, X_query, k=10, exclude_self=False, max_candidates_per_query=8000):
        X_query = np.ascontiguousarray(X_query, dtype=np.float64)
        nq = len(X_query)
        q_keys = np.empty((self.n_tables, nq), dtype=np.int64)
        for t in range(self.n_tables):
            bits = (X_query @ self.planes[t]) > 0
            q_keys[t] = bits @ self.pow2

        scores, neighbours, cand_counts = _numba_lsh_query_knn(
            self.X_train,
            X_query,
            q_keys,
            self.indptrs,
            self.indices,
            k,
            exclude_self,
            max_candidates_per_query,
        )
        # Replace inf (too few candidates = extremely isolated) with max finite score
        finite_mask = np.isfinite(scores)
        if np.any(~finite_mask) and np.any(finite_mask):
            scores[~finite_mask] = scores[finite_mask].max()
        return scores, neighbours, cand_counts


@njit(parallel=True)
def _numba_lsh_query_knn(X_train, X_query, q_keys, indptrs, indices, k, exclude_self, max_cands):
    n_tables = q_keys.shape[0]
    nq = X_query.shape[0]
    n_train = X_train.shape[0]
    d = X_train.shape[1]

    scores = np.full(nq, np.inf, dtype=np.float64)
    neighbours = np.full((nq, k), -1, dtype=np.int64)
    cand_counts = np.zeros(nq, dtype=np.int64)

    # Chunk across threads with per-query fixed buffer for O(1)-like deduplication via open addressing
    # Hash table size = power of 2 >= 2 * max_cands
    ht_size = 1
    while ht_size < 2 * max_cands:
        ht_size <<= 1
    ht_mask = ht_size - 1

    for i in prange(nq):
        ht = np.full(ht_size, -1, dtype=np.int64)
        cands = np.empty(max_cands, dtype=np.int64)
        n_c = 0

        for t in range(n_tables):
            key = q_keys[t, i]
            start = indptrs[t, key]
            end = indptrs[t, key + 1]
            for pos in range(start, end):
                idx = indices[t, pos]
                if exclude_self and idx == i:
                    continue
                # Insert into open-addressed hash table for fast dedup
                slot = (idx * 2654435761) & ht_mask
                found = False
                while ht[slot] != -1:
                    if ht[slot] == idx:
                        found = True
                        break
                    slot = (slot + 1) & ht_mask
                if not found:
                    ht[slot] = idx
                    if n_c < max_cands:
                        cands[n_c] = idx
                        n_c += 1
                    else:
                        break
            if n_c >= max_cands:
                break

        cand_counts[i] = n_c
        if n_c == 0:
            continue

        # Maintain top-k smallest distances via simple insertion into length-k sorted array (k=10 is tiny!)
        top_d = np.full(k, np.inf, dtype=np.float64)
        top_idx = np.full(k, -1, dtype=np.int64)
        worst = np.inf

        for c in range(n_c):
            tr_idx = cands[c]
            s = 0.0
            for j in range(d):
                diff = X_train[tr_idx, j] - X_query[i, j]
                s += diff * diff
            if s < worst:
                # insert into top_d (store squared dist during scan, sqrt at end)
                pos_ins = k - 1
                while pos_ins > 0 and s < top_d[pos_ins - 1]:
                    top_d[pos_ins] = top_d[pos_ins - 1]
                    top_idx[pos_ins] = top_idx[pos_ins - 1]
                    pos_ins -= 1
                top_d[pos_ins] = s
                top_idx[pos_ins] = tr_idx
                worst = top_d[k - 1]

        neighbours[i] = top_idx
        if n_c >= k:
            sum_d = 0.0
            for m in range(k):
                sum_d += math.sqrt(top_d[m])
            scores[i] = sum_d / k
        elif n_c > 0:
            # Isolated point with fewer than k candidates stays inf (flagged max anomaly)
            pass

    return scores, neighbours, cand_counts


# =============================================================================
# 5. From-Scratch Isolation Forest & Extended Isolation Forest (Person 4 - Frederik)
# =============================================================================
def _c_factor(m):
    """Average path length of unsuccessful search in a BST of size m (Liu et al., 2008)."""
    if m <= 1:
        return 0.0
    if m == 2:
        return 1.0
    return 2.0 * (math.log(m - 1.0) + 0.5772156649015329) - 2.0 * (m - 1.0) / m


@njit(parallel=True)
def _numba_score_axis_forest(X, left_arr, right_arr, feat_arr, thresh_arr, leaf_val_arr, roots):
    n = X.shape[0]
    n_trees = roots.shape[0]
    avg_h = np.empty(n, dtype=np.float64)
    for i in prange(n):
        tot = 0.0
        for t in range(n_trees):
            node = roots[t]
            while feat_arr[node] >= 0:
                if X[i, feat_arr[node]] < thresh_arr[node]:
                    node = left_arr[node]
                else:
                    node = right_arr[node]
            tot += leaf_val_arr[node]
        avg_h[i] = tot / n_trees
    return avg_h


@njit(parallel=True)
def _numba_score_plane_forest(X, left_arr, right_arr, w_arr, thresh_arr, leaf_val_arr, is_leaf_arr, roots):
    n = X.shape[0]
    d = X.shape[1]
    n_trees = roots.shape[0]
    avg_h = np.empty(n, dtype=np.float64)
    for i in prange(n):
        tot = 0.0
        for t in range(n_trees):
            node = roots[t]
            while not is_leaf_arr[node]:
                dot = 0.0
                for j in range(d):
                    dot += X[i, j] * w_arr[node, j]
                if dot < thresh_arr[node]:
                    node = left_arr[node]
                else:
                    node = right_arr[node]
            tot += leaf_val_arr[node]
        avg_h[i] = tot / n_trees
    return avg_h


class CustomIsolationForest:
    """
    Unified from-scratch implementation of:
      - Standard Isolation Forest (Liu et al., 2008): extension_level = 0 (axis-aligned splits)
      - Extended Isolation Forest (Hariri et al., 2021): extension_level = k in [1..d-1]
        (random hyperplane splits with k+1 active dimensions; k=d-1 gives full oblique hyperplanes).

    Compiled flat-array traversal in Numba for fair apples-to-apples timing against Numba LSH-kNN.
    Training complexity: O(n_trees * psi * log(psi)) [independent of N!]
    Scoring complexity:  O(N * n_trees * log(psi))   [linear in N!]
    """

    def __init__(self, n_trees=200, max_samples=256, extension_level=0, seed=42):
        self.n_trees = n_trees
        self.max_samples = max_samples
        self.extension_level = extension_level
        self.seed = seed

    def fit(self, X):
        X = np.ascontiguousarray(X, dtype=np.float64)
        n, d = X.shape
        self.d_ = d
        self.psi_ = min(self.max_samples, n)
        self.max_height_ = int(math.ceil(math.log2(max(self.psi_, 2))))
        self.c_psi_ = _c_factor(self.psi_)
        self.ext_ = min(self.extension_level, d - 1)

        rng = np.random.default_rng(self.seed)
        left_list, right_list, feat_list, thresh_list, leaf_list, is_leaf_list = [], [], [], [], [], []
        w_list = []
        roots = np.empty(self.n_trees, dtype=np.int64)

        def build(sub, depth):
            node_id = len(left_list)
            left_list.append(-1)
            right_list.append(-1)
            feat_list.append(-1)
            thresh_list.append(0.0)
            leaf_list.append(0.0)
            is_leaf_list.append(True)
            if self.ext_ > 0:
                w_list.append(np.zeros(d, dtype=np.float64))

            m = len(sub)
            if m <= 1 or depth >= self.max_height_:
                leaf_list[node_id] = depth + _c_factor(m)
                return node_id

            if self.ext_ == 0:
                feat = int(rng.integers(0, d))
                col = sub[:, feat]
                mn, mx = float(col.min()), float(col.max())
                if mx - mn < 1e-12:
                    leaf_list[node_id] = depth + _c_factor(m)
                    return node_id
                thresh = float(rng.uniform(mn, mx))
                mask = col < thresh
                feat_list[node_id] = feat
                thresh_list[node_id] = thresh
                is_leaf_list[node_id] = False
                left_list[node_id] = build(sub[mask], depth + 1)
                right_list[node_id] = build(sub[~mask], depth + 1)
                return node_id
            else:
                w = rng.normal(size=d)
                n_zero = (d - 1) - self.ext_
                if n_zero > 0:
                    w[rng.choice(d, size=n_zero, replace=False)] = 0.0
                proj = sub @ w
                mn, mx = float(proj.min()), float(proj.max())
                if mx - mn < 1e-12:
                    leaf_list[node_id] = depth + _c_factor(m)
                    return node_id
                thresh = float(rng.uniform(mn, mx))
                mask = proj < thresh
                w_list[node_id] = w
                thresh_list[node_id] = thresh
                is_leaf_list[node_id] = False
                left_list[node_id] = build(sub[mask], depth + 1)
                right_list[node_id] = build(sub[~mask], depth + 1)
                return node_id

        for t in range(self.n_trees):
            sub_idx = rng.choice(n, size=self.psi_, replace=False)
            roots[t] = build(X[sub_idx], 0)

        self.roots_ = roots
        self.left_ = np.array(left_list, dtype=np.int64)
        self.right_ = np.array(right_list, dtype=np.int64)
        self.feat_ = np.array(feat_list, dtype=np.int64)
        self.thresh_ = np.array(thresh_list, dtype=np.float64)
        self.leaf_ = np.array(leaf_list, dtype=np.float64)
        self.is_leaf_ = np.array(is_leaf_list, dtype=np.bool_)
        self.w_ = np.ascontiguousarray(np.vstack(w_list), dtype=np.float64) if self.ext_ > 0 else None
        return self

    def anomaly_score(self, X):
        """Return Liu et al. anomaly score s(x) in (0, 1]; higher = more anomalous."""
        X = np.ascontiguousarray(X, dtype=np.float64)
        if self.ext_ == 0:
            avg_h = _numba_score_axis_forest(
                X, self.left_, self.right_, self.feat_, self.thresh_, self.leaf_, self.roots_
            )
        else:
            avg_h = _numba_score_plane_forest(
                X, self.left_, self.right_, self.w_, self.thresh_, self.leaf_, self.is_leaf_, self.roots_
            )
        return np.power(2.0, -avg_h / self.c_psi_)
