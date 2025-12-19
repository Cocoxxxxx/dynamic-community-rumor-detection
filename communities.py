import math
import random
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple

import networkx as nx
import numpy as np


def build_snapshots(
    follower_edges: List[Tuple[str, str]],
    interactions: List[Dict[str, Any]],
    window_hours: int = 6,
    include_follow_edges: bool = True,
    max_snapshots: int | None = None,
):
    """按给定窗口构建动态图快照，每个快照是一个无向图。"""
    if not interactions:
        return []

    timestamps = [it["timestamp"] for it in interactions]
    start_ts = min(timestamps)
    end_ts = max(timestamps)
    window_size = window_hours * 3600.0
    num_windows = int(math.ceil((end_ts - start_ts) / window_size))

    # 按时间窗口分组交互
    buckets: List[List[Dict[str, Any]]] = [[] for _ in range(num_windows)]
    for it in interactions:
        idx = int((it["timestamp"] - start_ts) // window_size)
        idx = max(0, min(num_windows - 1, idx))
        buckets[idx].append(it)

    snapshots: List[nx.Graph] = []
    for idx, bucket in enumerate(buckets):
        if max_snapshots is not None and idx >= max_snapshots:
            break
        G = nx.Graph()
        # 关注关系（静态）全部加入（可选）
        if include_follow_edges:
            for u, v in follower_edges:
                if u == v:
                    continue
                G.add_edge(u, v, edge_type="follow")

        # 交互边
        for it in bucket:
            u, v = it["source"], it["target"]
            if not u or not v or u == v:
                continue
            if G.has_edge(u, v):
                G[u][v]["weight"] = G[u][v].get("weight", 1.0) + 1.0
            else:
                G.add_edge(u, v, weight=1.0, edge_type=it["kind"])

        # 只保留有边的子图
        if G.number_of_edges() > 0:
            snapshots.append(G)

    return snapshots


def label_propagation(
    G: nx.Graph,
    initial_labels: Dict[str, Any] | None = None,
    max_iter: int = 20,
) -> Dict[str, Any]:
    """简单标签传播算法，可使用上一时刻的标签做初始化。"""
    labels: Dict[Any, Any] = {}
    for node in G.nodes():
        if initial_labels and node in initial_labels:
            labels[node] = initial_labels[node]
        else:
            labels[node] = node  # 初始每个节点自成一类

    for _ in range(max_iter):
        changed = 0
        nodes = list(G.nodes())
        random.shuffle(nodes)
        for v in nodes:
            neighbors = list(G.neighbors(v))
            if not neighbors:
                continue
            neighbor_labels = [labels[n] for n in neighbors]
            cnt = Counter(neighbor_labels)
            max_count = max(cnt.values())
            best = [lab for lab, c in cnt.items() if c == max_count]
            new_label = random.choice(best)
            if new_label != labels[v]:
                labels[v] = new_label
                changed += 1
        if changed == 0:
            break
    return labels


def labels_to_communities(labels: Dict[Any, Any]):
    comm_map: Dict[Any, set] = defaultdict(set)
    for node, lab in labels.items():
        comm_map[lab].add(node)
    return list(comm_map.values())


def run_dynamic_communities(
    snapshots: List[nx.Graph],
    base_max_iter: int = 20,
    inc_max_iter: int = 10,
):
    """运行基线（独立标签传播）和改进（增量初始化）动态社区发现。"""
    baseline_labels_seq = []
    incremental_labels_seq = []

    for i, G in enumerate(snapshots):
        print(
            f"  [动态社区] 基线快照 {i + 1}/{len(snapshots)}: "
            f"节点={G.number_of_nodes()}, 边={G.number_of_edges()}"
        )
        # 基线：每个快照独立标签传播
        base = label_propagation(G, initial_labels=None, max_iter=base_max_iter)
        baseline_labels_seq.append(base)

    prev: Dict[str, Any] | None = None
    for i, G in enumerate(snapshots):
        print(
            f"  [动态社区] 增量快照 {i + 1}/{len(snapshots)}: "
            f"节点={G.number_of_nodes()}, 边={G.number_of_edges()}"
        )
        inc = label_propagation(G, initial_labels=prev, max_iter=inc_max_iter)
        incremental_labels_seq.append(inc)
        prev = inc

    return baseline_labels_seq, incremental_labels_seq


def compute_dynamic_features(
    snapshots: List[nx.Graph],
    labels_seq: List[Dict[str, Any]],
) -> Dict[str, Dict[str, float]]:
    """根据动态社区结果为每个用户计算特征（出现次数/社区大小/社区变化次数）。"""
    user_feats: Dict[str, Dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )

    # 预先计算每个快照中每个社区的大小
    snapshot_comm_sizes: List[Dict[Any, int]] = []
    for labels in labels_seq:
        cnt = Counter(labels.values())
        snapshot_comm_sizes.append(cnt)

    all_users = set()
    for G in snapshots:
        all_users.update(G.nodes())

    num_snapshots = len(snapshots)

    for u in all_users:
        last_label: Any | None = None
        presence = 0
        changes = 0
        sizes: List[float] = []

        for t, labels in enumerate(labels_seq):
            if u not in labels:
                continue
            lab = labels[u]
            size = snapshot_comm_sizes[t].get(lab, 1)
            sizes.append(size)
            presence += 1
            if last_label is not None and lab != last_label:
                changes += 1
            last_label = lab

        if presence == 0:
            continue

        user_feats[u]["dyn_presence"] = presence
        user_feats[u]["dyn_presence_ratio"] = presence / num_snapshots
        user_feats[u]["dyn_comm_changes"] = changes
        user_feats[u]["dyn_avg_comm_size"] = float(np.mean(sizes)) if sizes else 0.0

    return user_feats


def compute_static_communities(
    follower_edges: List[Tuple[str, str]],
    interactions: List[Dict[str, Any]],
):
    """在整体静态图上做一次标签传播，得到静态社区及其特征。"""
    G = nx.Graph()
    for u, v in follower_edges:
        if u == v:
            continue
        G.add_edge(u, v, edge_type="follow")
    for it in interactions:
        u, v = it["source"], it["target"]
        if not u or not v or u == v:
            continue
        if G.has_edge(u, v):
            G[u][v]["weight"] = G[u][v].get("weight", 1.0) + 1.0
        else:
            G.add_edge(u, v, weight=1.0, edge_type=it["kind"])

    labels = label_propagation(G, initial_labels=None, max_iter=20)
    comm_sizes = Counter(labels.values())

    static_feats: Dict[str, Dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )

    for u in G.nodes():
        lab = labels[u]
        size = comm_sizes.get(lab, 1)
        # 社区内部度数
        internal_deg = 0
        for v in G.neighbors(u):
            if labels.get(v) == lab:
                internal_deg += 1

        static_feats[u]["static_comm_size"] = float(size)
        static_feats[u]["static_internal_degree"] = float(internal_deg)

    return static_feats, G


__all__ = [
    "build_snapshots",
    "label_propagation",
    "labels_to_communities",
    "run_dynamic_communities",
    "compute_dynamic_features",
    "compute_static_communities",
]
