from collections import defaultdict
from typing import Any, Dict, List, Tuple

import networkx as nx
import pandas as pd


def build_feature_table(
    user_stats: Dict[str, Dict[str, float]],
    static_feats: Dict[str, Dict[str, float]],
    dyn_feats: Dict[str, Dict[str, float]],
    follower_graph: nx.DiGraph,
    min_misinfo_interactions: int = 2,
) -> tuple[pd.DataFrame, pd.Series]:
    """合并各类特征，并构造用户级标签（虚假信息传播者）。"""
    all_users = set(user_stats.keys()) | set(static_feats.keys()) | set(
        dyn_feats.keys()
    )

    rows: List[Dict[str, Any]] = []
    labels: List[int] = []
    for u in all_users:
        us = user_stats.get(u, {})
        sf = static_feats.get(u, {})
        df = dyn_feats.get(u, {})

        tweets_total = us.get("tweets_total", 0.0)
        tweets_misinfo = us.get("tweets_misinfo", 0.0)
        retweets_total = us.get("retweets_total", 0.0)
        retweets_misinfo = us.get("retweets_misinfo", 0.0)

        replies_total = us.get("replies_total", 0.0)
        replies_misinfo = us.get("replies_misinfo", 0.0)

        misinfo_interactions = tweets_misinfo + retweets_misinfo + replies_misinfo

        # NetworkX 不同版本中 in_degree/out_degree 返回的是视图对象，需通过下标取具体数值
        try:
            in_deg = follower_graph.in_degree[u]
        except Exception:
            in_deg = 0
        try:
            out_deg = follower_graph.out_degree[u]
        except Exception:
            out_deg = 0

        row = {
            "user_id": u,
            "tweets_total": tweets_total,
            "tweets_misinfo_ratio": (
                tweets_misinfo / tweets_total if tweets_total > 0 else 0.0
            ),
            "retweets_total": retweets_total,
            "retweets_misinfo_ratio": (
                retweets_misinfo / retweets_total if retweets_total > 0 else 0.0
            ),
            "replies_total": replies_total,
            "replies_misinfo_ratio": (
                replies_misinfo / replies_total if replies_total > 0 else 0.0
            ),
            "follow_in_degree": float(in_deg),
            "follow_out_degree": float(out_deg),
            # 静态社区特征
            "static_comm_size": sf.get("static_comm_size", 0.0),
            "static_internal_degree": sf.get("static_internal_degree", 0.0),
            # 动态社区特征
            "dyn_presence": df.get("dyn_presence", 0.0),
            "dyn_presence_ratio": df.get("dyn_presence_ratio", 0.0),
            "dyn_comm_changes": df.get("dyn_comm_changes", 0.0),
            "dyn_avg_comm_size": df.get("dyn_avg_comm_size", 0.0),
        }

        label = 1 if misinfo_interactions >= min_misinfo_interactions else 0
        rows.append(row)
        labels.append(label)

    df = pd.DataFrame(rows)
    y = pd.Series(labels, index=df.index, name="label")
    return df, y


__all__ = ["build_feature_table"]
