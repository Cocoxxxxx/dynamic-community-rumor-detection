import os
import json
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Tuple


def parse_time(created_at: str) -> float:
    """Parse Twitter created_at string to POSIX timestamp.

    Example: Wed Jan 07 11:07:51 +0000 2015
    """
    dt = datetime.strptime(created_at, "%a %b %d %H:%M:%S %z %Y")
    return dt.timestamp()


def load_thread(thread_dir: str, event_name: str):
    """Load one thread: annotation, tweets, retweets, follower edges."""
    # 1) 注释信息（真假/谣言）
    annotation_path = os.path.join(thread_dir, "annotation.json")
    if not os.path.exists(annotation_path):
        return None

    with open(annotation_path, "r", encoding="utf-8") as f:
        annotation = json.load(f)

    is_rumour = str(annotation.get("is_rumour", "")).lower() == "rumour"
    misinformation = bool(annotation.get("misinformation", 0))

    # 2) 源推文与回复 / 转发
    source_dir = os.path.join(thread_dir, "source-tweets")
    reactions_dir = os.path.join(thread_dir, "reactions")
    retweets_path = os.path.join(thread_dir, "retweets.json")

    thread_id = os.path.basename(thread_dir)

    tweets = []

    # 源 tweet（只有一个 json）
    for fname in os.listdir(source_dir):
        if not fname.endswith(".json"):
            continue
        path = os.path.join(source_dir, fname)
        with open(path, "r", encoding="utf-8") as f:
            tw = json.load(f)
        tweets.append((tw, "source"))

    # 回复 tweets
    if os.path.exists(reactions_dir):
        for fname in os.listdir(reactions_dir):
            if not fname.endswith(".json"):
                continue
            path = os.path.join(reactions_dir, fname)
            with open(path, "r", encoding="utf-8") as f:
                tw = json.load(f)
            tweets.append((tw, "reaction"))

    # 转发 tweets，每行一个 JSON 对象
    if os.path.exists(retweets_path):
        with open(retweets_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    tw = json.loads(line)
                except json.JSONDecodeError:
                    continue
                tweets.append((tw, "retweet"))

    # 3) 关注关系
    follow_path = os.path.join(thread_dir, "who-follows-whom.dat")
    follower_edges: List[Tuple[str, str]] = []
    if os.path.exists(follow_path):
        with open(follow_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 2:
                    continue
                u, v = parts
                follower_edges.append((u, v))

    records: List[Dict[str, Any]] = []
    for tw, role in tweets:
        user = tw.get("user")
        if not user:
            continue
        user_id = str(user.get("id_str") or user.get("id"))
        tweet_id = str(tw.get("id_str") or tw.get("id"))
        created_at = tw.get("created_at")
        if not created_at:
            continue
        ts = parse_time(created_at)

        # 交互目标用户：回复对象或被转发对象
        target_user_id = None
        if "retweeted_status" in tw and tw["retweeted_status"].get("user"):
            target_user_id = str(
                tw["retweeted_status"]["user"].get("id_str")
                or tw["retweeted_status"]["user"].get("id")
            )
        elif tw.get("in_reply_to_user_id_str") or tw.get("in_reply_to_user_id"):
            target_user_id = str(
                tw.get("in_reply_to_user_id_str") or tw.get("in_reply_to_user_id")
            )

        is_misinfo_event = bool(is_rumour and misinformation)

        records.append(
            {
                "event": event_name,
                "thread_id": thread_id,
                "tweet_id": tweet_id,
                "user_id": user_id,
                "timestamp": ts,
                "role": role,
                "target_user_id": target_user_id,
                "is_misinfo_event": is_misinfo_event,
            }
        )

    return {
        "annotation": {
            "event": event_name,
            "thread_id": thread_id,
            "is_rumour": is_rumour,
            "misinformation": misinformation,
        },
        "tweets": records,
        "follower_edges": follower_edges,
    }


def load_pheme_en_threads(
    root: str,
    max_events: int | None = None,
    max_threads_per_event: int | None = None,
):
    """遍历 threads/en 下所有事件与线程，汇总 tweets 与关注边。

    可以通过 max_events / max_threads_per_event 只加载部分数据，加快实验速度。
    """
    threads_root = os.path.join(root, "threads", "en")
    all_tweets: List[Dict[str, Any]] = []
    all_follower_edges: set[Tuple[str, str]] = set()
    all_annotations: List[Dict[str, Any]] = []

    for e_idx, event_name in enumerate(sorted(os.listdir(threads_root))):
        if max_events is not None and e_idx >= max_events:
            break
        event_dir = os.path.join(threads_root, event_name)
        if not os.path.isdir(event_dir):
            continue

        for t_idx, thread_id in enumerate(sorted(os.listdir(event_dir))):
            if max_threads_per_event is not None and t_idx >= max_threads_per_event:
                break
            thread_dir = os.path.join(event_dir, thread_id)
            if not os.path.isdir(thread_dir):
                continue
            data = load_thread(thread_dir, event_name)
            if not data:
                continue
            all_annotations.append(data["annotation"])
            all_tweets.extend(data["tweets"])
            for u, v in data["follower_edges"]:
                all_follower_edges.add((u, v))

    return all_tweets, list(all_follower_edges), all_annotations


def build_user_stats(tweets: List[Dict[str, Any]]):
    """根据 tweet 记录统计每个用户的行为特征和虚假信息参与次数。"""
    user_stats: Dict[str, Dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )

    for rec in tweets:
        u = rec["user_id"]
        role = rec["role"]
        is_misinfo = rec["is_misinfo_event"]

        user_stats[u]["tweets_total"] += 1
        if is_misinfo:
            user_stats[u]["tweets_misinfo"] += 1

        if role == "retweet":
            user_stats[u]["retweets_total"] += 1
            if is_misinfo:
                user_stats[u]["retweets_misinfo"] += 1
        elif role == "reaction":
            user_stats[u]["replies_total"] += 1
            if is_misinfo:
                user_stats[u]["replies_misinfo"] += 1

    return user_stats


def build_interactions(tweets: List[Dict[str, Any]]):
    """构建用户交互边（回复/转发），带时间戳与是否为虚假事件。"""
    interactions: List[Dict[str, Any]] = []
    for rec in tweets:
        u = rec["user_id"]
        v = rec["target_user_id"]
        if not v:
            continue
        interactions.append(
            {
                "source": u,
                "target": v,
                "timestamp": rec["timestamp"],
                "kind": rec["role"],
                "is_misinfo_event": rec["is_misinfo_event"],
            }
        )
    return interactions


__all__ = [
    "parse_time",
    "load_thread",
    "load_pheme_en_threads",
    "build_user_stats",
    "build_interactions",
]
