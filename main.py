import os

import networkx as nx

from data_loading import (
    build_interactions,
    build_user_stats,
    load_pheme_en_threads,
)
from communities import (
    build_snapshots,
    compute_dynamic_features,
    compute_static_communities,
    run_dynamic_communities,
)
from features import build_feature_table
from models import evaluate_with_feature_sets

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__)))
PHEME_ROOT = os.path.join(PROJECT_ROOT, "dataset", "pheme-rumour-scheme-dataset")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

# 为了调试和加快实验，可以开启快速模式，只处理部分数据并减少计算量
FAST_MODE = False


def main() -> None:
    if not os.path.exists(PHEME_ROOT):
        raise RuntimeError(f"PHEME 数据集路径不存在: {PHEME_ROOT}")

    print(f"使用数据集根目录: {PHEME_ROOT}")
    if FAST_MODE:
        print("⚡ 当前处于 FAST_MODE（快速模式）：")
        print("   - 只加载部分事件/线程")
        print("   - 动态社区减少迭代次数")
        print("   - 动态快照中不加入关注边，只保留交互边")

    # 参数设置：快速模式 vs 全量模式
    if FAST_MODE:
        max_events = 2
        max_threads_per_event = 50
        window_hours = 24
        include_follow_edges = False
        max_snapshots = 20
        base_max_iter = 5
        inc_max_iter = 5
    else:
        max_events = None
        max_threads_per_event = None
        window_hours = 6
        # 为避免内存爆炸，动态图快照中不再重复加入所有关注边，
        # 只在静态社区构建时使用关注关系；动态图只基于交互边。
        include_follow_edges = False
        max_snapshots = None
        base_max_iter = 20
        inc_max_iter = 10

    print("1) 读取推文与关注关系...")
    tweets, follower_edges, annotations = load_pheme_en_threads(
        PHEME_ROOT,
        max_events=max_events,
        max_threads_per_event=max_threads_per_event,
    )
    print(f"总推文数: {len(tweets)}")
    print(f"关注边数: {len(follower_edges)}")
    print(f"线程注释数: {len(annotations)}")

    print("2) 统计用户行为特征...")
    user_stats = build_user_stats(tweets)
    print(f"用户数（行为统计）: {len(user_stats)}")

    print("3) 构建交互边与动态图快照...")
    interactions = build_interactions(tweets)
    print(f"交互边数: {len(interactions)}")
    snapshots = build_snapshots(
        follower_edges,
        interactions,
        window_hours=window_hours,
        include_follow_edges=include_follow_edges,
        max_snapshots=max_snapshots,
    )
    print(f"动态图快照数: {len(snapshots)}")

    print("4) 运行动态社区发现（基线 vs 增量）...")
    baseline_seq, incremental_seq = run_dynamic_communities(
        snapshots,
        base_max_iter=base_max_iter,
        inc_max_iter=inc_max_iter,
    )

    print("5) 计算静态社区特征...")
    static_feats, static_graph = compute_static_communities(
        follower_edges, interactions
    )
    print(f"具有静态社区特征的用户数: {len(static_feats)}")

    print("6) 计算动态社区特征（使用改进的增量结果）...")
    dyn_feats_inc = compute_dynamic_features(snapshots, incremental_seq)
    print(f"具有动态社区特征的用户数（增量）: {len(dyn_feats_inc)}")

    print("   同时计算基线动态社区特征（每个快照独立标签传播）...")
    dyn_feats_base = compute_dynamic_features(snapshots, baseline_seq)
    print(f"具有动态社区特征的用户数（基线）: {len(dyn_feats_base)}")

    print("7) 构建关注网络（有向图）...")
    G_follow = nx.DiGraph()
    G_follow.add_edges_from(follower_edges)

    print("8) 合并特征并构造虚假信息传播者标签（基线动态社区）...")
    df_base, y = build_feature_table(
        user_stats,
        static_feats,
        dyn_feats_base,
        follower_graph=G_follow,
        min_misinfo_interactions=2,
    )
    print(f"最终可用用户数: {len(df_base)}")
    print(f"正类（虚假信息传播者）数量: {int(y.sum())}")

    print("9) 使用不同特征配置训练并评估分类模型（基线动态社区）...")
    evaluate_with_feature_sets(
        df_base,
        y,
        title_prefix="baseline_dynamic",
        save_dir=OUTPUT_DIR,
    )

    print("\n" + "#" * 80)
    print("使用增量动态社区特征重新构造特征并评估...")

    df_inc, _ = build_feature_table(
        user_stats,
        static_feats,
        dyn_feats_inc,
        follower_graph=G_follow,
        min_misinfo_interactions=2,
    )
    print(f"最终可用用户数（增量）: {len(df_inc)}")
    print(f"正类（虚假信息传播者）数量: {int(y.sum())}")

    print("10) 使用不同特征配置训练并评估分类模型（增量动态社区）...")
    evaluate_with_feature_sets(
        df_inc,
        y,
        title_prefix="incremental_dynamic",
        save_dir=OUTPUT_DIR,
    )


if __name__ == "__main__":
    main()
