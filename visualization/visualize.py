"""
visualize.py
============
Visualize recommendation paths using NetworkX and Matplotlib.

Generates graph visualizations showing:
- User → Item connections
- Recommendation paths with explanations
- Genre clusters

Usage:
    python -m visualization.visualize --user-id 1 --item-id 50
    python -m visualization.visualize --user-id 1 --full-graph
"""

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
from recommender.graph_recommender import GraphRecommender
from recommender.explainability import ExplainabilityEngine

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")

# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------
NODE_COLORS = {
    "user": "#4A90D9",      # blue
    "target_user": "#E74C3C",  # red
    "item": "#2ECC71",      # green
    "rec_item": "#F39C12",  # orange
    "genre": "#9B59B6",     # purple
}

EDGE_COLORS = {
    "RATED": "#7F8C8D",
    "SIMILAR_TO": "#3498DB",
    "BELONGS_TO": "#9B59B6",
    "EXPLANATION": "#E74C3C",
}


def build_recommendation_graph(
    user_id: int,
    top_n: int = 5,
) -> nx.DiGraph:
    """
    Build a NetworkX graph showing the recommendation subgraph for a user.
    Includes the user, their rated items, similar users, and recommended items.
    """
    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    G = nx.DiGraph()

    with driver.session() as session:
        # Add target user
        G.add_node(f"User:{user_id}", label=f"User {user_id}", node_type="target_user")

        # User's top-rated items (limit to 8 for readability)
        rated = session.run(
            """
            MATCH (u:User {userId: $uid})-[r:RATED]->(i:Item)
            WHERE r.rating >= 4
            RETURN i.itemId AS itemId, i.title AS title, r.rating AS rating
            ORDER BY r.rating DESC
            LIMIT 8
            """,
            uid=user_id,
        ).data()

        for r in rated:
            node_id = f"Item:{r['itemId']}"
            G.add_node(node_id, label=r["title"][:20], node_type="item")
            G.add_edge(f"User:{user_id}", node_id, rel_type="RATED", weight=r["rating"])

        # Similar users (top 3)
        similar = session.run(
            """
            MATCH (u:User {userId: $uid})-[s:SIMILAR_TO]-(other:User)
            RETURN other.userId AS userId, s.similarity AS sim
            ORDER BY s.similarity DESC
            LIMIT 3
            """,
            uid=user_id,
        ).data()

        for s in similar:
            node_id = f"User:{s['userId']}"
            G.add_node(node_id, label=f"User {s['userId']}", node_type="user")
            G.add_edge(
                f"User:{user_id}", node_id,
                rel_type="SIMILAR_TO", weight=s["sim"],
            )

            # Items rated by similar users (top 3 each)
            sim_rated = session.run(
                """
                MATCH (u:User {userId: $uid})-[r:RATED]->(i:Item)
                WHERE r.rating >= 4
                AND NOT EXISTS { MATCH (:User {userId: $srcUid})-[:RATED]->(i) }
                RETURN i.itemId AS itemId, i.title AS title, r.rating AS rating
                ORDER BY r.rating DESC
                LIMIT 3
                """,
                uid=s["userId"], srcUid=user_id,
            ).data()

            for r in sim_rated:
                node_id_item = f"Item:{r['itemId']}"
                G.add_node(node_id_item, label=r["title"][:20], node_type="rec_item")
                G.add_edge(node_id, node_id_item, rel_type="RATED", weight=r["rating"])

    driver.close()
    return G


def visualize_graph(G: nx.DiGraph, title: str = "Recommendation Graph", save_path: str | None = None):
    """Render a NetworkX graph with colour-coded nodes and edges."""
    fig, ax = plt.subplots(1, 1, figsize=(16, 12))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    pos = nx.spring_layout(G, k=2.5, iterations=50, seed=42)

    # Draw edges
    for edge_type, color in EDGE_COLORS.items():
        edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("rel_type") == edge_type]
        if edges:
            nx.draw_networkx_edges(
                G, pos, edgelist=edges, edge_color=color,
                arrows=True, arrowsize=15, alpha=0.7,
                connectionstyle="arc3,rad=0.1", ax=ax,
            )

    # Draw nodes
    for node_type, color in NODE_COLORS.items():
        nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") == node_type]
        if nodes:
            size = 800 if node_type == "target_user" else 500
            nx.draw_networkx_nodes(
                G, pos, nodelist=nodes, node_color=color,
                node_size=size, alpha=0.9, ax=ax,
            )

    # Labels
    labels = {n: d.get("label", n) for n, d in G.nodes(data=True)}
    nx.draw_networkx_labels(
        G, pos, labels, font_size=7, font_color="white",
        font_weight="bold", ax=ax,
    )

    # Legend
    legend_patches = [
        mpatches.Patch(color=NODE_COLORS["target_user"], label="Target User"),
        mpatches.Patch(color=NODE_COLORS["user"], label="Similar User"),
        mpatches.Patch(color=NODE_COLORS["item"], label="Rated Item"),
        mpatches.Patch(color=NODE_COLORS["rec_item"], label="Recommended Item"),
    ]
    ax.legend(
        handles=legend_patches, loc="upper left",
        fontsize=9, facecolor="#16213e", edgecolor="#555",
        labelcolor="white",
    )

    ax.set_title(title, fontsize=16, color="white", fontweight="bold", pad=20)
    ax.axis("off")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        logger.info("Graph saved to %s", save_path)
    else:
        plt.show()

    plt.close()


def visualize_explanation_paths(
    user_id: int,
    item_id: int,
    save_path: str | None = None,
):
    """
    Visualize explanation paths between a user and a specific item.
    """
    engine = ExplainabilityEngine()
    paths = engine.explain(user_id, item_id, max_paths=5)
    engine.close()

    G = nx.DiGraph()
    G.add_node(f"User:{user_id}", label=f"You (User {user_id})", node_type="target_user")
    G.add_node(f"Item:{item_id}", label=f"Recommended", node_type="rec_item")

    for i, path in enumerate(paths):
        for j, node_label in enumerate(path.nodes):
            node_id = f"path{i}:{j}:{node_label}"
            # Determine node type
            if "User" in node_label and str(user_id) in node_label:
                continue  # Skip, already added
            elif "User" in node_label:
                G.add_node(node_id, label=node_label[:25], node_type="user")
                if j == 0:
                    G.add_edge(f"User:{user_id}", node_id, rel_type="EXPLANATION")
            elif "Genre" in node_label:
                G.add_node(node_id, label=node_label[:25], node_type="genre")
            elif "Movie" in node_label or "Item" in node_label:
                if str(item_id) in node_label:
                    continue
                G.add_node(node_id, label=node_label[:25], node_type="item")

        # Connect path nodes
        prev = f"User:{user_id}"
        for j, node_label in enumerate(path.nodes[1:], 1):
            if str(user_id) in node_label:
                continue
            if str(item_id) in node_label:
                node_id = f"Item:{item_id}"
            else:
                node_id = f"path{i}:{j}:{node_label}"
            if prev != node_id:
                rel = path.relationships[j - 1] if j - 1 < len(path.relationships) else "EXPLANATION"
                G.add_edge(prev, node_id, rel_type=rel)
            prev = node_id

    title = f"Explanation Paths: User {user_id} → Item {item_id}"
    visualize_graph(G, title=title, save_path=save_path)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize recommendation graph")
    parser.add_argument("--user-id", type=int, required=True)
    parser.add_argument("--item-id", type=int, default=None)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--save", type=str, default=None, help="Save path for PNG")
    parser.add_argument("--full-graph", action="store_true")
    args = parser.parse_args()

    if args.item_id:
        visualize_explanation_paths(
            args.user_id, args.item_id,
            save_path=args.save or f"data/explanation_{args.user_id}_{args.item_id}.png",
        )
    else:
        G = build_recommendation_graph(args.user_id, top_n=args.top_n)
        visualize_graph(
            G,
            title=f"Recommendation Graph for User {args.user_id}",
            save_path=args.save or f"data/rec_graph_user_{args.user_id}.png",
        )
