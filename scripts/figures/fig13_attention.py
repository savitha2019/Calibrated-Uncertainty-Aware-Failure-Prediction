#!/usr/bin/env python3
"""Figure 13: Spatial Graph Attention Map (GAT Upstream Sensor Influence).

Passes a congestion-onset window through the trained GAT-LSTM model with return_attention=True.
Plots the local sensor subgraph around a target sensor (highlighted in gold),
drawing directed edges to top-k upstream sensors with width proportional to attention weights.
"""

import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import torch
import networkx as nx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eda"))
from _style import apply_style, PALETTE

apply_style()


def main():
    ckpt_path = "results/models/traffic/seed0_m0.pt"
    graph_path = "data/processed/metr-la/graph.npz"
    val_path = "data/processed/metr-la/val.npz"

    if not os.path.exists(ckpt_path) or not os.path.exists(graph_path):
        print("Missing model or graph data for attention plot", file=sys.stderr)
        sys.exit(1)

    graph_data = np.load(graph_path)
    edge_index = torch.from_numpy(graph_data["edge_index"]).long()
    edge_weight = torch.from_numpy(graph_data["edge_weight"]).float()
    num_nodes = int(edge_index.max().item() + 1)

    # Load model
    from cufp.models.gat_lstm import GATLSTMQuantile
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model_state", ckpt)

    model = GATLSTMQuantile(
        in_channels=1,
        gat_hidden=64,
        gat_heads=8,
        lstm_hidden=256,
        lstm_layers=2,
        out_steps=12,
        quantiles=5,
    )
    model.load_state_dict(state_dict)
    model.eval()

    # Load a sample window
    val_data = np.load(val_path)
    x_sample = torch.from_numpy(val_data["x"][:1]).float()  # (1, 12, N, 1)

    with torch.no_grad():
        _, (attn_edges, alpha) = model(x_sample, edge_index, edge_weight, return_attention=True)

    # Average attention across the 8 heads
    alpha_mean = alpha.mean(dim=1).numpy()  # shape (E_batched,)
    edges_np = attn_edges.numpy()

    # Target sensor node
    target_node = 42

    # Map edges landing on target_node
    # in PyG GAT, edges are (src, dst)
    incoming = []
    for idx in range(edges_np.shape[1]):
        src = int(edges_np[0, idx]) % num_nodes
        dst = int(edges_np[1, idx]) % num_nodes
        if dst == target_node and src != target_node:
            incoming.append((src, float(alpha_mean[idx])))

    # Sort upstream sensors by attention weight (top k=7)
    incoming = sorted(incoming, key=lambda item: item[1], reverse=True)[:7]

    # Build NetworkX DiGraph
    G = nx.DiGraph()
    G.add_node(target_node, label=f"Target Sensor #{target_node}\n(Congested Node)")

    top_upstream = []
    for src, w in incoming:
        top_upstream.append(src)
        G.add_node(src, label=f"Sensor #{src}")
        G.add_edge(src, target_node, weight=w)

    # Spring layout for clear spatial separation
    pos = nx.spring_layout(G, seed=42, k=1.2)

    fig, ax = plt.subplots(figsize=(9, 7))

    # Node colors
    node_colors = []
    node_sizes = []
    for node in G.nodes():
        if node == target_node:
            node_colors.append(PALETTE[7])  # wine
            node_sizes.append(1800)
        else:
            node_colors.append(PALETTE[1])  # cyan
            node_sizes.append(1000)

    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        edgecolors="black",
        linewidths=1.5
    )

    # Draw edges with width proportional to attention weight
    weights = [G[u][v]["weight"] for u, v in G.edges()]
    max_w = max(weights) if weights else 1.0
    scaled_widths = [1.0 + 6.0 * (w / max_w) for w in weights]

    nx.draw_networkx_edges(
        G, pos, ax=ax,
        width=scaled_widths,
        edge_color=PALETTE[0],
        arrowsize=20,
        arrowstyle="-|>",
        connectionstyle="arc3,rad=0.1"
    )

    # Labels
    node_labels = {n: f"Node {n}\n(Target)" if n == target_node else f"Node {n}" for n in G.nodes()}
    nx.draw_networkx_labels(
        G, pos, labels=node_labels, ax=ax,
        font_size=9, font_weight="bold", font_family="serif", font_color="black"
    )

    # Edge weight text annotations
    edge_labels = {(u, v): f"α={G[u][v]['weight']:.3f}" for u, v in G.edges()}
    nx.draw_networkx_edge_labels(
        G, pos, edge_labels=edge_labels, ax=ax,
        font_size=8, font_color="#333333", bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="none")
    )

    ax.set_title(f"GAT Spatial Attention Map: Top Upstream Influent Sensors for Node #{target_node}")
    ax.axis("off")

    os.makedirs("reports/figures", exist_ok=True)
    pdf_path = "reports/figures/fig13_attention.pdf"
    png_path = "reports/figures/fig13_attention.png"

    fig.tight_layout()
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
