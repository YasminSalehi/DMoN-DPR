import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid, Amazon, Coauthor
from torch_geometric.nn import GCNConv, dense_diff_pool 
from torch_geometric.utils import to_dense_adj
from sklearn.metrics import normalized_mutual_info_score, adjusted_mutual_info_score
from sklearn.metrics import silhouette_score
import numpy as np, random, argparse, os, scipy.sparse as sp
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from eval_metrics import *


# ---------------------------------------------------------------------------
# ❶ DiffPool wrapper (learns the assignment matrix S then calls dense_mincut_pool)
# ---------------------------------------------------------------------------
# -------------------------------------------------------------------
# DiffPoolLayer: 2-stream GCN (one for Z, one for S) + dense_diff_pool
# -------------------------------------------------------------------
class DiffPoolLayer(nn.Module):
    """
    One hierarchical pooling step à la DiffPool.
    - GCN_embed  learns node embeddings Z ∈ ℝ^{N×F’}
    - GCN_assign learns assignment logits Ŝ ∈ ℝ^{N×C}
      (softmax happens inside dense_diff_pool)
    Returns S (after softmax), pooled features/adjacency, and losses.
    """
    def __init__(self, in_dim, embed_dim, num_clusters, dropout=0.5):
        super().__init__()
        # two separate GCNs on the **same** input features
        self.gcn_embed  = GCNConv(in_dim, embed_dim)
        self.gcn_assign = GCNConv(in_dim, num_clusters)
        self.dropout    = dropout

    def forward(self, x, edge_index):
        # GCN streams
        z = F.relu(self.gcn_embed(x, edge_index))
        s_logits = self.gcn_assign(x, edge_index)

        z        = F.dropout(z,        p=self.dropout, training=self.training)

        # dense adjacency (B=1)
        adj = to_dense_adj(edge_index).to(x.device)

        # DiffPool expects batch dimension
        z        = z.unsqueeze(0)        # [1, N, F’]
        s_logits = s_logits.unsqueeze(0) # [1, N, C]

        z_pool, adj_pool, link_loss, ent_loss = dense_diff_pool(z, adj, s_logits)
        total_loss = link_loss + (1e-4)*ent_loss

        s = torch.softmax(s_logits, dim=-1)  # turn logits → probabilities
        return s.squeeze(0), total_loss, link_loss, ent_loss


# ---------------------------------------------------------------------------
# ❷ GCN + DiffPool models 
# ---------------------------------------------------------------------------
# -------------------------------------------------------------------
# GCN backbone (optionally 2 layers) + a single DiffPoolLayer
# -------------------------------------------------------------------
class GCN_DiffPool_1(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_clusters):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.pool     = DiffPoolLayer(hidden_dim, hidden_dim,
                                      num_clusters, dropout=0.5)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        return self.pool(x, edge_index)   # returns (S, tot, link, ent)


class GCN_DiffPool_2(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_clusters):
        super().__init__()
        self.conv1 = GCNConv(in_dim,     hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.pool  = DiffPoolLayer(hidden_dim, hidden_dim,
                                   num_clusters, dropout=0.5)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        return self.pool(x, edge_index)

# ---------------------------------------------------------------------------
# ❸ Utility functions 
# ---------------------------------------------------------------------------
def train(model, opt, data, device):
    model.train(); opt.zero_grad()
    S, tot, link, ent = model(data.x.to(device), data.edge_index.to(device))
    tot.backward(); opt.step()
    return tot.item(), link.item(), ent.item()

def visualize_clusters(embeddings, clusters, labels=None, method='pca', save_path=None, dpi=300):
    """
    Visualizes clusters using PCA or t-SNE and optionally saves the figure.

    Parameters:
    - embeddings: ndarray of embeddings to reduce.
    - clusters: Cluster IDs for each embedding.
    - labels: Ground truth labels for comparison (optional).
    - method: Dimensionality reduction method ('pca' or 'tsne').
    - save_path: Path to save the figure (e.g., './output/cluster_visualization.png').
    - dpi: Resolution of the saved figure (default: 300).
    """
    if method == 'pca':
        reducer = PCA(n_components=2)
    elif method == 'tsne':
        reducer = TSNE(n_components=2, perplexity=30, random_state=7)
    else:
        raise ValueError("Invalid method. Choose 'pca' or 'tsne'.")

    reduced_embeddings = reducer.fit_transform(embeddings)

    plt.figure(figsize=(10, 7))
    scatter = plt.scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], c=clusters, cmap='tab10', alpha=0.7)
    # plt.colorbar(scatter, label="Cluster ID")
    colorbar = plt.colorbar(scatter, label="Cluster ID")
    colorbar.ax.tick_params(labelsize=20)  # Adjust the font size of the colorbar ticks
    colorbar.set_label("Cluster ID", fontsize=20)  # Adjust the label font size

    if labels is not None:
        plt.scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], c=labels, cmap='tab20', marker='x', alpha=0.5)
        # plt.title("Clusters (Circles) vs Ground Truth Labels (Crosses)", fontsize=18)
    else:
        plt.title("Cluster Visualization")

    plt.xlabel("Component 1", fontsize=25)
    plt.ylabel("Component 2", fontsize=25)
    plt.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')  # Save with high resolution
        print(f"Visualization saved to {save_path}")

    # plt.show()


def cluster_diversity_measures( X, clusters):
  """Compute several diversity measures for clustering.

  Args:
    X (ndarray): [num_nodes, num_features] feature/embedding matrix.
    clusters (ndarray): [num_nodes, ] cluster assignments.

  Returns:
    A dict with:
      - 'avg_inter_centroid_dist': mean distance between cluster centroids,
      - 'min_inter_centroid_dist': minimum distance between any two centroids,
      - 'avg_intra_cluster_var': average of within-cluster variances.
  """
  unique_clusters = np.unique(clusters)
  centroids = []
  for c in unique_clusters:
    mask = (clusters == c)
    if np.sum(mask) > 0:
      centroids.append(np.mean(X[mask], axis=0))
    else:
      centroids.append(np.zeros(X.shape[1]))
  centroids = np.array(centroids)

  # Pairwise distances
  num_c = centroids.shape[0]
  dists = []
  for i in range(num_c):
    for j in range(i + 1, num_c):
      dist_ij = np.linalg.norm(centroids[i] - centroids[j])
      dists.append(dist_ij)
  avg_inter_centroid_dist = float(np.mean(dists)) if dists else 0.0
  min_inter_centroid_dist = float(np.min(dists)) if dists else 0.0

  # Intra-cluster variance
  intra_vars = []
  for c in unique_clusters:
    mask = (clusters == c)
    if np.sum(mask) > 1:
      var_c = np.mean(np.var(X[mask], axis=0))
      intra_vars.append(var_c)
    else:
      intra_vars.append(0.0)
  avg_intra_cluster_var = float(np.mean(intra_vars)) if intra_vars else 0.0

  return {
    'avg_inter_centroid_dist': avg_inter_centroid_dist,
    'min_inter_centroid_dist': min_inter_centroid_dist,
    'avg_intra_cluster_var': avg_intra_cluster_var
  }


def load_dataset(dataset_name, root_dir='/tmp'):
    dataset_map = {
        'cora': lambda: Planetoid(root=f'{root_dir}/Cora', name='Cora'),
        'citeseer': lambda: Planetoid(root=f'{root_dir}/CiteSeer', name='CiteSeer'),
        'pubmed': lambda: Planetoid(root=f'{root_dir}/PubMed', name='PubMed'),
        'computers': lambda: Amazon(root=f'{root_dir}/AmazonComputers', name='Computers'),
        'photo': lambda: Amazon(root=f'{root_dir}/AmazonPhoto', name='Photo'),
        'cs': lambda: Coauthor(root=f'{root_dir}/CoauthorCS', name='CS'),
        'physics': lambda: Coauthor(root=f'{root_dir}/CoauthorPhysics', name='Physics')
    }

    dataset_name = dataset_name.lower()  # Normalize to lowercase for case-insensitivity
    if dataset_name not in dataset_map:
        raise ValueError(f"Dataset '{dataset_name}' is not supported. Choose from: {', '.join(dataset_map.keys())}")

    return dataset_map[dataset_name]()  # Call the corresponding lambda function


# ---------------------------------------------------------------------------
# ❹ Main
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",         type=str,   default="pubmed")
    p.add_argument("--root-dir",        type=str,   default="/tmp")
    p.add_argument("--seed",            type=int,   default=993)
    p.add_argument("--plot",            action="store_true")
    p.add_argument("--num_clusters",    type=int,   default=3)
    p.add_argument("--hidden_channels", type=int,   default=512)
    p.add_argument("--epochs",          type=int,   default=100)
    p.add_argument("--num_layers",      type=int,   default=1,
                   choices=[1,2], help="1 or 2 GCN layers")
    args = p.parse_args()

    print(f"GCN + DiffPool | layers={args.num_layers}, hidden={args.hidden_channels}, "
          f"clusters={args.num_clusters} | dataset={args.dataset} | seed={args.seed} ")

    # Reproducibility
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = load_dataset(args.dataset, root_dir=args.root_dir)
    data    = dataset[0].to(device)

    Model = GCN_DiffPool_1 if args.num_layers == 1 else GCN_DiffPool_2
    model = Model(dataset.num_node_features, args.hidden_channels,
                  args.num_clusters).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # --------------------- training ---------------------
    for epoch in range(args.epochs):
        tot, link, ent = train(model, optimizer, data, device)
        if epoch % 100 == 0:
            print(f"Epoch {epoch:04d} | loss={tot:.4f} | link={link:.4f} | ent={ent:.4f}")

    # --------------------- evaluation -------------------
    model.eval()
    with torch.no_grad():
        clusters = model(data.x.to(device), data.edge_index.to(device))[0].argmax(dim=-1).cpu().numpy()
        x, edge_index = data.x.to(device), data.edge_index.to(device)
        assignment, total_loss, link_loss, ent_loss = model(x, edge_index)

    labels = data.y.cpu().numpy()

    # Calculate NMI
    nmi = normalized_mutual_info_score(labels, clusters, average_method='arithmetic')
    print(f'NMI: {nmi:.4f}')

    # Calculate AMI
    ami = adjusted_mutual_info_score(labels, clusters, average_method='arithmetic')
    print(f'AMI: {ami:.4f}')

    # Additional embedding quality metrics
    assignment_np = assignment.detach().cpu().numpy()
    metrics = report_all_metrics(assignment_np)
    print("Embedding Quality Metrics:")
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")

    # Pairwise metrics
    precision = pairwise_precision(labels, clusters)
    recall = pairwise_recall(labels, clusters)
    accuracy = pairwise_accuracy(labels, clusters)
    print(f'Pairwise Precision: {precision:.4f}')
    print(f'Pairwise Recall: {recall:.4f}')
    print(f'Pairwise Accuracy: {accuracy:.4f}')

    # Graph metrics
    adjacency_sparse = to_dense_adj(data.edge_index).squeeze(0).cpu().numpy()
    adjacency_sparse = sp.csr_matrix(adjacency_sparse)  # Convert to sparse format for graph metrics
    mod = modularity(adjacency_sparse, clusters)
    cond = conductance(adjacency_sparse, clusters)
    print(f'Modularity: {mod:.4f}')
    print(f'Conductance: {cond:.4f}')

    f1 = 2 * (precision * recall) / (precision + recall)
    print(f'Pairwise F1 Measure: {f1:.4f}')

    with torch.no_grad():
        # We'll get the GCN embeddings up to final layer (the one used for pooling)
        if args.num_layers == 1:
            x_emb = model.conv1(data.x, data.edge_index)
            x_emb = F.relu(x_emb).cpu().numpy()
        else:
            x_tmp = F.relu(model.conv1(data.x, data.edge_index))
            x_emb = F.relu(model.conv2(x_tmp, data.edge_index)).cpu().numpy()

    div_measures = cluster_diversity_measures(x_emb, clusters)
    print("Cluster Diversity Measures (using final GCN embeddings):")
    for k, v in div_measures.items():
        print(f"{k}: {v:.4f}")

    sil = silhouette_score(x_emb, clusters)
    print(f"Silhouette Score: {sil:.4f}")


if __name__ == "__main__":
    main()