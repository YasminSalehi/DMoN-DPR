import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid, Amazon, Coauthor
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_dense_adj
from sklearn.metrics import normalized_mutual_info_score, adjusted_mutual_info_score
from sklearn.metrics import silhouette_score
import numpy as np
import random
import argparse
import os

from DPR import DMoNPooling_DPR
# from DMoN_DPR_modified import DMoNPooling_DPR   incorporates features into spectral loss
# from DMoN_DPR_new import DMoNPooling_DPR

from eval_metrics import *
import scipy.sparse as sp

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# torch.use_deterministic_algorithms(True)  # Raises an error for any known non-deterministic ops
# torch.backends.cudnn.deterministic = True
# torch.backends.cudnn.benchmark = False


# Define the GCN + Modified DMoN model with DPR
class GCN_DMoN_DPR_1(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, num_clusters, epsilon_dpr,  dpr_weight_distance, dpr_weight_var,
                 dpr_weight_entropy):
        super(GCN_DMoN_DPR_1, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.pool = DMoNPooling_DPR(hidden_channels, num_clusters, dropout=0.5, dpr_weight_distance=dpr_weight_distance,
                                    epsilon_dpr=epsilon_dpr, dpr_weight_var=dpr_weight_var,
                                    dpr_weight_entropy=dpr_weight_entropy)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        # adj_dense = to_dense_adj(edge_index)[0].unsqueeze(0)  # Adding batch dimension
        # Ensure adjacency is on the same device as x:
        adj_dense = to_dense_adj(edge_index).to(x.device)[0].unsqueeze(0)

        s, x_pooled, adj_pooled, total_loss, spectral_loss, ortho_loss, cluster_loss, \
            dpr_loss_distance, dpr_loss_variance, dpr_loss_entropy = self.pool(x.unsqueeze(0), adj_dense)
        return s.squeeze(0), total_loss, spectral_loss, ortho_loss, cluster_loss, dpr_loss_distance, dpr_loss_variance, dpr_loss_entropy


class GCN_DMoN_DPR_2(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, num_clusters, epsilon_dpr,  dpr_weight_distance, dpr_weight_var,
                 dpr_weight_entropy):
        super(GCN_DMoN_DPR_2, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.pool = DMoNPooling_DPR(hidden_channels, num_clusters, dropout=0.5, dpr_weight_distance=dpr_weight_distance,
                                    epsilon_dpr=epsilon_dpr, dpr_weight_var=dpr_weight_var,
                                    dpr_weight_entropy=dpr_weight_entropy)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        # adj_dense = to_dense_adj(edge_index)[0].unsqueeze(0)  # Adding batch dimension
        # Ensure adjacency is on the same device as x:
        adj_dense = to_dense_adj(edge_index).to(x.device)[0].unsqueeze(0)
        s, x_pooled, adj_pooled, total_loss, spectral_loss, ortho_loss, cluster_loss, \
            dpr_loss_distance, dpr_loss_variance, dpr_loss_entropy = self.pool(x.unsqueeze(0), adj_dense)
        return s.squeeze(0), total_loss, spectral_loss, ortho_loss, cluster_loss, dpr_loss_distance, dpr_loss_variance, dpr_loss_entropy

# Training function
def train(model, optimizer, data, device):
    model.train()
    optimizer.zero_grad()

    # Move data to device if not already.
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)

    assignment, total_loss, spectral_loss, ortho_loss, cluster_loss, dpr_loss_distance, dpr_loss_variance, dpr_loss_entropy = model(x, edge_index)

    total_loss.backward()

    optimizer.step()

    return total_loss.item(), spectral_loss.item(), ortho_loss.item(), cluster_loss.item(), dpr_loss_distance.item(), dpr_loss_variance.item(), dpr_loss_entropy.item()


# Visualize Clusters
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

# Main function to execute training and evaluation
def main():
    parser = argparse.ArgumentParser(description="Load a graph dataset for PyTorch Geometric and set random seed.")
    parser.add_argument( "--dataset", type=str, default="cora", help="The name of the dataset to load.")
    parser.add_argument("--root-dir", type=str, default="/tmp", help="The root directory to store datasets (default: '/tmp').")
    parser.add_argument("--seed", type=int, default=993, help="The random seed for reproducibility.")
    parser.add_argument("--plot", type=bool, default=False, help="Plot the clusters or not.")
    parser.add_argument("--epsilon_dpr", type=float, default=0.0001, help="The threshold for the distance based DPR term.")
    parser.add_argument("--dpr_weight_distance", type=float, default=1, help="The weight for the distance based DPR term.")
    parser.add_argument("--dpr_weight_var", type=float, default=0.1, help="The weight for the variance based DPR term.")
    parser.add_argument("--dpr_weight_entropy", type=float, default=0.001, help="The weight for the entrpy based DPR term.")
    parser.add_argument("--num_clusters", type=int, default=7, help="Number of clusters.")
    parser.add_argument("--hidden_channels", type=int, default=512, help="Number of hidden channels.")
    parser.add_argument("--epochs", type=int, default=1000, help="Number of epochs.")
    parser.add_argument("--num_layers", type=int, default=1, help="Number of GCNConv layers.")
    args = parser.parse_args()

    if args.dpr_weight_distance == 0 and args.dpr_weight_var == 0 and args.dpr_weight_entropy == 0:
        print(
            f"The Original DMoN model using '{args.num_layers}' of GCNConv with '{args.hidden_channels}' neurons, DPR_distance weight: '{args.dpr_weight_distance}' "
            f"DPR_var_weight: '{args.dpr_weight_var}', DPR_entropy_weight: '{args.dpr_weight_entropy} "
            f" on Dataset '{args.dataset}', using epsilon '{args.epsilon_dpr}', and seed '{args.seed}'")
    else:
        print(f"The DMoN-DPR Model using '{args.num_layers}' of GCNConv with '{args.hidden_channels}' neurons, DPR_distance weight: '{args.dpr_weight_distance}' "
              f"DPR_var_weight: '{args.dpr_weight_var}', DPR_entropy_weight: '{args.dpr_weight_entropy} "
              f" on Dataset '{args.dataset}', using epsilon '{args.epsilon_dpr}', and seed '{args.seed}'")

    # Set the device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Set the seed for reproducibility

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # For CUDA
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # torch.use_deterministic_algorithms(True)

    # Set the dataset

    dataset = load_dataset(args.dataset, root_dir=args.root_dir)
    data = dataset[0].to(device)  # Move the data object to the device

    in_channels = dataset.num_node_features
    hidden_channels = args.hidden_channels
    num_clusters = args.num_clusters

    if args.num_layers == 1:
        model = GCN_DMoN_DPR_1(in_channels, hidden_channels, num_clusters, epsilon_dpr=args.epsilon_dpr,
                         dpr_weight_distance=args.dpr_weight_distance, dpr_weight_var=args.dpr_weight_var,
                         dpr_weight_entropy=args.dpr_weight_entropy)
    else:
        model = GCN_DMoN_DPR_2(in_channels, hidden_channels, num_clusters, epsilon_dpr=args.epsilon_dpr,
                               dpr_weight_distance=args.dpr_weight_distance, dpr_weight_var=args.dpr_weight_var,
                               dpr_weight_entropy=args.dpr_weight_entropy)

    model = model.to(device)  # Move model to device

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    epochs = args.epochs
    for epoch in range(epochs):
        total_loss, spectral_loss, ortho_loss, cluster_loss, dpr_loss_distance, dpr_loss_variance, dpr_loss_entropy \
            = train(model, optimizer, data, device)
        if epoch % 100 == 0:
            print(f'Epoch {epoch}, Total Loss: {total_loss:.4f}, Spectral: {spectral_loss:.4f}, '
                  f'Ortho: {ortho_loss:.4f}, Cluster: {cluster_loss:.4f}, DPR_Distance: {dpr_loss_distance:.4f}, '
                  f'DPR_Variance: {dpr_loss_variance:.4f}, dpr_loss_entropy: {dpr_loss_entropy:.4f}')

    # Evaluation
    model.eval()
    with torch.no_grad():
        x = data.x.to(device)
        edge_index = data.edge_index.to(device)
        assignment, *_ = model(x, edge_index)

    clusters = assignment.argmax(dim=-1).cpu().numpy()
    labels = data.y.cpu().numpy()
    label_indices = np.where(labels != -1)[0]  # Adjust as needed
    filtered_labels = labels[label_indices]
    filtered_clusters = clusters[label_indices]

    # Calculate NMI
    nmi = normalized_mutual_info_score(filtered_labels, filtered_clusters, average_method='arithmetic')
    print(f'NMI: {nmi:.4f}')

    # Calculate AMI
    ami = adjusted_mutual_info_score(filtered_labels, filtered_clusters, average_method='arithmetic')
    print(f'AMI: {ami:.4f}')

    # Additional embedding quality metrics
    assignment_np = assignment.detach().cpu().numpy()
    metrics = report_all_metrics(assignment_np)
    print("Embedding Quality Metrics:")
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")

    # Pairwise metrics
    precision = pairwise_precision(filtered_labels, filtered_clusters)
    recall = pairwise_recall(filtered_labels, filtered_clusters)
    accuracy = pairwise_accuracy(filtered_labels, filtered_clusters)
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

    # 3) Save clusters so we don’t need to re-run
    os.makedirs("saved_clusters", exist_ok=True)

    if args.dpr_weight_distance == 0 and args.dpr_weight_var == 0 and args.dpr_weight_entropy == 0:
        np.save(f"saved_clusters/DMoN_{args.dataset}_seed_{args.seed}_clusters.npy", clusters)

        print(f"Clusters saved to: saved_clusters/DMoN_{args.dataset}_seed_{args.seed}_clusters.npy")

    else:

        weights = {
            'D': args.dpr_weight_distance,
            'V': args.dpr_weight_var,
            'E': args.dpr_weight_entropy
        }
        abbreviation = ''.join([key for key, val in weights.items() if val != 0])

        np.save(f"saved_clusters/DPR_{abbreviation}_{args.dataset}_seed_{args.seed}_clusters.npy", clusters)
        print(f"Clusters saved to: saved_clusters/DPR_{abbreviation}_{args.dataset}_seed_{args.seed}_clusters.npy")

    # Optional: Save a CSV if you prefer
    # np.savetxt(f"saved_clusters/{args.dataset}_seed_{args.seed}_clusters.csv", clusters, delimiter=',', fmt='%d')


    if args.plot:
        embeddings = assignment.detach().cpu().numpy()
        save_path = f'visualization/DMoN_DPR/{args.dataset}_seed_{args.seed}.png'  # Specify the save location
        visualize_clusters(embeddings, clusters, labels, method='tsne', save_path=save_path, dpi=300)


if __name__ == "__main__":
    main()
