from typing import List, Optional, Tuple, Union
import torch
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn.dense.mincut_pool import _rank3_trace

EPS = 1e-15

class DMoNPooling_DPR(torch.nn.Module):
    def __init__(self, channels: Union[int, List[int]], k: int, dropout: float = 0.0, epsilon_dpr: float = 0.1,
                 dpr_weight_distance: float = 1.0, dpr_weight_var: float = 1.0, dpr_weight_entropy: float = 0.01,
                 spectral_loss_feat_weight: float = 1.0,
                 exclude_diagonal: bool =True):
        super().__init__()

        if isinstance(channels, int):
            channels = [channels]

        from torch_geometric.nn.models.mlp import MLP
        self.mlp = MLP(channels + [k], act=None, norm=None)
        self.dropout = dropout
        self.epsilon_dpr = epsilon_dpr
        self.dpr_weight_distance = dpr_weight_distance
        self.dpr_weight_var = dpr_weight_var
        self.dpr_weight_entropy = dpr_weight_entropy
        self.spectral_loss_feat_weight = spectral_loss_feat_weight
        self.reset_parameters()
        self.exclude_diagonal = exclude_diagonal

    def reset_parameters(self):
        r"""Resets all learnable parameters of the module."""
        self.mlp.reset_parameters()

    def forward(
        self,
        x: Tensor,
        adj: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:

        x = x.unsqueeze(0) if x.dim() == 2 else x
        adj = adj.unsqueeze(0) if adj.dim() == 2 else adj

        s = self.mlp(x)
        s = F.dropout(s, self.dropout, training=self.training)
        s = torch.softmax(s, dim=-1)

        (batch_size, num_nodes, _), C = x.size(), s.size(-1)

        if mask is None:
            mask = torch.ones(batch_size, num_nodes, dtype=torch.bool, device=x.device)

        mask = mask.view(batch_size, num_nodes, 1).to(x.dtype)
        x, s = x * mask, s * mask

        out = F.selu(torch.matmul(s.transpose(1, 2), x))
        out_adj = torch.matmul(torch.matmul(s.transpose(1, 2), adj), s)

        # Spectral loss:
        degrees = torch.einsum('ijk->ij', adj)  # B X N
        degrees = degrees.unsqueeze(-1) * mask  # B x N x 1
        degrees_t = degrees.transpose(1, 2)  # B x 1 x N

        m = torch.einsum('ijk->i', degrees) / 2  # B
        m_expand = m.view(-1, 1, 1).expand(-1, C, C)  # B x C x C

        ca = torch.matmul(s.transpose(1, 2), degrees)  # B x C x 1
        cb = torch.matmul(degrees_t, s)  # B x 1 x C

        normalizer = torch.matmul(ca, cb) / 2 / m_expand
        decompose = out_adj - normalizer
        spectral_loss = -_rank3_trace(decompose) / 2 / m
        spectral_loss = spectral_loss.mean()

        # Orthogonality regularization:
        ss = torch.matmul(s.transpose(1, 2), s)
        i_s = torch.eye(C).type_as(ss)
        ortho_loss = torch.norm(ss / torch.norm(ss, dim=(-1, -2), keepdim=True) - i_s / torch.norm(i_s), dim=(-1, -2))
        ortho_loss = ortho_loss.mean()

        # Cluster loss:
        cluster_size = torch.einsum('ijk->ik', s)  # B x C
        cluster_loss = torch.norm(input=cluster_size, dim=1)
        cluster_loss = cluster_loss / mask.sum(dim=1) * torch.norm(i_s) - 1
        cluster_loss = cluster_loss.mean()

        # Entropy-Based DPR Loss
        per_node_entropy = -torch.sum(s * torch.log(s + EPS), dim=-1)  # [batch_size, num_nodes]
        dpr_loss_entropy = per_node_entropy.mean()

        # Variance-Based DPR Loss
        cluster_prob_mean = torch.mean(s, dim=1, keepdim=True)  # [batch_size, 1, num_clusters]
        variance = torch.mean((s - cluster_prob_mean) ** 2, dim=1)  # [batch_size, num_clusters]
        dpr_loss_variance = -variance.mean()

        # DPR Loss Centroid Distance Based
        # Calculate Centroids and Pairwise Distances
        centroids = torch.matmul(s.transpose(1, 2), x) / (cluster_size.unsqueeze(-1) + EPS)  # B x C x F

        # Compute pairwise squared distances between centroids
        centroids_norm = (centroids ** 2).sum(dim=2, keepdim=True)  # B x C x 1
        dist_matrix = centroids_norm + centroids_norm.transpose(1, 2) - 2 * torch.bmm(centroids,
                                                                                      centroids.transpose(1, 2))
        dist_matrix = torch.clamp(dist_matrix, min=0.0)  # Ensure non-negative distances

        # Apply ReLU and mask diagonal terms if excluding them
        if self.exclude_diagonal:
            mask = ~torch.eye(C, dtype=torch.bool, device=centroids.device).unsqueeze(0)  # (1, C, C)
            dpr_loss_matrix = F.relu(self.epsilon_dpr - dist_matrix) * mask
            num_pairs = C * (C - 1)
        else:
            dpr_loss_matrix = F.relu(self.epsilon_dpr - dist_matrix)
            num_pairs = C * C

        # Sum over cluster pairs and batch size
        dpr_loss_distance = dpr_loss_matrix.sum(dim=(1, 2)) / num_pairs  # B
        dpr_loss_distance = dpr_loss_distance.mean()  # Mean over batch size

        # Total loss with DPR weighted
        # total_loss = spectral_loss + ortho_loss + cluster_loss + self.dpr_weight * dpr_loss

        total_loss = spectral_loss + cluster_loss \
                     + self.dpr_weight_distance * dpr_loss_distance \
                     + self.dpr_weight_var * dpr_loss_variance \
                     + self.dpr_weight_entropy * dpr_loss_entropy

        return s, out, out_adj, total_loss, spectral_loss, ortho_loss, cluster_loss, dpr_loss_distance, dpr_loss_variance, dpr_loss_entropy

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.mlp.in_channels}, '
                f'num_clusters={self.mlp.out_channels})')
