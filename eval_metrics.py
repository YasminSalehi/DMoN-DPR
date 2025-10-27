# coding=utf-8
# Copyright 2024 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A library for computing unsupervised embedding quality metrics."""
from typing import Mapping, Optional

import numpy as np


def report_all_metrics(tensor):
  """Computes all metric values given a tensor and its SVD.

  Args:
    tensor (dense matrix): Input embeddings.

  Returns:
    Mapping[str, float]: All metric values.
  """
  # Pre-compute SVD for metric computations.
  u, s, _ = np.linalg.svd(tensor, compute_uv=True, full_matrices=False)
  fns = [
      rankme,
      coherence,
      pseudo_condition_number,
      alpha_req,
      stable_rank,
      ne_sum,
      self_clustering,
  ]
  return dict((fn.__name__, fn(tensor, u=u, s=s)) for fn in fns)


def pseudo_condition_number(
    tensor,
    s = None,
    epsilon = 1e-12,
    **_
):
  """Implementation of the pseudo-condition number metric.

  Args:
    tensor (dense matrix): Input embeddings.
    s (optional, dense vector): Singular values of `tensor`.
    epsilon (float): Numerical epsilon.

  Returns:
    float: Pseudo-condition number metric value.
  """
  if s is None:
    s = np.linalg.svd(tensor, compute_uv=False)
  return s[-1] / (s[0] + epsilon)


def coherence(tensor, u = None, **_):
  """Implementation of the coherence metric.

  Args:
    tensor (dense matrix): Input embeddings.
    u (optional, dense matrix): Left singular vectors of `tensor`.

  Returns:
    float: Coherence metric value.
  """
  if u is None:
    u, _, _ = np.linalg.svd(tensor, compute_uv=True, full_matrices=False)
  maxu = np.linalg.norm(u, axis=1).max() ** 2
  return maxu * u.shape[0] / u.shape[1]


def stable_rank(
    tensor,
    s = None,
    epsilon = 1e-12,
    **_
):
  """Implementation of the stable rank metric.

  Args:
    tensor (dense matrix): Input embeddings.
    s (optional, dense vector): Singular values of `tensor`.
    epsilon (float): Numerical epsilon.

  Returns:
    float: Stable rank metric value.
  """
  if s is None:
    s = np.linalg.svd(tensor, compute_uv=False)
  trace = np.square(tensor).sum()
  denominator = s[0] * s[0] + epsilon
  return trace / denominator


def self_clustering(tensor, epsilon = 1e-12, **_):
  """Implementation of the SelfCluster metric.

  Args:
    tensor (dense matrix): Input embeddings.
    epsilon (float): Numerical epsilon.

  Returns:
    float: SelfCluster metric value.
  """
  tensor = tensor + epsilon
  tensor /= np.linalg.norm(tensor, axis=1)[:, np.newaxis]
  n, d = tensor.shape
  expected = n + n * (n - 1) / d
  actual = np.sum(np.square(tensor @ tensor.T))
  return (actual - expected) / (n * n - expected)


def rankme(
    tensor,
    s = None,
    epsilon = 1e-12,
    **_
):
  """Implementation of the RankMe metric.

  This metric is defined in "RankMe: Assessing the Downstream Performance of
  Pretrained Self-Supervised Representations by Their Rank". Garrido et al.
  arXiv:2210.02885.

  Args:
    tensor (dense matrix): Input embeddings.
    s (optional, dense vector): Singular values of `tensor`.
    epsilon (float): Numerical epsilon.

  Returns:
    float: RankMe metric value.
  """
  if s is None:
    s = np.linalg.svd(tensor, compute_uv=False)
  p_ks = s / np.sum(s + epsilon) + epsilon
  return np.exp(-np.sum(p_ks * np.log(p_ks)))


def ne_sum(tensor, epsilon = 1e-12, **_):
  """Implementation of the NESum metric.

  This metric is defined in "Exploring the Gap between Collapsed & Whitened
  Features in Self-Supervised Learning". He & Ozay, ICML 2022. See Definition
  4.1 from the paper for more details.

  Args:
    tensor (dense matrix): Input embeddings.
    epsilon (float): Numerical epsilon.

  Returns:
    float: NESum metric value.
  """
  cov_t = np.cov(tensor.T)
  ei_t = np.linalg.eigvalsh(cov_t) + epsilon
  return (ei_t / ei_t[-1]).sum()


def alpha_req(
    tensor,
    s = None,
    epsilon = 1e-12,
    **_
):
  """Implementation of the Alpha-ReQ metric.

  This metric is defined in "α-ReQ: Assessing representation quality in
  self-supervised learning by measuring eigenspectrum decay". Agrawal et al.,
  NeurIPS 2022.

  Args:
    tensor (dense matrix): Input embeddings.
    s (optional, dense vector): Singular values of `tensor`.
    epsilon (float): Numerical epsilon.

  Returns:
    float: Alpha-ReQ metric value.
  """
  if s is None:
    s = np.linalg.svd(tensor, compute_uv=False)
  n = s.shape[0]
  s = s + epsilon
  features = np.vstack([np.linspace(1, 0, n), np.ones(n)]).T
  a, _, _, _ = np.linalg.lstsq(features, np.log(s), rcond=None)
  return a[0]


"""Clustering metric implementation (pairwise and graph-based)."""
from typing import Tuple
import numpy as np
from scipy.sparse import base
from sklearn.metrics import cluster


def pairwise_precision(y_true, y_pred):
  """Computes pairwise precision of two clusterings.

  Args:
    y_true: An [n] int ground-truth cluster vector.
    y_pred: An [n] int predicted cluster vector.

  Returns:
    Precision value computed from the true/false positives and negatives.
  """
  true_positives, false_positives, _, _ = _pairwise_confusion(y_true, y_pred)
  return true_positives / (true_positives + false_positives)


def pairwise_recall(y_true, y_pred):
  """Computes pairwise recall of two clusterings.

  Args:
    y_true: An (n,) int ground-truth cluster vector.
    y_pred: An (n,) int predicted cluster vector.

  Returns:
    Recall value computed from the true/false positives and negatives.
  """
  true_positives, _, false_negatives, _ = _pairwise_confusion(y_true, y_pred)
  return true_positives / (true_positives + false_negatives)


def pairwise_accuracy(y_true, y_pred):
  """Computes pairwise accuracy of two clusterings.

  Args:
    y_true: An (n,) int ground-truth cluster vector.
    y_pred: An (n,) int predicted cluster vector.

  Returns:
    Accuracy value computed from the true/false positives and negatives.
  """
  true_pos, false_pos, false_neg, true_neg = _pairwise_confusion(y_true, y_pred)
  return (true_pos + false_pos) / (true_pos + false_pos + false_neg + true_neg)


def _pairwise_confusion(
    y_true,
    y_pred):
  """Computes pairwise confusion matrix of two clusterings.

  Args:
    y_true: An (n,) int ground-truth cluster vector.
    y_pred: An (n,) int predicted cluster vector.

  Returns:
    True positive, false positive, true negative, and false negative values.
  """
  contingency = cluster.contingency_matrix(y_true, y_pred)
  same_class_true = np.max(contingency, 1)
  same_class_pred = np.max(contingency, 0)
  diff_class_true = contingency.sum(axis=1) - same_class_true
  diff_class_pred = contingency.sum(axis=0) - same_class_pred
  total = contingency.sum()

  true_positives = (same_class_true * (same_class_true - 1)).sum()
  false_positives = (diff_class_true * same_class_true * 2).sum()
  false_negatives = (diff_class_pred * same_class_pred * 2).sum()
  true_negatives = total * (
      total - 1) - true_positives - false_positives - false_negatives

  return true_positives, false_positives, false_negatives, true_negatives


def modularity(adjacency, clusters):
  """Computes graph modularity.

  Args:
    adjacency: Input graph in terms of its sparse adjacency matrix.
    clusters: An (n,) int cluster vector.

  Returns:
    The value of graph modularity.
    https://en.wikipedia.org/wiki/Modularity_(networks)
  """
  degrees = adjacency.sum(axis=0).A1
  n_edges = degrees.sum()  # Note that it's actually 2*n_edges.
  result = 0
  for cluster_id in np.unique(clusters):
    cluster_indices = np.where(clusters == cluster_id)[0]
    adj_submatrix = adjacency[cluster_indices, :][:, cluster_indices]
    degrees_submatrix = degrees[cluster_indices]
    result += np.sum(adj_submatrix) - (np.sum(degrees_submatrix)**2) / n_edges
  return result / n_edges


def conductance(adjacency, clusters):
  """Computes graph conductance as in Yang & Leskovec (2012).

  Args:
    adjacency: Input graph in terms of its sparse adjacency matrix.
    clusters: An (n,) int cluster vector.

  Returns:
    The average conductance value of the graph clusters.
  """
  inter = 0  # Number of inter-cluster edges.
  intra = 0  # Number of intra-cluster edges.
  cluster_indices = np.zeros(adjacency.shape[0], dtype=bool)
  for cluster_id in np.unique(clusters):
    cluster_indices[:] = 0
    cluster_indices[np.where(clusters == cluster_id)[0]] = 1
    adj_submatrix = adjacency[cluster_indices, :]
    inter += np.sum(adj_submatrix[:, cluster_indices])
    intra += np.sum(adj_submatrix[:, ~cluster_indices])
  return intra / (inter + intra)