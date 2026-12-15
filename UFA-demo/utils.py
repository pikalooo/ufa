import torch
import dgl
import csv
import math
import numpy as np
import scipy.sparse as sp
import itertools
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def _category_vector(values, name):
    """Convert a single categorical attribute to a signed integer vector."""
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1:
        raise ValueError(f"{name} must have shape [N] or [N, 1].")
    if values.is_floating_point():
        if not torch.isfinite(values).all() or not torch.equal(values, values.round()):
            raise ValueError(f"{name} must contain integer category IDs.")
    values = values.long()
    return torch.where(values >= 0, values, torch.full_like(values, -1))


def load_data(dataset, p=0):
    dataset = dataset.lower()
    if p == 0:
        path = ROOT / "data" / f"{dataset}.bin"
    else:
        path = ROOT / "output" / f"{dataset}_ufa.bin"

    glist, _ = dgl.load_graphs(str(path))
    g = glist[0]

    # Multi-class labels are mapped to [0, C-1]; unknown values stay -1.
    label = _category_vector(g.ndata['label'], 'label')
    sensitive = _category_vector(g.ndata['sensitive'], 'sensitive')
    classes = torch.unique(label[label >= 0], sorted=True)
    if classes.numel() < 2:
        raise ValueError("At least two valid label classes are required.")
    valid = label >= 0
    label[valid] = torch.searchsorted(classes, label[valid])
    g.ndata['label'] = label
    g.ndata['sensitive'] = sensitive
    g.ndata['feature'] = g.ndata['feature'].float()
    if g.ndata['feature'].ndim != 2:
        raise ValueError("feature must have shape [N, D].")

    index_split = {}
    for key in ('train_index', 'val_index', 'test_index'):
        mask = g.ndata[key].reshape(-1).bool()
        if mask.numel() != g.num_nodes():
            raise ValueError(f"{key} must be a node mask of length N.")
        g.ndata[key] = mask
        index_split[key] = torch.where(mask)[0]

    degrees = g.in_degrees().float()
    print(f"Number of nodes: {g.num_nodes()}")
    print(f"Number of edges: {g.num_edges()}")
    print(f"Average degree: {degrees.mean().item():.4f}")
    print(f"Median degree: {degrees.median().item():.4f}")
    threshold = torch.quantile(degrees, 0.98, interpolation='higher')
    print(f"Top 2% degree threshold: {int(threshold.item())}")
    print(f"Number of classes: {classes.numel()}")
    print(f"Number of sensitive groups: {torch.unique(sensitive[sensitive >= 0]).numel()}")
    print(f"Original label IDs: {classes.tolist()}")
    return g, index_split


def _mean_pairwise_gap(rates):
    """Mean absolute difference over all unordered pairs of present groups."""
    gaps = [abs(a - b) for a, b in itertools.combinations(rates, 2)]
    return sum(gaps) / len(gaps) if gaps else 0.0


def fair_matrix(pred, label, sens, index, ignore_label=-1):
    """Return per-class SP and EO gaps, averaged over sensitive-group pairs.

    As in the uploaded multi-group implementation, use classes observed in
    the evaluation subset. Skip missing group/class combinations in EO.
    A class with fewer than two comparable groups contributes zero.
    """
    device = pred.device
    pred = pred.reshape(-1)
    label = label.to(device).reshape(-1)
    sens = sens.to(device).reshape(-1)
    index = torch.as_tensor(index, device=device)
    if index.dtype != torch.bool:
        index = index.long()

    pred_eval = pred[index]
    label_eval = label[index]
    sens_eval = sens[index]

    valid_mask = (label_eval != ignore_label) & (label_eval >= 0) & (sens_eval >= 0)
    pred_eval = pred_eval[valid_mask]
    label_eval = label_eval[valid_mask]
    sens_eval = sens_eval[valid_mask]

    unique_sens = torch.unique(sens_eval)
    unique_labels = torch.unique(label_eval)
    SP, EO = [], []

    for i in unique_labels.tolist():
        sp_rates = []
        eo_rates = []

        for group in unique_sens.tolist():
            group_mask = sens_eval == group
            sp_rates.append((pred_eval[group_mask] == i).float().mean().item())

            class_mask = group_mask & (label_eval == i)
            if class_mask.any():
                eo_rates.append((pred_eval[class_mask] == i).float().mean().item())

        SP.append(_mean_pairwise_gap(sp_rates))
        EO.append(_mean_pairwise_gap(eo_rates))

    return SP, EO


def min_max_normalize(x):
    if x.numel() == 0:
        return x
    x_min = x.min()
    x_max = x.max()
    return (x - x_min) / (x_max - x_min + 1e-8)


def mutual_information(output: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    T, N, C = output.shape
    if C < 2:
        return output.new_zeros(N)
    avg_p = output.mean(dim=0)
    H_avg = -torch.sum(avg_p * torch.log(avg_p + eps), dim=1)
    H_each = -torch.sum(output * torch.log(output + eps), dim=2)
    E_H = H_each.mean(dim=0)
    return (H_avg - E_H) / math.log(C)


def normalize_adj(mx):
    """Row-normalize sparse matrix."""
    mx = mx.tocsr()
    mx = mx + sp.eye(mx.shape[0])
    rowsum = np.array(mx.sum(1), dtype=np.float64)
    r_inv = np.divide(1.0, rowsum, out=np.zeros_like(rowsum), where=rowsum != 0).flatten()
    r_mat_inv = sp.diags(r_inv)
    return r_mat_inv.dot(mx)


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse_coo_tensor(indices, values, shape).coalesce()


def _predict(output, labels):
    # Retain support for the legacy single-logit binary classifier.
    if output.ndim == 2 and output.shape[1] > 1:
        return output.argmax(dim=1).type_as(labels)
    return (output.reshape(-1) > 0).type_as(labels)


def accuracy1(output, labels):
    labels = labels.to(output.device).reshape(-1)
    preds = _predict(output, labels)
    valid = labels >= 0
    if not valid.any():
        return torch.tensor(float('nan'), device=output.device)
    return preds[valid].eq(labels[valid]).double().mean()


def fair_metric1(output, labels, sens):
    labels = labels.to(output.device).reshape(-1)
    pred = _predict(output, labels)
    index = torch.arange(labels.numel(), device=output.device)
    SP, EO = fair_matrix(pred, labels, sens, index)
    sp = sum(SP) / len(SP) if SP else float('nan')
    eo = sum(EO) / len(EO) if EO else float('nan')
    return sp, eo
