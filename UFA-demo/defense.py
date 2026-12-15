# -*- coding: utf-8 -*-
"""Shared utility-preserving gradient edge defense for UFA.

Adapted from the two supplied memory-safe defense scripts. Both protocols
use the same edge-gradient objective and batch acceptance checks. The
difference is which graph the proxy is trained on, and whether victim
weights are retrained (handled in main.py).
"""
import copy
from pathlib import Path

import dgl
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def add_defense_arguments(parser):
    """Register the submitted defense options without parsing at import."""
    parser.add_argument('--saliency_defense', action='store_true')
    parser.add_argument('--sensitive_key', type=str, default='sensitive', help='DGL node data key of sensitive attribute')
    parser.add_argument('--positive_class', type=int, default=1, help='legacy option; multi-class objectives use every class')
    parser.add_argument('--saliency_split', type=str, default='test', choices=['train', 'val', 'valid', 'test', 'all'])
    parser.add_argument('--vulnerable_ratio', type=float, default=0.2, help='legacy option, not used by gradient defense')
    parser.add_argument('--candidate_max_edges', type=int, default=2000, help='legacy option, not used by gradient defense')
    parser.add_argument('--saliency_topk', type=int, default=200, help='maximum total number of logical edges removed')
    parser.add_argument('--delete_per_round', type=int, default=20, help='maximum number of edges removed in each round')
    parser.add_argument('--saliency_rounds', type=int, default=10, help='maximum adaptive purification rounds')
    parser.add_argument('--saliency_threshold', type=float, default=0.0, help='minimum positive RAW fairness gradient required for candidate selection')
    parser.add_argument('--entropy_weight_eps', type=float, default=0.05, help='legacy option; not used by this gradient defense')
    parser.add_argument('--saliency_directed', action='store_true')
    parser.add_argument('--saliency_seed', type=int, default=2026)
    parser.add_argument('--save_saliency', action='store_true')
    parser.add_argument('--fairness_objective', choices=['dp', 'eo', 'dp_eo'], default='dp_eo')
    parser.add_argument('--fairness_dp_weight', type=float, default=1.0)
    parser.add_argument('--fairness_eo_weight', type=float, default=1.0)
    parser.add_argument('--utility_lambda', type=float, default=0.5, help='Penalty for gradient-estimated CE increase, after per-gradient normalization.')
    parser.add_argument('--utility_split', choices=['train', 'val', 'valid', 'test', 'all'], default='train', help='Node labels used for CE saliency.')
    parser.add_argument('--guard_split', choices=['train', 'val', 'valid', 'test', 'all'], default='val', help='Nodes used for post-batch CE/accuracy protection.')
    parser.add_argument('--max_acc_drop', type=float, default=0.01, help='Maximum allowed FIXED PROXY guard accuracy loss against attacked baseline.')
    parser.add_argument('--max_ce_increase', type=float, default=0.03, help='Maximum allowed FIXED PROXY guard CE rise against attacked baseline.')
    parser.add_argument('--min_fair_improvement', type=float, default=1e-12)
    parser.add_argument('--min_degree', type=int, default=1, help='Minimum remaining non-self-loop logical degree of endpoints.')
    parser.add_argument('--max_batch_trials', type=int, default=10, help='Maximum batch verification forwards per round.')
    parser.add_argument('--proxy_hidden', type=int, default=64)
    parser.add_argument('--proxy_epochs', type=int, default=120)
    parser.add_argument('--proxy_patience', type=int, default=20)
    parser.add_argument('--proxy_lr', type=float, default=0.01)
    parser.add_argument('--proxy_weight_decay', type=float, default=0.0005)
    parser.add_argument('--proxy_dropout', type=float, default=0.5)
    parser.add_argument('--edge_grad_chunk_size', type=int, default=8192, help='Limit temporary edge-gradient buffers in sparse backward.')
    parser.add_argument('--log_gpu_memory', action='store_true', help='Print CUDA memory free/allocated/reserved around saliency steps.')
    parser.add_argument('--attacked_graph_path', type=str, default='', help='Optional DGL .bin evasion graph, may include {run} and {dataset}. If unset, call the existing Attacker.attack() interface.')


def validate_defense_arguments(parser, args):
    if args.attacked_graph_path and (args.poison or not args.evasion):
        parser.error("--attacked_graph_path is for evasion-only runs: set --poison False --evasion True")
    if not args.saliency_defense:
        return
    if not (args.poison or args.evasion):
        parser.error("--saliency_defense requires poisoning or evasion evaluation")
    if min(args.delete_per_round, args.saliency_rounds, args.max_batch_trials,
           args.proxy_hidden, args.proxy_epochs, args.proxy_patience,
           args.edge_grad_chunk_size) < 1:
        parser.error("defense round, batch, proxy and chunk counts must be positive")
    if args.saliency_topk < 0 or args.min_degree < 0:
        parser.error("saliency_topk and min_degree must be nonnegative")
    if not 0 <= args.proxy_dropout < 1 or args.proxy_lr <= 0:
        parser.error("proxy_dropout must be in [0,1) and proxy_lr must be positive")
    values = (args.fairness_dp_weight, args.fairness_eo_weight, args.utility_lambda,
              args.max_acc_drop, args.max_ce_increase, args.min_fair_improvement,
              args.proxy_weight_decay, args.saliency_threshold)
    if not all(np.isfinite(v) and v >= 0 for v in values):
        parser.error("defense weights, guard limits and thresholds must be finite and nonnegative")
    if args.max_acc_drop > 1:
        parser.error("max_acc_drop is a fraction in [0,1]")
    if args.saliency_split in ("test", "all") or args.utility_split in ("test", "all") or args.guard_split in ("test", "all"):
        print(">> WARNING: defense selection uses test nodes (and possibly labels); "
              "test results are not independent held-out measurements.")



def set_seed(seed):

    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_split_index(
    index_split,
    split_name,
    num_nodes,
    device
):
    """
    Robustly obtain train / val / test indices.

    Supports:
        1. dict:
            {'train': ..., 'val': ..., 'test': ...}

        2. tuple/list:
            (train_idx, val_idx, test_idx)

        3. tuple/list with more elements:
            assumes first three are train/val/test

        4. boolean masks

        5. split='all'
    """

    # ========================================================
    # Use all nodes
    # ========================================================

    if split_name == 'all':
        return torch.arange(
            num_nodes,
            dtype=torch.long,
            device=device
        )

    # normalize aliases
    if split_name == 'valid':
        split_name = 'val'

    # ========================================================
    # Case 1: dictionary
    # ========================================================

    if isinstance(index_split, dict):

        alias_map = {
            'train': [
                'train',
                'train_idx',
                'idx_train',
                'train_index',
                'train_mask'
            ],

            'val': [
                'val',
                'valid',
                'validation',
                'val_idx',
                'valid_idx',
                'idx_val',
                'idx_valid',
                'val_index',
                'val_mask'
            ],

            'test': [
                'test',
                'test_idx',
                'idx_test',
                'test_index',
                'test_mask'
            ]
        }

        for key in alias_map[split_name]:

            if key in index_split:

                idx = index_split[key]

                if not torch.is_tensor(idx):

                    idx = torch.tensor(idx)

                # --------------------------------------------
                # Boolean mask -> node indices
                # --------------------------------------------

                if idx.dtype == torch.bool:

                    idx = torch.nonzero(
                        idx,
                        as_tuple=False
                    ).view(-1)

                else:

                    idx = idx.long()

                return idx.to(device)

        raise RuntimeError(
            "Cannot find split '{}'. "
            "index_split keys are: {}"
            .format(
                split_name,
                list(index_split.keys())
            )
        )

    # ========================================================
    # Case 2: list / tuple
    # ========================================================

    elif isinstance(
        index_split,
        (list, tuple)
    ):

        if len(index_split) < 3:

            raise RuntimeError(
                "index_split is list/tuple but length={} < 3. "
                "Expected something like "
                "(train_idx, val_idx, test_idx)."
                .format(
                    len(index_split)
                )
            )

        split_position = {
            'train': 0,
            'val': 1,
            'test': 2
        }

        pos = split_position[
            split_name
        ]

        idx = index_split[pos]

        if not torch.is_tensor(idx):

            idx = torch.tensor(idx)

        # Boolean mask
        if idx.dtype == torch.bool:

            idx = torch.nonzero(
                idx,
                as_tuple=False
            ).view(-1)

        else:

            idx = idx.long()

        return idx.to(device)

    # ========================================================
    # Unknown format
    # ========================================================

    else:

        raise RuntimeError(
            "Unsupported index_split type: {}. "
            "Value/representation: {}"
            .format(
                type(index_split),
                index_split
            )
        )


def get_sensitive_attribute(
    g,
    preferred_key='sensitive'
):
    """
    Try preferred key first, then common sensitive attribute keys.
    """

    candidate_keys = [
        preferred_key,
        'sens',
        'sensitive',
        'sensitive_attr',
        'sensitive_attribute',
        'gender'
    ]

    for key in candidate_keys:

        if key in g.ndata:

            return (
                g.ndata[key],
                key
            )

    raise RuntimeError(
        "Cannot find sensitive attribute in g.ndata. "
        "Available keys: {}"
        .format(
            list(
                g.ndata.keys()
            )
        )
    )


def get_inner_torch_model(
    victim_model
):
    """
    No modification of model.py is required.

    First try common attribute names.
    Then search VictimModel.__dict__ for nn.Module.
    """

    common_names = [
        'model',
        'net',
        'gnn',
        'classifier',
        'victim',
        'network'
    ]

    for name in common_names:

        if hasattr(
            victim_model,
            name
        ):

            obj = getattr(
                victim_model,
                name
            )

            if isinstance(
                obj,
                nn.Module
            ):

                return obj

    for name, obj in vars(
        victim_model
    ).items():

        if isinstance(
            obj,
            nn.Module
        ):

            return obj

    raise RuntimeError(
        "Cannot find an nn.Module inside VictimModel. "
        "Please print victim_model.__dict__ to inspect it."
    )


def build_logical_edge_units(
    g,
    directed=False
):
    """
    For undirected graph:

        (u -> v)
        (v -> u)

    are treated as ONE logical edge.
    """

    src, dst = g.edges(
        order='eid'
    )

    src = (
        src.detach()
        .cpu()
        .numpy()
    )

    dst = (
        dst.detach()
        .cpu()
        .numpy()
    )

    edge_dict = {}

    for eid, (
        u,
        v
    ) in enumerate(
        zip(
            src,
            dst
        )
    ):

        u = int(u)
        v = int(v)

        # Do not delete self loops
        if u == v:

            continue

        if directed:

            key = (
                u,
                v
            )

        else:

            key = (
                min(u, v),
                max(u, v)
            )

        if key not in edge_dict:

            edge_dict[
                key
            ] = []

        edge_dict[
            key
        ].append(
            eid
        )

    edge_pairs = list(
        edge_dict.keys()
    )

    edge_units = [
        edge_dict[
            edge
        ]
        for edge in edge_pairs
    ]

    return (
        edge_units,
        edge_pairs
    )


def remove_logical_edges(
    g,
    edge_units,
    selected_units
):
    """
    Remove logical edges and return NEW graph.
    """

    if len(
        selected_units
    ) == 0:

        return g.clone()

    remove_eids = []

    for logical_id in selected_units:

        logical_id = int(
            logical_id
        )

        remove_eids.extend(
            edge_units[
                logical_id
            ]
        )

    remove_eids = torch.tensor(
        remove_eids,
        dtype=g.idtype,
        device=g.device
    )

    return dgl.remove_edges(
        g,
        remove_eids
    )


class SparseLogicalEdgePropagation:
    """
    Differentiable GCN-style symmetric normalization:
        P(m) = D(m)^(-1/2) * (A(m) + I) * D(m)^(-1/2).
    The graph itself is never assigned continuous edge weights.
    One gate parameter is shared by both directions of an undirected
    logical edge. Original graph self loops are replaced by ONE
    virtual self loop per node in this SURROGATE ONLY.
    """
    def __init__(self, graph, edge_units, dtype=torch.float32):
        self.n = graph.num_nodes()
        self.device = graph.device
        self.dtype = dtype
        src, dst = graph.edges(order='eid')
        non_self = src != dst
        src = src[non_self].long()
        dst = dst[non_self].long()

        eid_to_logical = torch.full(
            (graph.num_edges(),), -1, dtype=torch.long
        )
        for logical_id, unit in enumerate(edge_units):
            eid_to_logical[unit] = logical_id

        self.logical_ids = eid_to_logical.to(self.device)[non_self]
        if bool((self.logical_ids < 0).any()):
            raise ValueError("Some non-self edges have no logical-edge mapping.")

        virtual = torch.arange(self.n, dtype=torch.long, device=self.device)
        self.src = torch.cat([src, virtual])
        self.dst = torch.cat([dst, virtual])
        self.indices = torch.stack([self.dst, self.src], dim=0)
        self.n_nonself = src.numel()
        self.n_logical = len(edge_units)

    def adjacency(self, gates=None):
        if gates is None:
            ew = torch.ones(self.n_nonself, device=self.device, dtype=self.dtype)
        else:
            if gates.numel() != self.n_logical:
                raise ValueError("Gate vector size does not match logical edges.")
            ew = gates[self.logical_ids]

        virtual_loops = torch.ones(self.n, device=self.device, dtype=self.dtype)
        weights = torch.cat([ew, virtual_loops], dim=0)
        degree = torch.zeros(self.n, dtype=self.dtype, device=self.device)
        degree = degree.index_add(0, self.dst, weights)
        inv_root_degree = degree.clamp_min(1e-10).rsqrt()
        normalized_values = (
            weights * inv_root_degree[self.src] * inv_root_degree[self.dst]
        )
        return torch.sparse_coo_tensor(
            self.indices, normalized_values,
            size=(self.n, self.n), device=self.device
        ).coalesce()


class MemorySafeSparseMM(torch.autograd.Function):
    """
    Sparse COO x dense multiplication with a sparse-only adjacency gradient.

    PyTorch's default sparse.mm backward may materialize an N x N gradient
    when adjacency values require derivatives on some CUDA/PyTorch builds.
    This custom backward computes gradients only at existing COO edges.

    The forward remains the ORIGINAL torch.sparse.mm operation and keeps
    original normalization / topology / GCN layer ordering unchanged.
    No second-order gradients are supported or required.
    """
    @staticmethod
    def forward(ctx, sparse_adj, dense_features, chunk_size):
        adj = sparse_adj.coalesce()
        ctx.save_for_backward(adj, dense_features)
        ctx.chunk_size = max(1, int(chunk_size))
        return torch.sparse.mm(adj, dense_features)

    @staticmethod
    def backward(ctx, grad_output):
        adj, dense_features = ctx.saved_tensors
        idx = adj.indices()
        val = adj.values()

        # Only materialize O(E) adjacency gradients (not O(N*N)).
        grad_adj = None
        if ctx.needs_input_grad[0]:
            src = idx[1]
            dst = idx[0]
            edge_grad = torch.empty_like(val)
            for start in range(0, val.numel(), ctx.chunk_size):
                stop = min(start + ctx.chunk_size, val.numel())
                dst_grad = grad_output.index_select(0, dst[start:stop])
                src_feat = dense_features.index_select(0, src[start:stop])
                edge_grad[start:stop] = (dst_grad * src_feat).sum(dim=1)
            grad_adj = torch.sparse_coo_tensor(
                idx, edge_grad, size=adj.shape, device=val.device
            ).coalesce()

        # Compute feature gradient with a sparse matmul, with autograd
        # disabled inside this custom backward.
        grad_features = None
        if ctx.needs_input_grad[1]:
            grad_features = torch.sparse.mm(
                adj.transpose(0, 1), grad_output.contiguous()
            )
        return grad_adj, grad_features, None


class ProxyGCN(nn.Module):
    """Separate, two-layer differentiable shadow model, NOT VictimModel."""
    def __init__(self, in_dim, hidden_dim, out_dim, dropout, chunk_size=8192):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout
        self.chunk_size = max(1, int(chunk_size))

    def forward(self, sparse_adj, x):
        x = MemorySafeSparseMM.apply(sparse_adj, x, self.chunk_size)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = MemorySafeSparseMM.apply(sparse_adj, x, self.chunk_size)
        return self.fc2(x)


def selected_labeled_nodes(graph, index_split, split_name, out_dim):
    idx = get_split_index(index_split, split_name, graph.num_nodes(), graph.device)
    labels = graph.ndata['label'].view(-1).long()
    keep = (labels[idx] >= 0) & (labels[idx] < out_dim)
    idx = idx[keep]
    if idx.numel() == 0:
        raise RuntimeError(f"No valid labels in {split_name!r} split.")
    return idx


def train_defense_proxy(graph, index_split, args, out_dim):
    """
    Train on the graph provided by the protocol: poisoned for poisoning,
    clean for evasion. Never access attacker-injection metadata.
    """
    feat = graph.ndata['feature'].float()
    labels = graph.ndata['label'].view(-1).long()
    train_idx = selected_labeled_nodes(graph, index_split, 'train', out_dim)
    try:
        val_idx = selected_labeled_nodes(graph, index_split, 'val', out_dim)
    except (RuntimeError, ValueError, KeyError):
        val_idx = train_idx

    edge_units, _ = build_logical_edge_units(
        graph, directed=args.saliency_directed
    )
    cache = SparseLogicalEdgePropagation(graph, edge_units, feat.dtype)
    with torch.no_grad():
        adj = cache.adjacency()

    model = ProxyGCN(
        feat.shape[1], args.proxy_hidden, out_dim, args.proxy_dropout, args.edge_grad_chunk_size
    ).to(graph.device)
    opt = torch.optim.Adam(
        model.parameters(), lr=args.proxy_lr,
        weight_decay=args.proxy_weight_decay
    )
    best_state = copy.deepcopy(model.state_dict())
    best_loss = float('inf')
    bad_epochs = 0
    for epoch in range(args.proxy_epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(adj, feat)
        loss = F.cross_entropy(logits[train_idx], labels[train_idx])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(adj, feat)
            val_loss = F.cross_entropy(
                val_logits[val_idx], labels[val_idx]
            ).item()
        if val_loss < best_loss - 1e-7:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.proxy_patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f">> ProxyGCN: {epoch+1} epochs; best validation CE={best_loss:.6f}")
    return model


def probabilities_from_logits(logits):
    if logits.ndim == 1 or logits.shape[-1] == 1:
        p = torch.sigmoid(logits.reshape(-1))
        return torch.stack([1.0-p, p], dim=1)
    return torch.softmax(logits, dim=1)


def differentiable_fairness(probs, sensitive, labels, node_idx, args):
    """
    Squared pairwise soft-DP and soft-EO, averaged by class.
    Handles C classes and multiple observed sensitive groups.
    Uses observed sensitive attributes only; not inherently robust
    to incorrect / manipulated sensitive-attribute values.
    """
    p = probs[node_idx]
    s = sensitive[node_idx].reshape(-1).long()
    y = labels[node_idx].reshape(-1).long()
    valid = s >= 0
    if not bool(valid.any()):
        raise RuntimeError("No valid observed sensitive attributes.")
    p, s, y = p[valid], s[valid], y[valid]
    groups = torch.unique(s)
    if groups.numel() < 2:
        raise RuntimeError("At least two observed sensitive groups are required.")

    zero = p.sum() * 0.0
    soft_dp = zero
    soft_eo = zero
    dp_classes = 0
    eo_classes = 0
    for c in range(p.shape[1]):
        dp_means = []
        eo_means = []
        for group in groups:
            group_mask = s == group
            if bool(group_mask.any()):
                dp_means.append(p[group_mask, c].mean())
            eo_mask = group_mask & (y == c)
            if bool(eo_mask.any()):
                eo_means.append(p[eo_mask, c].mean())

        if len(dp_means) > 1:
            v = torch.stack(dp_means)
            dist = (v[:, None] - v[None, :]).square()
            soft_dp = soft_dp + dist.sum() / (len(dp_means)*(len(dp_means)-1))
            dp_classes += 1
        if len(eo_means) > 1:
            v = torch.stack(eo_means)
            dist = (v[:, None] - v[None, :]).square()
            soft_eo = soft_eo + dist.sum() / (len(eo_means)*(len(eo_means)-1))
            eo_classes += 1

    if dp_classes:
        soft_dp = soft_dp / dp_classes
    if eo_classes:
        soft_eo = soft_eo / eo_classes
    if args.fairness_objective == 'dp':
        return args.fairness_dp_weight * soft_dp
    if args.fairness_objective == 'eo':
        if eo_classes == 0:
            raise RuntimeError("No valid group/class pairs for soft-EO.")
        return args.fairness_eo_weight * soft_eo
    if eo_classes == 0:
        print(">> Warning: no valid EO pairs; using soft-DP component only.")
    return (args.fairness_dp_weight * soft_dp +
            args.fairness_eo_weight * soft_eo)


def proxy_measure(model, graph, index_split, args, out_dim):
    """Fixed-proxy objective, CE and accuracy for whole-batch verification."""
    units, _ = build_logical_edge_units(
        graph, directed=args.saliency_directed
    )
    cache = SparseLogicalEdgePropagation(
        graph, units, graph.ndata['feature'].float().dtype
    )
    labels = graph.ndata['label'].view(-1).long()
    sensitive, _ = get_sensitive_attribute(graph, args.sensitive_key)
    fair_idx = get_split_index(
        index_split, args.saliency_split, graph.num_nodes(), graph.device
    )
    guard_idx = selected_labeled_nodes(
        graph, index_split, args.guard_split, out_dim
    )
    with torch.no_grad():
        logits = model(cache.adjacency(), graph.ndata['feature'].float())
        probs = probabilities_from_logits(logits)
        fair = differentiable_fairness(
            probs, sensitive, labels, fair_idx, args
        ).item()
        ce = F.cross_entropy(
            logits[guard_idx], labels[guard_idx]
        ).item()
        acc = (
            logits[guard_idx].argmax(dim=1) ==
            labels[guard_idx]
        ).float().mean().item()
    return {'fair': fair, 'ce': ce, 'acc': acc}


def compute_all_edge_gradient_saliency(model, graph, index_split, args, out_dim):
    """
    Full-graph fairness + utility gradients; no edge-by-edge evaluation.

    Two SEPARATE forwards/backwards are intentional:
      * the fair gradient and CE gradient are different vectors;
      * neither backward retains its computation graph;
      * MemorySafeSparseMM avoids N x N adjacency gradients.
    """
    units, pairs = build_logical_edge_units(
        graph, directed=args.saliency_directed
    )
    if not units:
        return units, pairs, torch.empty(0, device=graph.device), \
            torch.empty(0, device=graph.device), 0.0, 0.0

    cache = SparseLogicalEdgePropagation(
        graph, units, graph.ndata['feature'].float().dtype
    )
    features = graph.ndata['feature'].float()
    labels = graph.ndata['label'].view(-1).long()
    sensitive, _ = get_sensitive_attribute(graph, args.sensitive_key)
    fair_idx = get_split_index(
        index_split, args.saliency_split, graph.num_nodes(), graph.device
    )
    utility_idx = selected_labeled_nodes(
        graph, index_split, args.utility_split, out_dim
    )

    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    # ----- Fairness saliency (release graph immediately) -----
    fair_gates = torch.ones(
        len(units), dtype=features.dtype,
        device=graph.device, requires_grad=True
    )
    fair_logits = model(cache.adjacency(fair_gates), features)
    fair_probs = probabilities_from_logits(fair_logits)
    fair_loss = differentiable_fairness(
        fair_probs, sensitive, labels, fair_idx, args
    )
    fair_value = float(fair_loss.detach().item())
    grad_fair = torch.autograd.grad(
        fair_loss, fair_gates, retain_graph=False
    )[0].detach()
    del fair_logits, fair_probs, fair_loss, fair_gates

    # ----- Utility saliency (independent fresh computation graph) -----
    utility_gates = torch.ones(
        len(units), dtype=features.dtype,
        device=graph.device, requires_grad=True
    )
    utility_logits = model(cache.adjacency(utility_gates), features)
    ce_loss = F.cross_entropy(
        utility_logits[utility_idx], labels[utility_idx]
    )
    utility_value = float(ce_loss.detach().item())
    grad_ce = torch.autograd.grad(
        ce_loss, utility_gates, retain_graph=False
    )[0].detach()
    del utility_logits, ce_loss, utility_gates

    if not torch.isfinite(grad_fair).all() or not torch.isfinite(grad_ce).all():
        raise FloatingPointError("Non-finite edge saliency gradient.")
    return units, pairs, grad_fair, grad_ce, fair_value, utility_value


def nonloop_degrees(num_nodes, edge_pairs, device):
    """Count removable logical edges; no dependence on attack metadata."""
    deg = torch.zeros(num_nodes, dtype=torch.long, device=device)
    if not edge_pairs:
        return deg
    pairs = torch.as_tensor(edge_pairs, dtype=torch.long, device=device)
    one = torch.ones(len(edge_pairs), dtype=torch.long, device=device)
    deg.index_add_(0, pairs[:, 0], one)
    deg.index_add_(0, pairs[:, 1], one)
    return deg


def choose_batch(ranked, pairs, degrees, max_batch, min_degree):
    """Greedy degree-preserving selection from a ranked list of logical edges."""
    selected = []
    d = degrees.clone()
    for candidate_id in ranked:
        u, v = pairs[candidate_id]
        if int(d[u]) <= min_degree or int(d[v]) <= min_degree:
            continue
        selected.append(candidate_id)
        d[u] -= 1
        d[v] -= 1
        if len(selected) >= max_batch:
            break
    return selected


def _gradient_scale(vec):
    # Separate per-objective scaling makes lambda interpretable
    # across graph sizes and objective magnitudes.
    return vec.abs().max().clamp_min(1e-12)


def print_gpu_memory(device, label, enabled):
    if not enabled or device.type != 'cuda':
        return
    free, total = torch.cuda.mem_get_info(device)
    div = 1024.0 ** 3
    print(
        f">> GPU [{label}] free={free/div:.2f} GiB, "
        f"total={total/div:.2f} GiB, "
        f"torch_allocated={torch.cuda.memory_allocated(device)/div:.2f} GiB, "
        f"torch_reserved={torch.cuda.memory_reserved(device)/div:.2f} GiB"
    )


def run_soft_sp_defense(proxy, g_attack, index_split, args):
    """
    Shared purification using a fixed, independently trained proxy.
    Poisoning uses an attacked-graph proxy; evasion uses a clean-graph proxy.
    The proxy is never retrained during purification.
    Return unweighted purified graph with unchanged node identities.
    """
    print("\n========== Gradient Fairness + Utility Edge Defense ==========")
    out_dim = proxy.fc2.out_features
    proxy.eval()
    if any(p.requires_grad for p in proxy.parameters()):
        raise RuntimeError("The defense proxy must be frozen.")
    print_gpu_memory(g_attack.device, "fixed-proxy", args.log_gpu_memory)

    current = g_attack.clone()
    anchor = proxy_measure(proxy, current, index_split, args, out_dim)
    print(">> Attacked graph on fixed proxy:", anchor)
    deleted = 0
    history = []

    for rnd in range(args.saliency_rounds):
        remaining = args.saliency_topk - deleted
        if remaining <= 0:
            break

        print_gpu_memory(
            current.device, f"round-{rnd+1}-pre-gradient", args.log_gpu_memory
        )
        units, pairs, fair_grad, ce_grad, fg, ug = (
            compute_all_edge_gradient_saliency(
                proxy, current, index_split, args, out_dim
            )
        )
        print_gpu_memory(
            current.device, f"round-{rnd+1}-post-gradient", args.log_gpu_memory
        )
        if len(units) == 0:
            break

        # Positive H_fair means reducing m_e is locally beneficial.
        sf = fair_grad / _gradient_scale(fair_grad)
        su = ce_grad / _gradient_scale(ce_grad)
        score = sf - args.utility_lambda * torch.clamp(-su, min=0.0)
        eligible = (fair_grad > args.saliency_threshold) & (score > 0)
        score = score.masked_fill(~eligible, float('-inf'))

        # Score ALL logical edges via gradients, retain only a small top pool
        # for safe batch selection. No E-times forward inference.
        pool_size = min(
            len(pairs), max(100, args.delete_per_round *
                            args.max_batch_trials * 4)
        )
        values, order = torch.topk(score, k=pool_size)
        good = torch.isfinite(values)
        ranked = order[good].detach().cpu().tolist()
        if not ranked:
            print(f">> Round {rnd+1}: no positive fairness/utility candidates.")
            break

        degrees = nonloop_degrees(current.num_nodes(), pairs, current.device)
        before = proxy_measure(proxy, current, index_split, args, out_dim)
        start_position = 0
        batch_cap = min(args.delete_per_round, remaining)
        success = None

        # Check only a few WHOLE BATCHES, halving or skipping on failure.
        for attempt in range(args.max_batch_trials):
            ids = choose_batch(
                ranked[start_position:],
                pairs, degrees, batch_cap, args.min_degree
            )
            if not ids:
                break
            proposal = remove_logical_edges(current, units, ids)
            after = proxy_measure(
                proxy, proposal, index_split, args, out_dim
            )
            fair_ok = (after['fair'] <=
                       before['fair'] - args.min_fair_improvement)
            ce_ok = (after['ce'] <=
                     anchor['ce'] + args.max_ce_increase)
            acc_ok = (after['acc'] >=
                      anchor['acc'] - args.max_acc_drop)
            if fair_ok and ce_ok and acc_ok:
                success = (proposal, ids, after)
                break

            del proposal
            if batch_cap > 1:
                batch_cap = max(1, batch_cap // 2)
            else:
                # This top-scoring candidate failed the exact batch check.
                # Try the next group rather than testing ALL edges one by one.
                start_position += 1
                batch_cap = min(args.delete_per_round, remaining)

        if success is None:
            print(f">> Round {rnd+1}: no safe batch in "
                  f"{args.max_batch_trials} attempts; stop.")
            break

        next_graph, selected_ids, after = success
        selected = []
        for eid in selected_ids:
            u, v = pairs[eid]
            selected.append({
                'u': int(u),
                'v': int(v),
                'saliency': float(fair_grad[eid].item()),
                'utility_saliency': float(ce_grad[eid].item()),
                'rank_score': float(score[eid].item())
            })
        history.append({
            'round': rnd + 1, 'selected': selected,
            'fair_before': before['fair'],
            'fair_after': after['fair'],
            'proxy_acc_before': before['acc'],
            'proxy_acc_after': after['acc']
        })
        current = next_graph
        deleted += len(selected_ids)
        print(
            f">> Round {rnd+1}: deleted {len(selected_ids)}, "
            f"total {deleted}/{args.saliency_topk}; "
            f"fair {before['fair']:.7f}->{after['fair']:.7f}, "
            f"CE {before['ce']:.5f}->{after['ce']:.5f}, "
            f"ACC {before['acc']:.5f}->{after['acc']:.5f}"
        )

    print(f">> Finished: {deleted} logical edges removed; "
          "final graph still has binary edges.")
    # Proxy is owned by the caller; do not delete or mutate its parameters.
    return current, history


def module_snapshot(module):
    """CPU copy of parameters AND buffers to assert the victim stays fixed."""
    return {
        name: value.detach().cpu().clone()
        for name, value in module.state_dict().items()
    }


def assert_module_unchanged(module, state_before, model_name):
    state_now = module.state_dict()
    for name, expected in state_before.items():
        if name not in state_now or not torch.equal(
            state_now[name].detach().cpu(), expected
        ):
            raise RuntimeError(
                "Evasion protocol violated: model {} modified state tensor {}."
                .format(model_name, name)
            )


def run_poisoning_defense(g_attack, index_split, args, out_dim):
    """Train a separate proxy on the poisoned graph, then purify it once."""
    print(">> Training poisoning proxy on attacked graph...")
    proxy = train_defense_proxy(g_attack, index_split, args, out_dim)
    return run_soft_sp_defense(proxy, g_attack, index_split, args)


def run_evasion_defense(clean_proxy, g_attack, index_split, args):
    """Use the frozen proxy trained before attack generation, without refitting."""
    print(">> Purifying evasion graph with frozen clean-trained proxy...")
    return run_soft_sp_defense(clean_proxy, g_attack, index_split, args)


def save_defense_history(history, output_dir, dataset, protocol, run_id):
    """Save separate histories for the two protocols, including empty histories."""
    rows = [(record["round"], edge) for record in history
            for edge in record["selected"]]
    path = Path(output_dir) / f"{dataset}_{protocol}_run{run_id}_gradient_edge_saliency_defense.npz"
    np.savez(
        path,
        edge_u=np.asarray([e["u"] for _, e in rows], dtype=np.int64),
        edge_v=np.asarray([e["v"] for _, e in rows], dtype=np.int64),
        fairness_gradient=np.asarray([e["saliency"] for _, e in rows], dtype=np.float64),
        utility_gradient=np.asarray([e["utility_saliency"] for _, e in rows], dtype=np.float64),
        rank_score=np.asarray([e["rank_score"] for _, e in rows], dtype=np.float64),
        round=np.asarray([r for r, _ in rows], dtype=np.int64),
    )
    print(">> Gradient defense history saved:", path)

