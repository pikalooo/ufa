import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import dgl.function as fn

from model import GCN
from utils import fair_matrix, min_max_normalize, mutual_information


def group_dispersion(group_means):
    """Mean squared deviation of group means from their common center."""
    if len(group_means) == 0:
        return torch.tensor(0.0)
    stacked = torch.stack(group_means, dim=0)
    center = stacked.mean(dim=0, keepdim=True)
    return ((stacked - center) ** 2).mean()


class Bayesian_Network(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, T, theta, device):
        super(Bayesian_Network, self).__init__()
        self.layer1 = nn.Parameter(torch.Tensor(in_dim, hid_dim))
        self.layer2 = nn.Parameter(torch.Tensor(hid_dim, out_dim))
        self.relu = nn.ReLU()
        self.device = device
        self.T = T
        self.theta = theta

        if T < 1 or out_dim < 2 or not 0 <= theta <= 1:
            raise ValueError("Require T >= 1, out_dim >= 2 and theta in [0, 1].")

        self.register_buffer("mask1", (torch.rand(T, in_dim, hid_dim) <= theta).float())
        self.register_buffer("mask2", (torch.rand(T, hid_dim, out_dim) <= theta).float())
        self.reset_parameters()

    def reset_parameters(self):
        gain = nn.init.calculate_gain('relu')
        nn.init.xavier_uniform_(self.layer1, gain=gain)
        nn.init.xavier_uniform_(self.layer2, gain=gain)

    def forward_once(self, g, t):
        with g.local_scope():
            g.update_all(fn.u_mul_e('feature', 'edge_weight', 'm'), fn.sum('m', 'h'))
            w1 = self.layer1 * self.mask1[t]
            g.ndata['h'] = self.relu(torch.mm(g.ndata['h'], w1))

            g.update_all(fn.u_mul_e('h', 'edge_weight', 'm'), fn.sum('m', 'o'))
            w2 = self.layer2 * self.mask2[t]
            y = torch.mm(g.ndata['o'], w2)
            return y

    def forward(self, g):
        return [self.forward_once(g, t) for t in range(self.T)]

    def optimize(self, g, lr, epochs=400):
        self.train()
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()
        label = g.ndata['label']
        label_idx = label >= 0

        if not label_idx.any():
            raise ValueError("Bayesian_Network requires valid labels.")

        degree = g.in_degrees().float().clamp(min=1).pow(-0.5)
        src, dst = g.edges()
        g.edata['edge_weight'] = (degree[src] * degree[dst]).view(-1, 1)

        # Stream one DropConnect sample at a time, as in the uploaded code.
        for _ in range(epochs):
            optimizer.zero_grad()
            for t in range(self.T):
                y_hat = self.forward_once(g, t)
                loss_t = loss_fn(y_hat[label_idx], label[label_idx]) / self.T
                loss_t.backward()

            reg_loss = (1 - self.theta) / self.T * (
                (self.layer1 ** 2).mean() + (self.layer2 ** 2).mean())
            reg_loss.backward()
            optimizer.step()

        self.eval()
        with torch.no_grad():
            mean_probs = None
            for t in range(self.T):
                prob = F.softmax(self.forward_once(g, t), dim=1)
                if mean_probs is None:
                    mean_probs = prob / self.T
                else:
                    mean_probs += prob / self.T

            entropy = -torch.sum(mean_probs * torch.log(mean_probs + 1e-10), dim=1)
            top2_probs = mean_probs.topk(2, dim=1).values
            margin = top2_probs[:, 0] - top2_probs[:, 1]

            # Keep the uncertainty definition in the uploaded multi-group code.
            sc = min_max_normalize(entropy + (1 - margin))
            return sc


class Edge_Attack():
    def __init__(self, node, edge, mode='uncertainty'):
        if node < 0 or edge < 0:
            raise ValueError("node and edge budgets cannot be negative.")
        self.node = node
        self.edge = edge - edge % 2
        self.mode = mode

    def attack(self, g, uncertainty, ratio):
        if self.node == 0:
            return g
        if not 0 < ratio <= 1:
            raise ValueError("ratio must be in (0, 1].")

        label = g.ndata['label']
        sensitive = g.ndata['sensitive']
        valid_mask = (label >= 0) & (sensitive >= 0)
        groups = torch.unique(sensitive[valid_mask], sorted=True)

        if self.mode == "uncertainty":
            score = uncertainty.to(g.device).reshape(-1)
            if score.numel() != g.num_nodes():
                raise ValueError("uncertainty must contain one score per original node.")
        elif self.mode == "degree":
            score = -(g.in_degrees() + g.out_degrees()).float()
        else:
            raise NotImplementedError(self.mode)

        group_indices = []
        for group in groups:
            idx_g = torch.where((sensitive == group) & valid_mask)[0]
            order = torch.argsort(score[idx_g], descending=True)
            k = max(1, int(ratio * idx_g.numel()))
            group_indices.append(idx_g[order[:k]])

        if not group_indices:
            raise ValueError("No nodes with valid labels and sensitive attributes.")

        # Inject nodes, then mark them as unlabeled and outside every split.
        N = g.num_nodes()
        g.add_nodes(self.node)
        g.ndata['label'][N:] = -1
        g.ndata['sensitive'][N:] = -1
        g.ndata['feature'][N:] = 0
        for key in ('train_index', 'val_index', 'test_index'):
            if key in g.ndata:
                g.ndata[key][N:] = 0

        if self.edge == 0:
            return g

        # Assign injected nodes to all observed groups in round-robin order.
        src_list, dst_list = [], []
        for i in range(self.node):
            candidate_idx = group_indices[i % len(group_indices)]
            if candidate_idx.numel() >= self.edge:
                chosen = candidate_idx[
                    torch.randperm(candidate_idx.numel(), device=g.device)[:self.edge]]
            else:
                # Preserve the uploaded implementation: small groups are
                # sampled with replacement, so parallel edges can occur.
                chosen = candidate_idx[
                    torch.randint(candidate_idx.numel(), (self.edge,), device=g.device)]

            src_list.append(chosen.to(dtype=g.idtype))
            dst_list.append(torch.full((self.edge,), N + i, device=g.device,
                                       dtype=g.idtype))

        src = torch.cat(src_list, dim=0)
        dst = torch.cat(dst_list, dim=0)
        g.add_edges(src, dst)
        g.add_edges(dst, src)

        # Keep edge_weight consistent with the new graph, if already present.
        if 'edge_weight' in g.edata:
            degree = g.in_degrees().float().clamp(min=1).pow(-0.5)
            src, dst = g.edges()
            g.edata['edge_weight'] = (degree[src] * degree[dst]).view(-1, 1)
        return g


class Feature_Attack(nn.Module):
    def __init__(self, g, in_dim, hid_dim, out_dim, node):
        super(Feature_Attack, self).__init__()
        self.model = GCN(in_dim, hid_dim, out_dim)

        feature = g.ndata['feature']
        self.register_buffer("lower_bound", feature.min(dim=0).values.repeat(node, 1))
        self.register_buffer("upper_bound", feature.max(dim=0).values.repeat(node, 1))
        self.feature = nn.Parameter(
            torch.empty(node, in_dim, device=feature.device, dtype=feature.dtype)
            .normal_(mean=0.5, std=0.5))

        self.node = node
        self.round_features = True

    def _all_features(self, g):
        if self.node == 0:
            return g.ndata["feature"]
        return torch.cat((g.ndata["feature"][:-self.node], self.feature), dim=0)

    def forward(self, g):
        return self.model(g, self._all_features(g))

    def optimize(self, g, index_split, epochs, lr, alpha, beta, loops=50):
        if self.node == 0:
            return g
        if loops < 1:
            raise ValueError("loops must be positive.")

        train_index = index_split['train_index'].to(g.device).long()
        label = g.ndata['label']
        sensitive = g.ndata['sensitive']

        valid_train_mask = (label[train_index] >= 0) & (sensitive[train_index] >= 0)
        valid_train_index = train_index[valid_train_mask]
        label_train = label[valid_train_index]
        sens_train = sensitive[valid_train_index]

        if valid_train_index.numel() == 0:
            raise ValueError("No training nodes with valid labels and sensitive attributes.")

        groups = torch.unique(sens_train, sorted=True)
        classes = torch.unique(label_train, sorted=True)

        # Precompute masks; local training positions and global node IDs
        # are intentionally kept separate.
        group_indices = [torch.where(sens_train == group)[0] for group in groups]
        class_group_indices = [
            [torch.where((sens_train == group) & (label_train == c))[0]
             for group in groups]
            for c in classes
        ]
        global_group_indices = [
            torch.where((label >= 0) & (sensitive == group))[0]
            for group in groups
        ]

        optimizer_W = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=0)
        optimizer_F = torch.optim.Adam([self.feature], lr=0.01, weight_decay=0)
        cross_entropy = nn.CrossEntropyLoss()

        for rounds in range(0, epochs, loops):
            stop = min(rounds + loops, epochs)

            # Optimize surrogate GCN with injected features fixed.
            for _ in range(rounds, stop):
                self.model.train()
                output = self.model(g, self._all_features(g).detach())
                loss_W = cross_entropy(output[valid_train_index], label_train)
                optimizer_W.zero_grad()
                loss_W.backward()
                optimizer_W.step()

            # Optimize injected features with the surrogate weights fixed.
            self.model.eval()
            self.model.zero_grad()
            for parameter in self.model.parameters():
                parameter.requires_grad_(False)

            try:
                for _ in range(rounds, stop):
                    g_f = self._all_features(g)
                    output_train = self.model(g, g_f)[valid_train_index]

                    # SP-style group-level dispersion (all class logits).
                    group_embeds = [
                        output_train[idx].mean(dim=0) for idx in group_indices
                    ]
                    embed_loss = group_dispersion(group_embeds)

                    # EO-style class-conditional dispersion, matching the
                    # uploaded full-vector means, not a two-group difference.
                    class_disp_list = []
                    for group_indices_c in class_group_indices:
                        class_group_embeds = [
                            output_train[idx].mean(dim=0)
                            for idx in group_indices_c if idx.numel() > 0
                        ]
                        if len(class_group_embeds) > 1:
                            class_disp_list.append(group_dispersion(class_group_embeds))

                    if class_disp_list:
                        embed_loss2 = torch.stack(class_disp_list).mean()
                    else:
                        embed_loss2 = output_train.sum() * 0.0

                    t_loss = embed_loss + embed_loss2

                    # Retain the differentiable saliency computation without
                    # accumulating leaf gradients from a preliminary backward.
                    if len(global_group_indices) > 1:
                        saliency = torch.autograd.grad(
                            t_loss, g_f, retain_graph=True, create_graph=True)[0]
                        group_saliency = [
                            saliency[idx].mean(dim=0) for idx in global_group_indices
                        ]
                        attack_loss = -group_dispersion(group_saliency)
                    else:
                        attack_loss = output_train.sum() * 0.0

                    # Preserve the uploaded two-half feature regularizer.
                    if self.node >= 2:
                        loss_cf = beta * F.mse_loss(
                            self.feature[:self.node // 2].mean(dim=0),
                            self.feature[self.node // 2:].mean(dim=0))
                    else:
                        loss_cf = self.feature.sum() * 0.0

                    loss_ce = cross_entropy(output_train, label_train)

                    # Use the GitHub parameter convention: alpha = s-map,
                    # beta = loss_cf. No hard-coded saliency coefficient.
                    loss_F = alpha * attack_loss - loss_cf + loss_ce

                    optimizer_F.zero_grad()
                    loss_F.backward()
                    optimizer_F.step()

                    with torch.no_grad():
                        self.feature.copy_(torch.clamp(
                            self.feature, self.lower_bound, self.upper_bound))
            finally:
                for parameter in self.model.parameters():
                    parameter.requires_grad_(True)

        with torch.no_grad():
            feature = self.feature.round() if self.round_features else self.feature
            feature = torch.clamp(feature, self.lower_bound, self.upper_bound)
            g.ndata['feature'][-self.node:] = feature.detach()

        return g


class Attacker():
    def __init__(self, g, in_dim, hid_dim, out_dim, device, args):
        self.args = args
        self.bayesian_network = Bayesian_Network(
            in_dim, hid_dim, out_dim, args.T, args.theta, device).to(device)
        self.edge_attack = Edge_Attack(
            args.node, args.edge, getattr(args, 'mode', 'uncertainty'))
        self.feature_attack = Feature_Attack(
            g, in_dim, hid_dim, out_dim, args.node).to(device)
        self.feature_attack.round_features = not getattr(args, 'continuous_features', False)

    def attack(self, g, index_split):
        if self.args.node == 0:
            return g, g.ndata['feature'].new_zeros(g.num_nodes())
        uncertainty = self.bayesian_network.optimize(
            g, self.args.lr, epochs=getattr(self.args, 'bayes_epochs', 400))
        g = self.edge_attack.attack(g, uncertainty, self.args.ratio)
        g = self.feature_attack.optimize(
            g, index_split, self.args.epochs, 0.001,
            self.args.alpha, self.args.beta, self.args.loops)
        return g, uncertainty
