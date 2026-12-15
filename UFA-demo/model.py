import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import copy

from utils import fair_matrix


class VictimModel():
    def __init__(self, in_feats, h_feats, num_classes, device, name='GCN',
                 rung_config=None, evennet_config=None):

        assert name in ['GCN', 'SGC', 'APPNP', 'GraphSAGE', 'GAT', 'GIN',
                        'RUNG', 'EvenNet'], "GNN model not implement"

        if name == 'GCN':
            self.model = GCN(in_feats, h_feats, num_classes)
        elif name == 'SGC':
            self.model = SGC(in_feats, h_feats, num_classes)
        elif name == 'APPNP':
            self.model = APPNP(in_feats, h_feats, num_classes)
        elif name == 'GraphSAGE':
            self.model = GraphSAGE(in_feats, h_feats, num_classes)
        elif name == 'GAT':
            self.model = GAT(in_feats, h_feats, num_classes)
        elif name == 'GIN':
            self.model = GIN(in_feats, h_feats, num_classes)
        elif name == 'RUNG':
            # Optional models should not prevent the original UFA models
            # from being imported when these extra files are absent.
            from rung_dgl import RUNG
            config = {
                "hidden_feats": 64,
                "gamma": 3.0,
                "lam_hat": 0.9,
                "prop_steps": 10,
                "dropout": 0.5,
                "eps": 1e-2,
            }
            if rung_config is not None:
                config.update(rung_config)
            self.model = RUNG(in_feats=in_feats, num_classes=num_classes, **config)
        elif name == 'EvenNet':
            from evennet_dgl import EvenNet
            config = {
                "hidden_feats": 64,
                "max_order": 2,
                "alpha": 0.1,
                "num_mlp_layers": 3,
                "dropout": 0.5,
                "propagation_dropout": 0.5,
                "use_layer_norm": False,
                "layer_norm_first": False,
                "preprop_log_softmax": True,
                "check_bidirected": True,
            }
            if evennet_config is not None:
                config.update(evennet_config)
            self.model = EvenNet(in_feats=in_feats, num_classes=num_classes, **config)

        self.model.to(device)

    @staticmethod
    def _valid_index(g, index):
        index = index.to(g.device).long().reshape(-1)
        return index[g.ndata['label'][index] >= 0]

    def _optimize(self, g, train_index, val_index, epochs, lr, patience):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=0)
        loss_fn = nn.CrossEntropyLoss()
        feature = g.ndata['feature']
        label = g.ndata['label']

        if train_index.numel() == 0 or val_index.numel() == 0:
            raise ValueError("Training and validation must contain valid labels.")
        if epochs < 1 or patience < 1:
            raise ValueError("epochs and patience must be positive.")

        best_val_acc = -float('inf')
        best_model_state_dict = copy.deepcopy(self.model.state_dict())
        cnt = 0

        for epoch in range(epochs):
            self.model.train()
            output = self.model(g, feature)
            loss = loss_fn(output[train_index], label[train_index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            self.model.eval()
            with torch.no_grad():
                pred = self.model(g, feature).argmax(1)
                val_acc = pred[val_index].eq(label[val_index]).float().mean().item()

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state_dict = copy.deepcopy(self.model.state_dict())
                cnt = 0
            else:
                cnt += 1

            if cnt >= patience and epoch > 200:
                break

        self.model.load_state_dict(best_model_state_dict)
        self.model.eval()

    def optimize(self, g, index_split, epochs, lr, patience):
        train_index = self._valid_index(g, index_split['train_index'])
        val_index = self._valid_index(g, index_split['val_index'])
        self._optimize(g, train_index, val_index, epochs, lr, patience)

    def re_optimize(self, g, uncertainty, index_split, epochs, lr, patience, defense=0):
        if not 0 <= defense < 1:
            raise ValueError("defense must be in [0, 1).")

        train_index = self._valid_index(g, index_split['train_index'])
        val_index = self._valid_index(g, index_split['val_index'])
        uncertainty = uncertainty.to(g.device).reshape(-1)

        # Only sort real training nodes: no validation/test/injected nodes.
        if train_index.numel() and train_index.max().item() >= uncertainty.numel():
            raise ValueError("uncertainty does not cover the training nodes.")
        if defense > 0 and train_index.numel():
            keep = max(1, int((1 - defense) * train_index.numel()))
            order = torch.argsort(uncertainty[train_index])
            train_index = train_index[order[:keep]]

        self._optimize(g, train_index, val_index, epochs, lr, patience)

    def eval(self, g, index_split):
        with torch.no_grad():
            self.model.eval()
            output = self.model(g, g.ndata['feature'])
            label = g.ndata['label']
            sensitive = g.ndata['sensitive']
            pred = output.argmax(1)

            test_index = self._valid_index(g, index_split['test_index'])
            if test_index.numel() == 0:
                raise ValueError("Test set must contain valid labels.")
            test_acc = pred[test_index].eq(label[test_index]).float().mean().item()

            SP, EO = fair_matrix(pred, label, sensitive, test_index)
            sp = sum(SP) / len(SP) if SP else float('nan')
            eo = sum(EO) / len(EO) if EO else float('nan')

            return test_acc, sp, eo

    def get_saliency_out(self, g):
        g_f = g.ndata["feature"].detach().clone().requires_grad_(True)
        out = self.model(g, g_f)
        return out, g_f

    def get_map(self, t_loss, g_f):
        self.model.zero_grad()
        return torch.autograd.grad(t_loss, g_f, retain_graph=True,
                                   create_graph=True)[0]


class GCN(nn.Module):
    def __init__(self, in_feats, h_feats, num_classes):
        super(GCN, self).__init__()
        self.conv1 = dgl.nn.GraphConv(in_feats, h_feats, norm='both',
                                      allow_zero_in_degree=True)
        self.conv2 = dgl.nn.GraphConv(h_feats, num_classes, norm='both',
                                      allow_zero_in_degree=True)

    def forward(self, g, in_feat):
        h = self.conv1(g, in_feat)
        h = F.relu(h)
        h = self.conv2(g, h)
        return h


class SGC(nn.Module):
    def __init__(self, in_feats, h_feats, num_classes):
        super(SGC, self).__init__()
        self.conv = dgl.nn.SGConv(in_feats, num_classes, k=1,
                                   allow_zero_in_degree=True)

    def forward(self, g, in_feat):
        h = self.conv(g, in_feat)
        return h


class APPNP(nn.Module):
    def __init__(self, in_feats, h_feats, num_classes):
        super(APPNP, self).__init__()
        self.mlp = torch.nn.Linear(in_feats, num_classes)
        self.conv = dgl.nn.APPNPConv(k=1, alpha=0.2)

    def forward(self, g, in_feat):
        in_feat = self.mlp(in_feat)
        h = self.conv(g, in_feat)
        return h


class GraphSAGE(nn.Module):
    def __init__(self, in_feats, hid_feats, out_feats):
        super(GraphSAGE, self).__init__()
        self.conv1 = dgl.nn.SAGEConv(in_feats, hid_feats, aggregator_type='mean')
        self.conv2 = dgl.nn.SAGEConv(hid_feats, out_feats, aggregator_type='mean')

    def forward(self, graph, inputs):
        h = self.conv1(graph, inputs)
        h = F.relu(h)
        h = self.conv2(graph, h)
        return h


class GIN(nn.Module):
    def __init__(self, in_feats, h_feats, num_classes):
        super(GIN, self).__init__()
        mlp = nn.Sequential(
            nn.Linear(in_feats, h_feats),
            nn.ReLU(),
            nn.Linear(h_feats, num_classes)
        )
        self.conv = dgl.nn.GINConv(mlp, aggregator_type='sum')

    def forward(self, g, in_feat):
        h = self.conv(g, in_feat)
        return h


class GAT(nn.Module):
    def __init__(self, in_feats, h_feats, num_classes, feat_drop=0.0,
                 attn_drop=0.0, negative_slope=0.2, residual=False):
        super(GAT, self).__init__()
        self.gat1 = dgl.nn.GATConv(
            in_feats, h_feats, num_heads=1, feat_drop=feat_drop,
            attn_drop=attn_drop, negative_slope=negative_slope,
            residual=residual, allow_zero_in_degree=True)
        self.gat2 = dgl.nn.GATConv(
            h_feats, num_classes, num_heads=1, feat_drop=feat_drop,
            attn_drop=attn_drop, negative_slope=negative_slope,
            residual=residual, allow_zero_in_degree=True)

    def forward(self, g, in_feat):
        h = self.gat1(g, in_feat)
        if h.dim() == 3:
            h = h.mean(1)
        h = F.relu(h)
        h = self.gat2(g, h)
        if h.dim() == 3:
            h = h.squeeze(1)
        return h
