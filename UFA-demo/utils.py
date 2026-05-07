import torch
import dgl
import csv
import math
import numpy as np
import scipy.sparse as sp


def load_data(dataset,p=0):
    dataset = dataset.lower()
    if p==0:
        glist, _ = dgl.load_graphs(f'data/{dataset}.bin')
    else:
        glist, _ = dgl.load_graphs(f'output/{dataset}_ufa.bin')
    g = glist[0]

    idx_train = torch.where(g.ndata['train_index'])[0]
    idx_val = torch.where(g.ndata['val_index'])[0]
    idx_test = torch.where(g.ndata['test_index'])[0]
    index_split = {'train_index': idx_train,
                   'val_index': idx_val,
                   'test_index': idx_test}
    return g, index_split


def fair_matrix(pred, label, sens, index):
    SP = []
    EO = []

    idx_d = torch.where(sens[index] == 0)[0]
    idx_a = torch.where(sens[index] == 1)[0]
    for i in range(label.max() + 1):
        # SP
        p_i0 = torch.where(pred[index][idx_d] == i)[0]
        p_i1 = torch.where(pred[index][idx_a] == i)[0]

        sp = (p_i1.shape[0] / idx_a.shape[0]) - (p_i0.shape[0] / idx_d.shape[0])
        SP.append(sp)

        # EO
        p_y0 = torch.where(label[index][idx_d] == i)[0]
        p_y1 = torch.where(label[index][idx_a] == i)[0]

        p_iy0 = torch.where(pred[index][idx_d][p_y0] == i)[0]
        p_iy1 = torch.where(pred[index][idx_a][p_y1] == i)[0]

        if p_y0.shape[0] == 0 or p_y1.shape[0] == 0:
            eo = 0
        else:
            eo = (p_iy1.shape[0] / p_y1.shape[0]) - (p_iy0.shape[0] / p_y0.shape[0])
        EO.append(eo)
    return SP, EO


def min_max_normalize(x):
    x_min = x.min()  
    x_max = x.max()  
    return (x - x_min) / (x_max - x_min + 1e-8)  


def mutual_information(output: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    T, N, C = output.shape
    avg_p = output.mean(dim=0)  # [N, C]
    H_avg = - torch.sum(avg_p * torch.log(avg_p + eps), dim=1)  # [N]
    H_each = - torch.sum(output * torch.log(output + eps), dim=2)  # [T, N]
    E_H = H_each.mean(dim=0)  # [N]
    mi = H_avg - E_H  # [N]
    mi = mi / math.log(C)
    return mi


def normalize_adj(mx):
    """Row-normalize sparse matrix"""
    mx = mx.tocsr()
    mx = mx + sp.eye(mx.shape[0])
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


def accuracy1(output, labels):
    preds = (output.squeeze()>0).type_as(labels)
    correct = preds.eq(labels).double()
    correct = correct.sum()
    return correct / len(labels)

def fair_metric1(output, labels, sens):
    pred = (output.squeeze()>0).type_as(labels)
    idx_s0 = sens==0
    idx_s1 = sens==1
    idx_s0_y1 = np.bitwise_and(idx_s0, labels==1).bool()
    idx_s1_y1 = np.bitwise_and(idx_s1, labels==1).bool()
    parity = abs(sum(pred[idx_s0])/sum(idx_s0)-sum(pred[idx_s1])/sum(idx_s1))
    equality = abs(sum(pred[idx_s0_y1])/sum(idx_s0_y1)-sum(pred[idx_s1_y1])/sum(idx_s1_y1))
    return parity.item(), equality.item()