import torch
import numpy as np
import argparse
import time
import dgl
from pathlib import Path

from model import VictimModel
from attack import Attacker
from utils import load_data
from defense import (add_defense_arguments, validate_defense_arguments, set_seed,
                     train_defense_proxy, run_poisoning_defense, run_evasion_defense,
                     save_defense_history, get_inner_torch_model, module_snapshot,
                     assert_module_unchanged)


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ('true', '1', 'yes', 'y', 'on'):
        return True
    if value in ('false', '0', 'no', 'n', 'off'):
        return False
    raise argparse.ArgumentTypeError("Expected True or False.")


def build_parser():
    parser = argparse.ArgumentParser(description="Fairness Attack Source code")
    parser.add_argument('--dataset', default='pokec_n',
                        help='dataset name (data/<dataset>.bin)')
    parser.add_argument('--hid_dim', type=int, default=128, help='hidden dimension')
    parser.add_argument('--T', type=int, default=20, help='sampling times of DropConnect model')
    parser.add_argument('--theta', type=float, default=0.5, help='bernoulli parameter of DropConnect model')
    parser.add_argument('--node', type=int, default=100, help='budget of injected nodes')
    parser.add_argument('--edge', type=int, default=50, help='neighbor budget per injected node')
    parser.add_argument('--alpha', type=float, default=1e11, help='weight of s-map')
    parser.add_argument('--beta', type=float, default=0.01, help='weight of loss_cf')
    parser.add_argument('--ratio', type=float, default=0.5, help='top ratio of candidate nodes in each group')
    parser.add_argument('--models', type=str, nargs='+', default=['GCN', 'GraphSAGE', 'APPNP', 'SGC'],
                        choices=['GCN', 'GraphSAGE', 'APPNP', 'SGC', 'GAT', 'GIN', 'RUNG', 'EvenNet'])
    parser.add_argument('--loops', type=int, default=50)
    parser.add_argument('--epochs', type=int, default=500, help='number of epochs to train')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--patience', type=int, default=50, help='early stop patience')
    parser.add_argument('--n_times', type=int, default=50, help='times to run')
    parser.add_argument('--evasion', type=str2bool, nargs='?', const=True, default=True,
                        help='evasion attack or not')
    parser.add_argument('--poison', type=str2bool, nargs='?', const=True, default=True,
                        help='poisoning attack or not')
    parser.add_argument('--device', type=int, default=0, help='GPU ID; -1 for CPU')

    # Additional arguments retained from the uploaded version.
    parser.add_argument('--before', type=str2bool, nargs='?', const=True, default=True)
    parser.add_argument('--defense', type=float, default=0.0, help='ratio of training nodes removed by defense')
    parser.add_argument('--mode', type=str, default='uncertainty',
                        choices=['uncertainty', 'degree'])
    parser.add_argument('--bayes_epochs', type=int, default=400,
                        help='number of epochs to train the DropConnect model')
    parser.add_argument('--continuous_features', action='store_true',
                        help='keep continuous injected features instead of rounding')
    add_defense_arguments(parser)
    return parser



def _copy_graph(g):
    """DGL clone shares feature storage; isolate the clean graph from attack."""
    result = g.clone()
    for key, value in g.ndata.items():
        result.ndata[key] = value.clone()
    for key, value in g.edata.items():
        result.edata[key] = value.clone()
    return result


def _empty_cache(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _load_evasion_graph(path, clean, args, device):
    """Require preserved original node IDs and label semantics."""
    from utils import _category_vector
    from defense import get_sensitive_attribute

    graphs, _ = dgl.load_graphs(str(path))
    if not graphs:
        raise ValueError(f"No graphs in {path}")
    graph = graphs[0].to(device)
    n = clean.num_nodes()
    if graph.num_nodes() < n:
        raise ValueError("Evasion graph must preserve original node IDs.")
    if graph.ndata['feature'].ndim != 2 or (
            graph.ndata['feature'].shape[1] != clean.ndata['feature'].shape[1]):
        raise ValueError("Evasion graph feature dimension differs from clean.")
    graph.ndata['feature'] = graph.ndata['feature'].float()
    label = _category_vector(graph.ndata['label'], 'label')
    expected = clean.ndata['label']
    if not torch.equal(label[:n], expected):
        # Accept raw, non-contiguous category IDs as well as the canonical
        # IDs produced by the previous version of utils.load_data().
        classes = torch.unique(label[:n][label[:n] >= 0], sorted=True)
        valid = label >= 0
        if classes.numel() != int(expected.max().item()) + 1:
            raise ValueError("Evasion graph label classes differ from clean.")
        if not torch.isin(label[valid], classes).all():
            raise ValueError("Evasion graph has unknown label IDs.")
        label[valid] = torch.searchsorted(classes, label[valid])
    if not torch.equal(label[:n], expected):
        raise ValueError("Evasion graph labels do not align with clean node IDs.")
    if (label[n:] >= 0).any():
        raise ValueError("Extra evasion nodes must have label -1.")
    graph.ndata['label'] = label

    if 'sensitive' in graph.ndata:
        sensitive = graph.ndata['sensitive']
    else:
        sensitive, _ = get_sensitive_attribute(graph, args.sensitive_key)
    graph.ndata['sensitive'] = _category_vector(sensitive, 'sensitive')
    # The clean split is authoritative, regardless of stored attack masks.
    for key in ('train_index', 'val_index', 'test_index'):
        mask = torch.zeros(graph.num_nodes(), dtype=torch.bool, device=device)
        mask[:n] = clean.ndata[key].reshape(-1).bool()
        graph.ndata[key] = mask
    return graph


def _record(results, stage, name, metrics):
    metrics = tuple(float(x) for x in metrics)
    if len(metrics) != 3:
        raise ValueError("VictimModel.eval must return (ACC, SP, EO).")
    results[stage][name].append(metrics)
    print(f">> {name} | {stage:20s} ACC={metrics[0]:.6f} "
          f"SP={metrics[1]:.6f} EO={metrics[2]:.6f}")


def _report(results, models):
    print("================Finished================")
    for name in models:
        print("\033[95m{}\033[0m".format(name))
        for stage, per_model in results.items():
            if not per_model[name]:
                continue
            values = np.asarray(per_model[name], dtype=np.float64) * 100
            means = values.mean(axis=0)
            stds = values.std(axis=0)
            print(f">> {stage}: ACC={means[0]:.2f}±{stds[0]:.2f}, "
                  f"SP={means[1]:.2f}±{stds[1]:.2f}, "
                  f"EO={means[2]:.2f}±{stds[2]:.2f}")


def _save_graph(graph, path):
    # CPU serialization works on DGL versions that reject CUDA graph saves.
    dgl.save_graphs(str(path), [graph.to("cpu")])


def main():
    parser = build_parser()
    args = parser.parse_args()

    if min(args.hid_dim, args.T, args.loops, args.epochs, args.patience,
           args.n_times, args.bayes_epochs) < 1:
        parser.error("dimensions, T, loops, epochs, patience and run counts must be positive")
    if args.node < 0 or args.edge < 0 or args.lr <= 0:
        parser.error("node/edge must be nonnegative and lr positive")
    if not 0 <= args.theta <= 1 or not 0 < args.ratio <= 1 or not 0 <= args.defense < 1:
        parser.error("theta in [0,1], ratio in (0,1], defense in [0,1) required")
    validate_defense_arguments(parser, args)

    if args.device < 0 or not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        if args.device >= torch.cuda.device_count():
            parser.error("requested CUDA device does not exist")
        device = torch.device(f"cuda:{args.device}")

    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    models = list(dict.fromkeys(args.models))
    dataset = args.dataset.lower()
    stages = ("before", "poisoning_attacked", "poisoning_defended",
              "evasion_attacked", "evasion_defended")
    results = {stage: {name: [] for name in models} for stage in stages}

    for run_id in range(args.n_times):
        if args.saliency_defense:
            set_seed(args.saliency_seed + run_id)
        print("=======================================")
        print(">> Running {}-th time...".format(run_id))

        g, index_split = load_data(args.dataset, 0)
        g = g.to(device)
        index_split = {key: value.to(device) for key, value in index_split.items()}
        in_dim = g.ndata['feature'].shape[1]
        hid_dim = args.hid_dim
        out_dim = int(g.ndata['label'].max().item()) + 1

        # ---------------------------------------------------------------
        # Stage A: clean victim training and, for evasion, clean proxy.
        # ---------------------------------------------------------------
        clean_models, snapshots = {}, {}
        if args.before or args.evasion:
            for name in models:
                victim = VictimModel(in_dim, hid_dim, out_dim, device, name=name)
                victim.optimize(g, index_split, args.epochs, args.lr, args.patience)
                if args.before:
                    _record(results, "before", name, victim.eval(g, index_split))
                if args.evasion:
                    network = get_inner_torch_model(victim)
                    network.eval()
                    network.requires_grad_(False)
                    snapshots[name] = module_snapshot(network)
                    network.to("cpu")
                    clean_models[name] = victim
                del victim
                _empty_cache(device)

        if not (args.poison or args.evasion):
            _report(results, models)
            continue

        clean_proxy = None
        if args.saliency_defense and args.evasion:
            print(">> Training evasion proxy on clean graph BEFORE attack...")
            clean_proxy = train_defense_proxy(g, index_split, args, out_dim)
            clean_proxy.eval()
            clean_proxy.requires_grad_(False)
            clean_proxy.to("cpu")
            _empty_cache(device)

        # ---------------------------------------------------------------
        # Stage B: unchanged UFA perturbation, or external evasion graph.
        # ---------------------------------------------------------------
        start_time = time.time()
        if args.attacked_graph_path:
            path = Path(args.attacked_graph_path.format(run=run_id, dataset=args.dataset))
            g_attack = _load_evasion_graph(path, g, args, device)
            uncertainty = None  # Evasion never re-optimizes victims.
            print(">> Loaded evasion graph:", path)
        else:
            if args.evasion and args.saliency_defense:
                print(">> Evasion evaluates UFA perturbations on frozen clean victims; "
                      "Attacker itself is unchanged and not target-specific.")
            attack_input = _copy_graph(g)
            attacker = Attacker(attack_input, in_dim, hid_dim, out_dim, device, args)
            g_attack, uncertainty = attacker.attack(attack_input, index_split)
            del attacker, attack_input
            # Preserve the original UFA output name.
            _save_graph(g_attack, output_dir / f"{dataset}_ufa.bin")
            if args.saliency_defense:
                _save_graph(g_attack, output_dir / f"{dataset}_ufa_run{run_id}.bin")

        print(">> Finish attack, cost {:.4f}s.".format(time.time() - start_time))
        del g
        _empty_cache(device)

        # ---------------------------------------------------------------
        # Stage C: poisoning. Train attacked and defended victims
        # independently; the proxy is fitted on the attacked graph.
        # ---------------------------------------------------------------
        if args.poison:
            print("================Poisoning Attack Start================")
            for name in models:
                victim = VictimModel(in_dim, hid_dim, out_dim, device, name=name)
                victim.re_optimize(g_attack, uncertainty, index_split,
                                   args.epochs, args.lr, args.patience, args.defense)
                _record(results, "poisoning_attacked", name, victim.eval(g_attack, index_split))
                del victim
                _empty_cache(device)

            if args.saliency_defense:
                print("================Poisoning Defense Start================")
                g_def, history = run_poisoning_defense(g_attack, index_split, args, out_dim)
                _save_graph(g_def, output_dir / f"{dataset}_poisoning_gradient_def_run{run_id}.bin")
                if args.save_saliency:
                    save_defense_history(history, output_dir, dataset, "poisoning", run_id)
                for name in models:
                    victim = VictimModel(in_dim, hid_dim, out_dim, device, name=name)
                    victim.re_optimize(g_def, uncertainty, index_split,
                                       args.epochs, args.lr, args.patience, args.defense)
                    _record(results, "poisoning_defended", name, victim.eval(g_def, index_split))
                    del victim
                    _empty_cache(device)
                del g_def, history
                _empty_cache(device)

        # ---------------------------------------------------------------
        # Stage D: evasion. Use the same clean-trained, frozen target
        # weights for attacked and defended graphs. No victim retraining.
        # ---------------------------------------------------------------
        if args.evasion:
            print("================Evasion Attack Start================")
            g_def = None
            if args.saliency_defense:
                print("================Evasion Defense Start================")
                clean_proxy.to(device)
                proxy_snapshot = module_snapshot(clean_proxy)
                g_def, history = run_evasion_defense(clean_proxy, g_attack, index_split, args)
                assert_module_unchanged(clean_proxy, proxy_snapshot, "evasion proxy")
                del clean_proxy, proxy_snapshot
                _save_graph(g_def, output_dir / f"{dataset}_evasion_gradient_def_run{run_id}.bin")
                if args.save_saliency:
                    save_defense_history(history, output_dir, dataset, "evasion", run_id)
                del history
                _empty_cache(device)

            for name in models:
                victim = clean_models.pop(name)
                network = get_inner_torch_model(victim)
                network.to(device)
                network.eval()
                network.requires_grad_(False)
                assert_module_unchanged(network, snapshots[name], name)
                with torch.no_grad():
                    _record(results, "evasion_attacked", name, victim.eval(g_attack, index_split))
                    if g_def is not None:
                        _record(results, "evasion_defended", name, victim.eval(g_def, index_split))
                assert_module_unchanged(network, snapshots[name], name)
                del victim, network
                snapshots.pop(name)
                _empty_cache(device)

            if g_def is not None:
                del g_def
            _empty_cache(device)

        del g_attack, uncertainty, clean_models, snapshots
        _empty_cache(device)
        _report(results, models)


if __name__ == '__main__':
    main()
