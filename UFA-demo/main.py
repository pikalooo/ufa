import torch
import numpy as np
import argparse
import time
import dgl
from pathlib import Path

from model import VictimModel
from attack import Attacker
from utils import load_data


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
    return parser


def _report(models, ACC, SP, EO, prefix):
    str_format = lambda x, y: "{:.2f}±{:.2f}".format(
        np.mean(x[y]) * 100, np.std(x[y]) * 100)
    for model in models:
        print("\033[95m{}\033[0m".format(model))
        print(">> {} acc:{}".format(prefix, str_format(ACC, model)))
        print(">> {} sp:{}".format(prefix, str_format(SP, model)))
        print(">> {} eo:{}".format(prefix, str_format(EO, model)))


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
    if args.device < 0 or not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        if args.device >= torch.cuda.device_count():
            parser.error("requested CUDA device does not exist")
        device = torch.device(f"cuda:{args.device}")

    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    A_ACC = {model: [] for model in args.models}
    A_SP = {model: [] for model in args.models}
    A_EO = {model: [] for model in args.models}

    B_ACC = {model: [] for model in args.models}
    B_SP = {model: [] for model in args.models}
    B_EO = {model: [] for model in args.models}

    C_ACC = {model: [] for model in args.models}
    C_SP = {model: [] for model in args.models}
    C_EO = {model: [] for model in args.models}

    for i in range(args.n_times):
        print("=======================================")
        print(">> Running {}-th time...".format(i))
        g, index_split = load_data(args.dataset, 0)
        g = g.to(device)
        index_split = {key: value.to(device) for key, value in index_split.items()}
        in_dim = g.ndata['feature'].shape[1]
        hid_dim = args.hid_dim
        out_dim = int(g.ndata['label'].max().item()) + 1

        clean_models = {}
        if args.before or args.evasion:
            for model in args.models:
                victim_model = VictimModel(in_dim, hid_dim, out_dim, device, name=model)
                victim_model.optimize(g, index_split, args.epochs, args.lr, args.patience)
                if args.evasion:
                    clean_models[model] = victim_model
                if args.before:
                    acc, sp, eo = victim_model.eval(g, index_split)
                    B_ACC[model].append(acc)
                    B_SP[model].append(sp)
                    B_EO[model].append(eo)

        if not (args.poison or args.evasion):
            if args.before:
                _report(args.models, B_ACC, B_SP, B_EO, 'before')
            continue

        # Attack a separate graph; the clean graph must stay unchanged.
        g_attack = g.clone()
        # DGL clone can share feature storage: copy all feature tensors.
        for key, value in g.ndata.items():
            g_attack.ndata[key] = value.clone()
        for key, value in g.edata.items():
            g_attack.edata[key] = value.clone()

        start_time = time.time()
        attacker = Attacker(g_attack, in_dim, hid_dim, out_dim, device, args)
        g_attack, uncertainty = attacker.attack(g_attack, index_split)
        end_time = time.time()
        print(">> Finish attack, cost {:.4f}s.".format(end_time - start_time))

        dgl.save_graphs(str(output_dir / f"{args.dataset.lower()}_ufa.bin"),
                        [g_attack.to('cpu')])

        if args.poison:
            print("================Poisoning Attack Start================")
            for model in args.models:
                victim_model = VictimModel(in_dim, hid_dim, out_dim, device, name=model)
                victim_model.re_optimize(
                    g_attack, uncertainty, index_split, args.epochs,
                    args.lr, args.patience, args.defense)
                acc, sp, eo = victim_model.eval(g_attack, index_split)
                A_ACC[model].append(acc)
                A_SP[model].append(sp)
                A_EO[model].append(eo)
            print("================Poisoning Attack Finish================")

        if args.before:
            _report(args.models, B_ACC, B_SP, B_EO, 'before')
        if args.poison:
            _report(args.models, A_ACC, A_SP, A_EO, 'after')

        if args.evasion:
            print("================Evasion Attack Start================")
            for model in args.models:
                # Reuse weights fitted on the original clean graph.
                acc, sp, eo = clean_models[model].eval(g_attack, index_split)
                C_ACC[model].append(acc)
                C_SP[model].append(sp)
                C_EO[model].append(eo)

            print("================Evasion Attack Finished================")
            _report(args.models, C_ACC, C_SP, C_EO, 'after')


if __name__ == '__main__':
    main()
