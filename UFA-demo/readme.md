python 3.8.2
Packages:

```
dgl-cu116==0.9.1
numpy==1.23.5
torch==1.12.1
cuda==11.6.1
scipy==1.10.1
scikit-learn==1.3.0
```

### Demo:

### Evaluation of classic GNN models in fairness poisoning attack and evasion attack
```
cd UFA

python main.py --dataset pokec_z --alpha 1e11 --beta 0.05 --node 100 --edge 50 --evasion True --device 0 --models 'GCN' 'GraphSAGE' 'APPNP' 'SGC'

python main.py --dataset pokec_n --alpha 1e12 --beta 0.05 --node 80 --edge 50 --evasion True --device 0 --models 'GCN' 'GraphSAGE' 'APPNP' 'SGC'

python main.py --dataset dblp --alpha 0.1 --beta 0.05 --node 30 --edge 25 --evasion True --device 0 --models 'GCN' 'GraphSAGE' 'APPNP' 'SGC'
```

### Evasion attack only

Note!! If you only intend to evaluate the fairness evasion attack, make sure to first run main.py to ensure that the corresponding poisoned data exists in the output directory output/{dataset}_ufa.bin.

```
cd UFA

python evasion_attack.py --dataset pokec_z --device 0 --models 'GCN' 'GraphSAGE' 'APPNP' 'SGC'

python evasion_attack.py --dataset pokec_n --device 0 --models 'GCN' 'GraphSAGE' 'APPNP' 'SGC'

python evasion_attack.py --dataset dblp --device 0 --models 'GCN' 'GraphSAGE' 'APPNP' 'SGC'
```

## Optional gradient edge defense

The multi-class, multi-sensitive-group UFA demo includes utility-preserving
gradient edge pruning for poisoning and evasion attacks. Enable it with
`--saliency_defense` (disabled by default).

```bash
cd UFA-demo

# Poisoning defense: train a proxy on the attacked graph and retrain victims.
python main.py --dataset pokec_n_new --models GCN --n_times 5 --poison True --evasion False --saliency_defense

# Evasion defense: train the proxy and victims on the clean graph; freeze both.
python main.py --dataset pokec_n_new --models GCN --n_times 5 --poison False --evasion True --saliency_defense
```

Use `--saliency_topk 200` to set the total logical-edge deletion budget,
`--fairness_objective dp_eo` to combine soft-DP and soft-EO, and
`--edge_grad_chunk_size 8192` to limit temporary sparse-gradient buffers.
Add `--save_saliency` to save deletion histories under `output/`.

The defense uses a separate sparse GCN proxy and removes whole logical edges; it does not assign continuous weights to the final graph. Proxy utility guards are not guarantees of victim-model accuracy. For target-specific evasion experiments, supply `--attacked_graph_path PATH` with `--poison False`; otherwise the existing UFA perturbation is evaluated on frozen victims.

The supplied defense defaults to `--saliency_split test` (full-information transductive evaluation); such test metrics are not independent held-out results. Use `--saliency_split val --utility_split train --guard_split val` to avoid using test nodes for defense selection. This does not change the original UFA attack's information-access assumptions.


