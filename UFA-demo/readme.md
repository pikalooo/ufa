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

