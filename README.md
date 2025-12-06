### Graph Anomaly Detection via Multi-Scale Reconstruction of Graph Encoder-Decoder Networks

We provide the implementation of GADMR model, which is the source code for the paper "Graph Anomaly Detection via Multi-Scale Reconstruction of Graph Encoder-Decoder Networks"

The repository is organised as follows:

- dataset/: the directory of data sets. 
- model.py: model for GADMR.
- main.py: Training and final prediction.
- utils.py: Implement some additional processing functions.

### Requirements

- We experiment on CUDA 11.6 and torch 1.12.0
- Set up a new conda env and install necessary packages

```
conda create -n gadmr python=3.7
# NOTE "DGL==0.4.0". This is essential, otherwise errors may occur.
pip install -r requirements.txt
```

### How to use

1. You can modify the parameter settings in main.py, then run it directly.

```
python main.py
```

2. Run with parameterized command-line arguments, using the Cora dataset as an example

```
python main.py --dataset cora --lr 1e-3 --embedding_dim 64 --beta 0.1 --alpha 0.1
```

For more parameter settings, please refer to the specific code in main.py. 

We provide the dataset files for Cora, Pubmed, and Citeseer in the document. The dataset files for other datasets can be downloaded from this [repository](https://github.com/pygod-team/data).

# GADMR
