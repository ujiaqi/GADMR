import torch.nn as nn
from model import Model
from utils import *
from sklearn.metrics import roc_auc_score
import random
import os
import dgl
import argparse
from tqdm import tqdm

mse_loss = nn.MSELoss(reduction='mean')


def set_seed(seed):
    """
    Set random seeds for reproducibility.

    Args:
        seed (int): The random seed value.
    """
    dgl.random.seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['OMP_NUM_THREADS'] = '1'


def train(model, optimiser, num_epoch, nb_nodes, dgl_graph, batch_num, ft_size, adj, features,
          cos_loss, batch_size, alpha, beta):
    """
    Train the GADMR model.

    Returns:
        int: The epoch with the best performance.
    """
    best = 1e9
    best_t = 0

    with tqdm(total=num_epoch) as pbar:
        pbar.set_description('Training')
        for epoch in range(num_epoch):
            subgraph_size = 4

            model.train()
            all_idx = list(range(nb_nodes))
            random.shuffle(all_idx)
            total_loss = 0.

            subgraphs = generate_rwr_subgraph(dgl_graph, subgraph_size)

            for batch_idx in range(batch_num):

                optimiser.zero_grad()

                is_final_batch = (batch_idx == (batch_num - 1))

                if not is_final_batch:
                    idx = all_idx[batch_idx * batch_size: (batch_idx + 1) * batch_size]
                else:
                    idx = all_idx[batch_idx * batch_size:]

                cur_batch_size = len(idx)

                ba = []
                bf = []
                added_adj_zero_row = torch.zeros((cur_batch_size, 1, subgraph_size)).cuda()
                added_adj_zero_col = torch.zeros((cur_batch_size, subgraph_size + 1, 1)).cuda()
                added_adj_zero_col[:, -1, :] = 1.
                added_feat_zero_row = torch.zeros((cur_batch_size, 1, ft_size)).cuda()

                for i in idx:
                    cur_adj = adj[:, subgraphs[i], :][:, :, subgraphs[i]]
                    cur_feat = features[:, subgraphs[i], :]
                    ba.append(cur_adj)
                    bf.append(cur_feat)

                ba = torch.cat(ba)
                ba = torch.cat((ba, added_adj_zero_row), dim=1)
                ba = torch.cat((ba, added_adj_zero_col), dim=2)
                bf = torch.cat(bf)
                bf = torch.cat((bf[:, :-1, :], added_feat_zero_row, bf[:, -1:, :]), dim=1)

                sub_1_en, node_1_en, sub_1_de, node_1_de, sub_2_de, node_2_de, sub_en, node_en = model(bf, ba)

                loss_all = beta * ((1-alpha) * (1-cos_loss(sub_1_en, node_1_de) + alpha*(1-cos_loss(sub_1_de, node_1_en)) )) + \
                           (1-beta) * (alpha * (1-cos_loss(sub_2_de, node_en)) + (1-alpha) * ((1-cos_loss(sub_en, node_2_de)) ))              # loss_all = alpha * (1 - cos_loss(sub_1_de, node_1_en)) + (1 - alpha) * ((1 - cos_loss(sub_1_en, node_1_de)))
                loss = torch.mean(loss_all)
                # print(loss_all)

                loss.backward()
                optimiser.step()

                loss = loss.detach().cpu().numpy()

                if not is_final_batch:
                    total_loss += loss

            mean_loss = (total_loss * batch_size + loss * cur_batch_size) / nb_nodes

            if mean_loss < best:
                best = mean_loss
                best_t = epoch
                cnt_wait = 0
                torch.save(model.state_dict(), 'best_model.pkl')
            else:
                cnt_wait += 1

            pbar.set_postfix(loss=mean_loss)
            pbar.update(1)
    return best_t


def valuation(model, optimiser, nb_nodes, dgl_graph, batch_num, ft_size, adj, features, cos_loss,
              best_t, label, batch_size, auc_test_rounds, alpha, beta):
    """
    Evaluate the trained GADMR model using ROC-AUC score.

    Returns:
        float: The average ROC-AUC score over multiple rounds.
    """
    print('\\Loading {}th epoch'.format(best_t))
    model.load_state_dict(torch.load('best_model.pkl'))
    multi_round_ano_score = np.zeros((auc_test_rounds, nb_nodes))
    with tqdm(total=auc_test_rounds) as pbar_test:
        pbar_test.set_description('Testing')

        for round in range(auc_test_rounds):
            model.eval()
            all_idx = list(range(nb_nodes))
            random.shuffle(all_idx)

            subgraphs = generate_rwr_subgraph(dgl_graph, 4)

            for batch_idx in range(batch_num):

                optimiser.zero_grad()

                is_final_batch = (batch_idx == (batch_num - 1))

                if not is_final_batch:
                    idx = all_idx[batch_idx * batch_size: (batch_idx + 1) * batch_size]
                else:
                    idx = all_idx[batch_idx * batch_size:]

                cur_batch_size = len(idx)

                ba = []
                bf = []
                added_adj_zero_row = torch.zeros((cur_batch_size, 1, 4)).cuda()
                added_adj_zero_col = torch.zeros((cur_batch_size, 4 + 1, 1)).cuda()
                added_adj_zero_col[:, -1, :] = 1.
                added_feat_zero_row = torch.zeros((cur_batch_size, 1, ft_size)).cuda()

                for i in idx:
                    cur_adj = adj[:, subgraphs[i], :][:, :, subgraphs[i]]
                    cur_feat = features[:, subgraphs[i], :]
                    ba.append(cur_adj)
                    bf.append(cur_feat)

                ba = torch.cat(ba)
                ba = torch.cat((ba, added_adj_zero_row), dim=1)
                ba = torch.cat((ba, added_adj_zero_col), dim=2)
                bf = torch.cat(bf)
                bf = torch.cat((bf[:, :-1, :], added_feat_zero_row, bf[:, -1:, :]), dim=1)

                with torch.no_grad():
                    sub_1_en, node_1_en, sub_1_de, node_1_de, sub_2_de, node_2_de, sub_en, node_en = model(bf, ba)

                loss_all = beta * ((1-alpha) * (1-cos_loss(sub_1_en, node_1_de) + alpha*(1-cos_loss(sub_1_de, node_1_en)) )) + \
                           (1-beta) * (alpha * (1-cos_loss(sub_2_de, node_en)) + (1-alpha) * ((1-cos_loss(sub_en, node_2_de)) ))

                multi_round_ano_score[round, idx] = loss_all.cpu().numpy()

            pbar_test.update(1)

    ano_score_final = np.mean(multi_round_ano_score, axis=0)
    auc = roc_auc_score(label, ano_score_final)

    # print('AUC:{:.4f}'.format(auc))
    return auc


def init_arch(dataset, readout, weight_decay, param_list):
    """
    Initialize the model architecture and training parameters.
    """
    lr, embedding_dim, batch_size, auc_test_rounds, num_epoch, beta, alpha = param_list

    adj, features, idx_train, idx_val, \
    idx_test, ano_label, str_ano_label, attr_ano_label = load_mat(dataset)
    # features, _ = preprocess_features(features)
    features = features.todense()
    dgl_graph = adj_to_dgl_graph(adj)
    nb_nodes = features.shape[0]
    ft_size = features.shape[1]
    print(nb_nodes)

    adj = normalize_adj(adj)
    adj = (adj + sp.eye(adj.shape[0])).todense()
    features = torch.FloatTensor(features[np.newaxis]).cuda()
    adj = torch.FloatTensor(adj[np.newaxis]).cuda()

    batch_num = nb_nodes // batch_size + 1

    model = Model(ft_size, embedding_dim, readout).cuda()

    optimizer = torch.optim.Adam(model.parameters(), lr,
                                 weight_decay=weight_decay)

    cos_loss = torch.nn.CosineSimilarity().cuda()

    best_t = train(model, optimizer, num_epoch, nb_nodes, dgl_graph, batch_num,
                   ft_size, adj, features, cos_loss, batch_size,
                   alpha, beta)

    auc = valuation(model, optimizer, nb_nodes, dgl_graph, batch_num,
              ft_size, adj, features, cos_loss,best_t, ano_label, batch_size, auc_test_rounds,
                    alpha, beta)

    print(f'Result AUC: {auc}')


if __name__ == '__main__':
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    if torch.cuda.is_available():
        print("Using CUDA!")
    else:
        raise "CAN'T USE CUDA!"
    # Set argument
    parser = argparse.ArgumentParser(description='GADMR')
    parser.add_argument('--dataset', type=str, default='cora')
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=66)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--embedding_dim', type=int, default=64)
    parser.add_argument('--batch_size', type=int, default=300)
    parser.add_argument('--auc_test_rounds', type=int, default=60)
    parser.add_argument('--num_epoch', type=int, default=60)
    parser.add_argument('--beta', type=float, default=0.1)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--readout', type=str, default='avg')
    args = parser.parse_args()

    print('Dataset: ', args.dataset)

    set_seed(args.seed)

    params = (args.lr, args.embedding_dim, args.batch_size, args.auc_test_rounds, args.num_epoch, args.beta, args.alpha)
    init_arch(args.dataset, args.readout, args.weight_decay, params)







