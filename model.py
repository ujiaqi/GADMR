import torch
import torch.nn as nn
import torch.nn.functional as F


class GCN(nn.Module):
    def __init__(self, in_ft, out_ft, act, dropout, bias=True):
        super(GCN, self).__init__()
        self.fc = nn.Linear(in_ft, out_ft, bias=False)
        self.act = nn.PReLU() if act == 'prelu' else act

        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_ft))
            self.bias.data.fill_(0.0)
        else:
            self.register_parameter('bias', None)

        for m in self.modules():
            self.weights_init(m)

    def weights_init(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, seq, adj, du, sparse=False):
        seq_fts = self.fc(seq)
        if sparse:
            out = torch.unsqueeze(torch.spmm(adj, torch.squeeze(seq_fts, 0)), 0)
        else:
            out = torch.bmm(adj, seq_fts)
        if self.bias is not None:
            out += self.bias

        return self.act(out)


class GraphConv(nn.Module):
    def __init__(self, input_dim, output_dim, bias=True):
        super(GraphConv, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(input_dim, output_dim))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(output_dim))
        else:
            self.bias = None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        # x has shape [batch_size, num_nodes, num_features]
        # adj has shape [batch_size, num_nodes, num_nodes]

        support = torch.matmul(x, self.weight)
        output = torch.bmm(adj, support)

        if self.bias is not None:
            output += self.bias.unsqueeze(0).expand_as(output)

        return output


class AvgReadout(nn.Module):
    def __init__(self):
        super(AvgReadout, self).__init__()

    def forward(self, seq):
        return torch.mean(seq, 1)


class MaxReadout(nn.Module):
    def __init__(self):
        super(MaxReadout, self).__init__()

    def forward(self, seq):
        return torch.max(seq, 1).values


class MinReadout(nn.Module):
    def __init__(self):
        super(MinReadout, self).__init__()

    def forward(self, seq):
        return torch.min(seq, 1).values


class WSReadout(nn.Module):
    def __init__(self):
        super(WSReadout, self).__init__()

    def forward(self, seq, query):
        query = query.permute(0, 2, 1)
        sim = torch.matmul(seq, query)
        sim = F.softmax(sim, dim=1)
        sim = sim.repeat(1, 1, 64)
        out = torch.mul(seq, sim)
        out = torch.sum(out, 1)
        return out


class Model(nn.Module):
    """
    Main model class for Graph Anomaly Detection with Multi-scale Reconstruction (GADMR).

    Args:
        n_in (int): Input feature dimension.
        n_h (int): Hidden dimension.
        readout (str): Type of readout function ('max', 'min', 'avg', 'weighted_sum').
    """
    def __init__(self, n_in, n_h, readout):
        super(Model, self).__init__()
        self.read_mode = readout
        self.fc = nn.Linear(n_in, n_h*2, bias=False)
        self.gcn1 = GraphConv(n_h*2, n_h)
        self.degcn1 = GraphConv(n_h, n_h*2)
        self.fc2 = nn.Linear(n_h * 2, n_in , bias=False)

        self.act = nn.ReLU()
        self.hidden_size=128
        # decode
        self.network = nn.Sequential(
            nn.Linear(n_h*4, self.hidden_size),
            nn.PReLU(),
            nn.Linear(self.hidden_size,self.hidden_size),
            nn.PReLU(),
            nn.Linear(self.hidden_size,n_in),
            nn.PReLU()
            )
        if readout == 'max':
            self.read = MaxReadout()
        elif readout == 'min':
            self.read = MinReadout()
        elif readout == 'avg':
            self.read = AvgReadout()
        elif readout == 'weighted_sum':
            self.read = WSReadout()

    def forward(self, seq1, adj, sparse=False):
        x = self.act(self.fc(seq1))

        h_row=self.act(self.gcn1(x, adj))

        h_sub_de_1 = self.act(self.degcn1(h_row, adj))

        h_sub_de_2 = self.act(self.fc2(h_sub_de_1))

        sub_1_en = self.read(x[:, : -1, :])
        sub_1_de = self.read(h_sub_de_1[:, : -1, :])
        sub_2_de = self.read(h_sub_de_2[:, : -1, :])

        node_1_en = x[:,-1, :]
        node_1_de = h_sub_de_1[:, -1, :]
        node_2_de = h_sub_de_2[:, -1, :]

        sub_en = self.read(seq1[:, : -1, :])
        node_en = seq1[:, -1, :]
        return sub_1_en, node_1_en, sub_1_de, node_1_de, sub_2_de, node_2_de, sub_en, node_en


