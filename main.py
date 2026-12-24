import torch
import torch.nn as nn
import torch.optim as optim
import time
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


class HNERecTorch(nn.Module):
    def __init__(self, pnum, opnum, knum, ratedim, piddim, opiddim, kdim, pid_metapaths, opid_metapaths,
                 steps,reg_u, reg_v, reg_s1, reg_s2,scale):
        super(HNERecTorch, self).__init__()

        # 定义参数
        self.pnum = pnum
        self.opnum = opnum
        self.knum = knum
        self.ratedim = ratedim
        self.piddim = piddim
        self.opiddim = opiddim
        self.kdim = kdim

        self.steps = steps

        self.U = nn.Parameter(torch.randn(pnum, ratedim) * scale)
        self.V = nn.Parameter(torch.randn(opnum, ratedim) * scale)
        self.S = nn.Parameter(torch.randn(knum, ratedim) * scale)
        self.pid_metapathnum = len(pid_metapaths)
        self.opid_metapathnum = len(opid_metapaths)
        self.metapath_att_user = nn.Parameter(torch.randn(self.piddim)* scale)
        self.metapath_att_item = nn.Parameter(torch.randn(self.opiddim)* scale)
        self.X, self.pid_metapathdims = self.load_embedding(pid_metapaths, pnum)
        self.Y, self.opid_metapathdims = self.load_embedding(opid_metapaths, opnum)
        self.Wu = {}
        self.bu = {}
        for k in range(self.pid_metapathnum):
            self.Wu[k] = nn.Parameter(torch.randn(self.piddim, self.pid_metapathdims[k]) * scale)
            self.bu[k] = nn.Parameter(torch.randn(self.piddim) * scale)

        self.Wv = {}
        self.bv = {}
        for k in range(self.opid_metapathnum):
            self.Wv[k] = nn.Parameter(torch.randn(self.opiddim, self.opid_metapathdims[k]) * scale)
            self.bv[k] = nn.Parameter(torch.randn(self.opiddim) * scale)

        
        self.mlp_U = nn.Sequential(
            nn.Linear(self.ratedim, 32),
            nn.LeakyReLU(negative_slope=0.1),#nn.LeakyReLU(negative_slope=0.01),
            
        )
        self.en_U = nn.Sequential(
            nn.Linear(32, self.ratedim),
            nn.LeakyReLU(negative_slope=0.1),
        )
        self.mlp_S = nn.Sequential(
            nn.Linear(self.ratedim, 32),
            nn.LeakyReLU(negative_slope=0.1),#nn.LeakyReLU(negative_slope=0.01),
        )
        self.en_S = nn.Sequential(
            nn.Linear(32, self.ratedim),
            nn.LeakyReLU(negative_slope=0.1),
        )
        self.en_V = nn.Sequential(
            nn.Linear(32, self.ratedim),
            nn.LeakyReLU(negative_slope=0.1),
        )

        self.mlp_V = nn.Sequential(
            nn.Linear(self.ratedim, 32),
            nn.LeakyReLU(negative_slope=0.1),
        )
        self.uq = nn.Linear(self.piddim, self.piddim)
        self.uk = nn.Linear(self.piddim, self.piddim)
        self.uv = nn.Linear(self.piddim, self.piddim)

        self.vq = nn.Linear(self.piddim, self.piddim)
        self.vk = nn.Linear(self.piddim, self.piddim)
        self.vv = nn.Linear(self.piddim, self.piddim)
        self.sq = nn.Linear(self.piddim, self.piddim)
        self.sk = nn.Linear(self.piddim, self.piddim)
        self.sv = nn.Linear(self.piddim, self.piddim)

        self.layer_norm1 = nn.LayerNorm(self.piddim)
        self.layer_norm2 = nn.LayerNorm(self.piddim)
        self.layer_norm3 = nn.LayerNorm(self.piddim)
        self.softmax = nn.Softmax(dim=-1)


    def cal_u(self, i):
        """计算 ui"""
        ui = torch.zeros(self.piddim)
        mp_type_att = []
        for k in range(self.pid_metapathnum):
            weighted_sum = torch.matmul(self.Wu[k], self.X[i][k]) + self.bu[k]
            transformed = torch.tanh(weighted_sum)
            mp_type_att.append(self.metapath_att_user.matmul(transformed.t()))
        mp_type_att = torch.stack(mp_type_att)
        mp_type_att = F.softmax(mp_type_att, dim=0)
        for k in range(self.pid_metapathnum):
            ui += mp_type_att[k] *self.X[i][k]
        return torch.sigmoid(ui)

    def cal_v(self, j):
        """计算 vj"""
        vj = torch.zeros(self.opiddim)
        mp_type_att = []
        for k in range(self.opid_metapathnum):
            weighted_sum = torch.matmul(self.Wv[k], self.Y[j][k]) + self.bv[k]
            transformed = torch.tanh(weighted_sum)
            mp_type_att.append(self.metapath_att_item.matmul(transformed.t()))
        mp_type_att = torch.stack(mp_type_att)
        mp_type_att = F.softmax(mp_type_att, dim=0)
        for k in range(self.pid_metapathnum):
            vj += mp_type_att[k] * self.Y[j][k]
        return torch.sigmoid(vj)

    def load_embedding(self, metapaths, num):
        X = {}
        for i in range(num):
            X[i] = {}
        metapathdims = []
        ctn = 0
        for metapath in metapaths:
            sourcefile = 'data-cora/embeddings_32/' + metapath
            with open(sourcefile) as infile:
                k = int(infile.readline().strip().split(' ')[1])
                metapathdims.append(k)
                for i in range(num):
                    X[i][ctn] = torch.zeros(k)

                n = 0
                for line in infile.readlines():
                    n += 1
                    arr = line.strip().split(' ')
                    i = int(arr[0])
                    for j in range(k):
                        X[i][ctn][j] = float(arr[j + 1])
            ctn += 1
        return X, metapathdims

    def load_rating(self, trainfile, valfile, testfile):
        R_train = []
        R_val = []
        R_test = []
        with open(trainfile) as infile:
            for line in infile.readlines():
                pid, opid, rid,link = line.strip().split('\t')
                R_train.append([pid, opid,rid, link])
        with open(valfile) as infile:
            for line in infile.readlines():
                pid, opid, rid, link = line.strip().split('\t')
                R_val.append([pid, opid, rid, link])
        with open(testfile) as infile:
            for line in infile.readlines():
                pid, opid, rid, link = line.strip().split('\t')
                R_test.append([pid, opid, rid, link])
       
        return R_train, R_val, R_test

    def get_rating(self, i, j, k):
        """计算评分"""
        ui = self.cal_u(i)
        vj = self.cal_v(j)
        # 1. 通过 MLP 提取更深层次的特征
        U_i = self.mlp_U(self.U[i]) 
        V_i = self.mlp_V(self.V[j])  
        S_j = self.mlp_S(self.S[k])  

        Q1 = self.uq(U_i).unsqueeze(1) 
        K1 = self.uk(ui).unsqueeze(1)
        V1 = self.uv(ui)  # .unsqueeze(1)
        attn_score1 = torch.matmul(Q1, K1.T) / (self.piddim ** 0.5) 
        attn_weight = F.softmax(attn_score1, dim=-1) 
        attn_output = torch.matmul(attn_weight, V1)  
        outui = attn_output+U_i
        outui = self.layer_norm1(outui)

        Q2 = self.vq(V_i).unsqueeze(1) 
        K2 = self.vk(vj).unsqueeze(1)
        V2 = self.vv(vj)  

        attn_score2 = torch.matmul(Q2, K2.T) / (self.piddim ** 0.5)
        attn_weight2 = F.softmax(attn_score2, dim=-1)
        attn_output2 = torch.matmul(attn_weight2, V2) 
        outvj = attn_output2+V_i
        outvj = self.layer_norm2(outvj)

        Q3 = self.sq(S_j).unsqueeze(1) 
        K3 = self.sk(self.X[i][k - 1]).unsqueeze(1) 
        V3 = self.sv(self.X[i][k - 1])  
        attn_score3 = torch.matmul(Q3, K3.T) / (self.piddim ** 0.5) 
        attn_weight3 = F.softmax(attn_score3, dim=-1)
        attn_output3 = torch.matmul(attn_weight3, V3) 
        outsk = attn_output3 + S_j
        outsk = self.layer_norm3(outsk)

        outui = self.en_U(outui)
        outvj = self.en_V(outvj)
        outsk = self.en_S(outsk)

        pred = torch.dot(outui, outvj * outsk)
        return pred

    def forward(self,R):
        """前向传播"""
        loss = 0
        for pid, opid, rid, link in R:
            i, j, k = int(pid), int(opid), int(rid)
            r = float(link)
            r_pred = self.get_rating(i, j, k)
            loss += (r - r_pred) ** 2
        return loss / len(R)

    def Mtrain(self, model, train_data,val_data,test_data, lr=0.001, epochs=100,reg_lamba=0.01):
        """训练函数"""
        optimizer = optim.Adam(model.parameters(), lr=lr,weight_decay=reg_lamba)
        minRMSE = 100
        minMAE = 100

        everyRoundRMSE = [0.0] * (self.steps + 1)
        everyRoundMAE = [0.0] * (self.steps + 1)
        everyRoundRMSE[0] = minRMSE
        everyRoundMAE[0] = minMAE

        everyRoundRMSE2 = [0.0] * (self.steps + 1)
        everyRoundMAE2 = [0.0] * (self.steps + 1)
        everyRoundRMSE2[0] = minRMSE
        everyRoundMAE2[0] = minMAE
        tr = 0
        flagRMSE = 1
        flagMAE = 1
        minRMSERound = 0
        minMAERound = 0
        starttime = time.perf_counter()

        for epoch in range(epochs):
            epoch = epoch+1
            # roundstarttime = time.perf_counter()
            model.train()  
            optimizer.zero_grad()  
            loss = model(train_data)  
            loss.backward()  
            
            optimizer.step()  
            roundendtime = time.perf_counter()
            
            everyRoundRMSE[epoch], everyRoundMAE[epoch] = self.evaluate(model,val_data)
            everyRoundRMSE2[epoch], everyRoundMAE2[epoch] = self.evaluate(model, test_data)
            print(epoch,':',  everyRoundRMSE[epoch],',',everyRoundMAE[epoch],',',everyRoundRMSE2[epoch],',', everyRoundMAE2[epoch])
            if (everyRoundRMSE[epoch - 1] - everyRoundRMSE[epoch] > 0.00001):
                if (minRMSE > everyRoundRMSE[epoch]):
                    minRMSE = everyRoundRMSE[epoch]
                    minRMSERound = epoch
                flagRMSE = 0
                tr = 0

            if (everyRoundMAE[epoch - 1] - everyRoundMAE[epoch] > 0.00001):
                if (minMAE > everyRoundMAE[epoch]):
                    minMAE = everyRoundMAE[epoch]
                    minMAERound = epoch
                flagMAE = 0
                tr = 0

            if (flagRMSE & flagMAE):
                tr = tr+1
                if (tr == 2):
                    break

            flagRMSE = 1
            flagMAE = 1

        endtime = time.perf_counter()
        print(f"totaltime:{endtime-starttime}")
        print("validation minRMSE:", minRMSE, "  minRSMERound", minRMSERound, "\n")
        print("validation minMAE:", minMAE, "  minMAERound", minMAERound, "\n")
        print("testing minRMSE:", everyRoundRMSE2[minRMSERound], "  minRSMERound", minRMSERound, "\n")
        print("testing minMAE:", everyRoundMAE2[minMAERound], "  minMAERound", minMAERound, "\n")

    def evaluate(self, model, data):
        """验证或测试函数"""
        model.eval() 
        with torch.no_grad():  
            square = 0
            absCount = 0
            for pid, opid, rid, link in data:
                i, j, k = int(pid), int(opid), int(rid)
                r_t = float(link)
                r_p = self.get_rating(i, j, k)
                square += (r_p - r_t) ** 2
                absCount += torch.abs(r_p - r_t)
            rmse = torch.sqrt(square/len(data)).item()
            mae = absCount/len(data)
            mae = mae.item() if isinstance(mae, torch.Tensor) else mae
        return rmse, mae

if __name__ == "__main__":
    pnum, opnum, knum = 17412, 17412, 3#需要根据数据集更改（dblp：4058，4）（aminer：8053，3）
    ratedim, piddim, opiddim, kdim = 20,32,32,20
    trainfile, valfile, testfile = [f"data-cora/data/bsp_{part}.txt" for part in ("tr", "va", "te")]
    steps = 1000
   
    reg_u, reg_v, reg_s1, reg_s2 = 0.8,0.8,0.8,0.8#没有用
    opid_metapaths = ['apa.embedding', 'aptpa.embedding']  # cora，其他数据集也要更改
    pid_metapaths = ['apa.embedding', 'aptpa.embedding']
    
    scale = 0.005#0.05

    for i in range(0, 5):
        model = HNERecTorch(pnum, opnum, knum, ratedim, piddim, opiddim, kdim,
                        pid_metapaths, opid_metapaths,
                        steps,reg_u, reg_v, reg_s1, reg_s2,scale)
        R, val, T = model.load_rating(trainfile, valfile, testfile)
        model.Mtrain(model, R,val,T, lr=0.0005, epochs=200,reg_lamba=0.001)
