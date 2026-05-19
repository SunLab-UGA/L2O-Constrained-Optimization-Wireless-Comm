import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import os

def ASR_gap(expected_WSR,hat_WSR):
    asr = torch.sum(hat_WSR/expected_WSR)/len(hat_WSR)
    return asr

def soft_loss_def(hat_WSR,vio_num):
    loss_layer = -torch.sum(hat_WSR)/len(hat_WSR)+vio_num/50
    return loss_layer

def hard_loss_def(hat_WSR):
    loss_layer = -torch.sum(hat_WSR)/len(hat_WSR)
    return loss_layer

class du_loss():
    def __init__(self):
        super(du_loss, self).__init__()

    def forward(self,v1,v2,v3,layer_outputs,H1,H2,H3,f1,f2,f3,r1,r2,r3,sigma,layer_num,P_max):
        v1H = torch.transpose(v1, 1, 2).conj()
        v2H = torch.transpose(v2, 1, 2).conj()
        v3H = torch.transpose(v3, 1, 2).conj()
        H1H = torch.transpose(H1, 1, 2).conj()
        H2H = torch.transpose(H2, 1, 2).conj()
        H3H = torch.transpose(H3, 1, 2).conj()
        expected_WSR =  f1 * (torch.log2(1+torch.real(H1H @ v1 @ v1H @ H1)/ torch.real(
                sigma + H1H @ v2 @ v2H @ H1 + H1H @ v3 @ v3H @ H1))) \
                      + f2 * (torch.log2(1+torch.real(H2H @ v2 @ v2H @ H2)/ torch.real(
                sigma + H2H @ v1 @ v1H @ H2 + H2H @ v3 @ v3H @ H2))) \
                      + f3 * (torch.log2(1+torch.real(H3H @ v3 @ v3H @ H3)/ torch.real(
                sigma + H3H @ v2 @ v2H @ H3 + H3H @ v1 @ v1H @ H3)))
        loss=0
        ASR_layer = []
        for i in range(layer_num):
            [v1_hat, v2_hat, v3_hat,vio_count,vio_level]=layer_outputs[i]
            v1H_hat = torch.transpose(v1_hat, 1, 2).conj()
            v2H_hat = torch.transpose(v2_hat, 1, 2).conj()
            v3H_hat = torch.transpose(v3_hat, 1, 2).conj()
            hat_WSR = f1 * (torch.log2(1+torch.real(H1H @ v1_hat @ v1H_hat @ H1)/ torch.real(
                sigma + H1H @ v2_hat @ v2H_hat @ H1 + H1H @ v3_hat @ v3H_hat @ H1))) \
                      + f2 * (torch.log2(1+torch.real(H2H @ v2_hat @ v2H_hat @ H2)/ torch.real(
                sigma + H2H @ v1_hat @ v1H_hat @ H2 + H2H @ v3_hat @ v3H_hat @ H2))) \
                      + f3 * (torch.log2(1+torch.real(H3H @ v3_hat @ v3H_hat @ H3)/ torch.real(
                sigma + H3H @ v2_hat @ v2H_hat @ H3 + H3H @ v1_hat @ v1H_hat @ H3)))
            loss = np.log2(i+1)*soft_loss_def(hat_WSR,vio_level)+loss
            asr = ASR_gap(expected_WSR,hat_WSR)
        print("\n last layer output")
        print(asr.detach().numpy())
        loss = loss/len(layer_outputs)/layer_num
        print("weighted layer output")
        print(loss.detach().numpy())
        return loss,asr.detach().numpy(),vio_count

class soft_penalty():
    def __init__(self):
        super(soft_penalty, self).__init__()
    def forward(self,v1,v2,v3,layer_outputs,H1,H2,H3,f1,f2,f3,r1,r2,r3,sigma,layer_num,P_max):
        v1H = torch.transpose(v1, 1, 2).conj()
        v2H = torch.transpose(v2, 1, 2).conj()
        v3H = torch.transpose(v3, 1, 2).conj()
        H1H = torch.transpose(H1, 1, 2).conj()
        H2H = torch.transpose(H2, 1, 2).conj()
        H3H = torch.transpose(H3, 1, 2).conj()
        expected_WSR =  f1 * (torch.log2(1+torch.real(H1H @ v1 @ v1H @ H1)/ torch.real(
                sigma + H1H @ v2 @ v2H @ H1 + H1H @ v3 @ v3H @ H1))) \
                      + f2 * (torch.log2(1+torch.real(H2H @ v2 @ v2H @ H2)/ torch.real(
                sigma + H2H @ v1 @ v1H @ H2 + H2H @ v3 @ v3H @ H2))) \
                      + f3 * (torch.log2(1+torch.real(H3H @ v3 @ v3H @ H3)/ torch.real(
                sigma + H3H @ v2 @ v2H @ H3 + H3H @ v1 @ v1H @ H3)))
        [v1_hat, v2_hat, v3_hat,vio_count,vio_level]=layer_outputs[0]
        v1H_hat = torch.transpose(v1_hat, 1, 2).conj()
        v2H_hat = torch.transpose(v2_hat, 1, 2).conj()
        v3H_hat = torch.transpose(v3_hat, 1, 2).conj()
        hat_WSR = f1 * (torch.log2(1+torch.real(H1H @ v1_hat @ v1H_hat @ H1)/ torch.real(
            sigma + H1H @ v2_hat @ v2H_hat @ H1 + H1H @ v3_hat @ v3H_hat @ H1))) \
                    + f2 * (torch.log2(1+torch.real(H2H @ v2_hat @ v2H_hat @ H2)/ torch.real(
            sigma + H2H @ v1_hat @ v1H_hat @ H2 + H2H @ v3_hat @ v3H_hat @ H2))) \
                    + f3 * (torch.log2(1+torch.real(H3H @ v3_hat @ v3H_hat @ H3)/ torch.real(
            sigma + H3H @ v2_hat @ v2H_hat @ H3 + H3H @ v1_hat @ v1H_hat @ H3)))
        loss = soft_loss_def(hat_WSR,vio_level)
        asr = ASR_gap(expected_WSR,hat_WSR)
        # print("\n last layer output")
        # print(asr.detach().numpy())
        loss = loss/len(layer_outputs)/layer_num
        # print("weighted layer output")
        # print(loss.detach().numpy())
        return loss,asr.detach().numpy(),vio_count

class hard_loss():
    def __init__(self):
        super(hard_loss, self).__init__()
    def forward(self,v1,v2,v3,layer_outputs,H1,H2,H3,f1,f2,f3,r1,r2,r3,sigma,layer_num,P_max):
        v1H = torch.transpose(v1, 1, 2).conj()
        v2H = torch.transpose(v2, 1, 2).conj()
        v3H = torch.transpose(v3, 1, 2).conj()
        H1H = torch.transpose(H1, 1, 2).conj()
        H2H = torch.transpose(H2, 1, 2).conj()
        H3H = torch.transpose(H3, 1, 2).conj()
        expected_WSR =  f1 * (torch.log2(1+torch.real(H1H @ v1 @ v1H @ H1)/ torch.real(
                sigma + H1H @ v2 @ v2H @ H1 + H1H @ v3 @ v3H @ H1))) \
                      + f2 * (torch.log2(1+torch.real(H2H @ v2 @ v2H @ H2)/ torch.real(
                sigma + H2H @ v1 @ v1H @ H2 + H2H @ v3 @ v3H @ H2))) \
                      + f3 * (torch.log2(1+torch.real(H3H @ v3 @ v3H @ H3)/ torch.real(
                sigma + H3H @ v2 @ v2H @ H3 + H3H @ v1 @ v1H @ H3)))
        [v1_hat, v2_hat, v3_hat,vio_count,vio_level]=layer_outputs[0]
        v1H_hat = torch.transpose(v1_hat, 1, 2).conj()
        v2H_hat = torch.transpose(v2_hat, 1, 2).conj()
        v3H_hat = torch.transpose(v3_hat, 1, 2).conj()
        hat_WSR = f1 * (torch.log2(1+torch.real(H1H @ v1_hat @ v1H_hat @ H1)/ torch.real(
            sigma + H1H @ v2_hat @ v2H_hat @ H1 + H1H @ v3_hat @ v3H_hat @ H1))) \
                    + f2 * (torch.log2(1+torch.real(H2H @ v2_hat @ v2H_hat @ H2)/ torch.real(
            sigma + H2H @ v1_hat @ v1H_hat @ H2 + H2H @ v3_hat @ v3H_hat @ H2))) \
                    + f3 * (torch.log2(1+torch.real(H3H @ v3_hat @ v3H_hat @ H3)/ torch.real(
            sigma + H3H @ v2_hat @ v2H_hat @ H3 + H3H @ v1_hat @ v1H_hat @ H3)))
        loss = hard_loss_def(hat_WSR)
        asr = ASR_gap(expected_WSR,hat_WSR)
        # print("\n last layer output")
        # print(asr.detach().numpy())
        loss = loss/len(layer_outputs)/layer_num
        # print("weighted layer output")
        # print(loss.detach().numpy())
        return loss,asr.detach().numpy(),vio_count
    

class du_loss_hop():
    def __init__(self):
        super(du_loss_hop, self).__init__()

    def forward(self,v1,v2,v3,layer_outputs,H1,H2,H3,f1,f2,f3,r1,r2,r3,sigma,layer_num,P_max):
        v1H = torch.transpose(v1, 1, 2).conj()
        v2H = torch.transpose(v2, 1, 2).conj()
        v3H = torch.transpose(v3, 1, 2).conj()
        H1H = torch.transpose(H1, 1, 2).conj()
        H2H = torch.transpose(H2, 1, 2).conj()
        H3H = torch.transpose(H3, 1, 2).conj()
        expected_WSR =  f1 * (torch.log2(1+torch.real(H1H @ v1 @ v1H @ H1)/ torch.real(
                sigma + H1H @ v2 @ v2H @ H1 + H1H @ v3 @ v3H @ H1))) \
                      + f2 * (torch.log2(1+torch.real(H2H @ v2 @ v2H @ H2)/ torch.real(
                sigma + H2H @ v1 @ v1H @ H2 + H2H @ v3 @ v3H @ H2))) \
                      + f3 * (torch.log2(1+torch.real(H3H @ v3 @ v3H @ H3)/ torch.real(
                sigma + H3H @ v2 @ v2H @ H3 + H3H @ v1 @ v1H @ H3)))
        loss=0
        ASR_layer = []
        for i in range(layer_num):
            [v1_hat, v2_hat, v3_hat,vio_count,vio_level]=layer_outputs[i]
            v1H_hat = torch.transpose(v1_hat, 1, 2).conj()
            v2H_hat = torch.transpose(v2_hat, 1, 2).conj()
            v3H_hat = torch.transpose(v3_hat, 1, 2).conj()
            hat_WSR = f1 * (torch.log2(1+torch.real(H1H @ v1_hat @ v1H_hat @ H1)/ torch.real(
                sigma + H1H @ v2_hat @ v2H_hat @ H1 + H1H @ v3_hat @ v3H_hat @ H1))) \
                      + f2 * (torch.log2(1+torch.real(H2H @ v2_hat @ v2H_hat @ H2)/ torch.real(
                sigma + H2H @ v1_hat @ v1H_hat @ H2 + H2H @ v3_hat @ v3H_hat @ H2))) \
                      + f3 * (torch.log2(1+torch.real(H3H @ v3_hat @ v3H_hat @ H3)/ torch.real(
                sigma + H3H @ v2_hat @ v2H_hat @ H3 + H3H @ v1_hat @ v1H_hat @ H3)))
            loss = np.log2(i+1)*hard_loss_def(hat_WSR)+loss
            asr = ASR_gap(expected_WSR,hat_WSR)
        print("\n last layer output")
        print(asr.detach().numpy())
        loss = loss/len(layer_outputs)/layer_num
        print("weighted layer output")
        print(loss.detach().numpy())
        return loss,asr.detach().numpy(),vio_count