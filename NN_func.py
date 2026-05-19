import numpy
import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
from proj_function import hop,dc3,vanilla,du_hop
import util
class DU_layer(nn.Module):
    '''
    The core part of DU to unfold the iterative algorithm with learnable parameters
    '''
    def __init__(self,proj_func):
        super(DU_layer, self).__init__()
        self.weights_v0 = nn.Parameter(torch.randn(1, 1, 1) / 20)
        self.weights_v1 = nn.Parameter(torch.randn(1, 1, 1) / 20)
        self.weights_v2 = nn.Parameter(torch.randn(1, 1, 1) / 20)
        self.weights_v3 = nn.Parameter(torch.randn(1, 1, 1) / 20)

        self.weights_v11 = nn.Parameter(torch.randn(1, 1, 1) / 20)
        self.weights_v12 = nn.Parameter(torch.randn(1, 1, 1) / 20)
        self.weights_v13 = nn.Parameter(torch.randn(1, 1, 1) / 20)
        self.weights_v14 = nn.Parameter(torch.randn(1, 1, 1) / 20)

        self.weights_v21 = nn.Parameter(torch.randn(1, 1, 1) / 20)
        self.weights_v22 = nn.Parameter(torch.randn(1, 1, 1) / 20)
        self.weights_v23 = nn.Parameter(torch.randn(1, 1, 1) / 20)
        self.weights_v24 = nn.Parameter(torch.randn(1, 1, 1) / 20)

        self.weights_v31 = nn.Parameter(torch.randn(1, 1, 1) / 20)
        self.weights_v32 = nn.Parameter(torch.randn(1, 1, 1) / 20)
        self.weights_v33 = nn.Parameter(torch.randn(1, 1, 1) / 20)
        self.weights_v34 = nn.Parameter(torch.randn(1, 1, 1) / 20)
        if proj_func == 'hop':
            self.proj_func = du_hop()
        if proj_func == 'dc3':
            self.proj_func = dc3()
        if proj_func == 'vanilla':
            self.proj_func = vanilla()
        
    def forward(self,H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max, v1, v2, v3, H1H,H2H,H3H,v1_int,v2_int,v3_int):

        v1H = torch.transpose(v1, 1, 2).conj()
        v2H = torch.transpose(v2, 1, 2).conj()
        v3H = torch.transpose(v3, 1, 2).conj()

        H1V1 = H1H@v1@v1H@H1
        H1V2 = H1H@v2@v2H@H1
        H1V3 = H1H@v3@v3H@H1

        H2V2 = H2H@v2@v2H@H2
        H2V1 = H2H@v1@v1H@H2
        H2V3 = H2H@v3@v3H@H2 

        H3V3 = H3H@v3@v3H@H3 
        H3V1 = H3H@v1@v1H@H3
        H3V2 = H3H@v2@v2H@H3

        z1 = ((H1H@v1))/torch.real(sigma+H1V2+H1V3)
        z2 = ((H2H@v2))/torch.real(sigma+H2V1+H2V3)
        z3 = ((H3H@v3))/torch.real(sigma+H3V1+H3V2)

        z1_conj = torch.conj(z1)
        z2_conj = torch.conj(z2)
        z3_conj = torch.conj(z3)

        
        GD_v1 = 2 * (self.weights_v11 * f1 * (H1 * z1_conj) / (1 + torch.real(
            torch.real(2 * z1_conj * H1H @ v1) - z1_conj * (sigma + H1V2 + H1V3) * z1))) \
                - 2 * self.weights_v12 * f2 * H2 @ H2H * z2 * z2_conj / (1 + torch.real(
            torch.real(2 * z2_conj * H2H @ v2) - z2_conj * (sigma + H2V1 + H2V3) * z2)) @ v1 \
                - 2 * self.weights_v13 * f3 * H3 @ H3H * z3 * z3_conj / (1 + torch.real(
            torch.real(2 * z3_conj * H3H @ v3) - z3_conj * (sigma + H3V2 + H3V1) * z3)) @ v1 \

        assert not torch.isnan(GD_v1).any(), "Tensor contains NaNs"

        GD_v2 = 2 * (self.weights_v21 * f2 * (H2 * z2_conj) / (1 + torch.real(
            torch.real(2 * z2_conj * H2H @ v2) - z2_conj * (sigma + H2V1 + H2V3) * z2))) \
                - 2 * self.weights_v22 * f1  * H1 @ H1H * z1 * z1_conj / ((1 + torch.real(
            torch.real(2 * z1_conj * H1H @ v1) - z1_conj * (sigma + H1V2 + H1V3) * z1))) @ v2 \
                - 2 * self.weights_v23 * f3  * H3 @ H3H * z3 * z3_conj / ((1 + torch.real(
            torch.real(2 * z3_conj * H3H @ v3) - z3_conj * (sigma + H3V2 + H3V1) * z3))) @ v2 \
        
        assert not torch.isnan(GD_v2).any(), "Tensor contains NaNs"
        
        GD_v3 = 2 * (self.weights_v31 * f3 * (H3 * z3_conj) / (1 + torch.real(
            torch.real(2 * z3_conj * H3H @ v3) - z3_conj * (sigma + H3V2 + H3V1) * z3))) \
                - 2 * self.weights_v32 * f2 * H2 @ H2H * z2 * z2_conj / (1 + torch.real(
            torch.real(2 * z2_conj * H2H @ v2) - z2_conj * (sigma + H2V1 + H2V3) * z2)) @ v3 \
                - 2 * self.weights_v33 * f1 * H1 @ H1H * z1 * z1_conj / (1 + torch.real(
            torch.real(2 * z1_conj * H1H @ v1) - z1_conj * (sigma + H1V2 + H1V3) * z1)) @ v3 \
        
        assert not torch.isnan(GD_v3).any(), "Tensor contains NaNs"

        # Gradient update
        v1_ini = v1 + (self.weights_v1)*GD_v1
        assert not torch.isnan(v1_ini).any(), "Tensor contains NaNs"
        v2_ini = v2 + (self.weights_v2)*GD_v2
        assert not torch.isnan(v2_ini).any(), "Tensor contains NaNs"
        v3_ini = v3 + (self.weights_v3)*GD_v3
        assert not torch.isnan(v3_ini).any(), "Tensor contains NaNs"
        predicted_results = util.var_cat(v1_ini, v2_ini, v3_ini)
        v1_test, v2_test, v3_test = util.results_decomp(predicted_results)
        # ---- PGD ---- #
        v1_update,v2_update,v3_update = self.proj_func(H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max, predicted_results, H1H,H2H,H3H,v1_int,v2_int,v3_int)
        # ---- violation feedback ---- #
        assert not torch.isnan(v1_update).any(), "Tensor contains NaNs"
        assert not torch.isnan(v2_update).any(), "Tensor contains NaNs"
        assert not torch.isnan(v3_update).any(), "Tensor contains NaNs"
        counter_num,negative_count,cont_tensor = util.violation_feedback(v1_update, v2_update, v3_update, sigma, P_max, r1, r2, r3,H1, H2, H3, H1H, H2H, H3H)
        return  v1_update,v2_update,v3_update,counter_num,negative_count

class nn_mode(nn.Module):
    '''
    common NN model with projection function to regress the results
    '''
    def __init__(self,proj_func):
        super(nn_mode, self).__init__()
        self.proj_type = proj_func
        if proj_func == 'hop':
            self.proj_func = hop()
        if proj_func == 'dc3':
            self.proj_func = dc3()
        if proj_func == 'vanilla':
            self.proj_func = vanilla()
        # self.linear_layer1 = nn.Linear(128, 512)
        self.linear_layer1 = nn.Linear(120, 512)

        self.linear_layer2 = nn.Linear(512, 512)
        # self.linear_layer3 = nn.Linear(256, 256)
        self.linear_layer3_hop = nn.Linear(512, 120+1)
        self.linear_layer3_org = nn.Linear(512, 120)
        self.dropout = nn.Dropout(0.3)
        self.relufunc = nn.ReLU()

    def forward(self,H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max, v1, v2, v3, H1H,H2H,H3H,v1_int,v2_int,v3_int):
        pass
        # Concatenate inputs into a flat feature vector
        dynamic_var = util.var_cat(H1, H2, H3)
        # dynamic_var = util.var_cat(H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max,normalized=True)
        predicted_results = self.network_struct(dynamic_var)
        # Decompose the flat NN output

        counter_num = 0
        negative_count = 0
        # Feasibility-projection layer
        v1_update,v2_update,v3_update = self.proj_func(H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max, predicted_results, H1H,H2H,H3H,v1_int,v2_int,v3_int)
        # Check constraint violation rate
        counter_num,negative_count,cont_tensor = util.violation_feedback(v1_update, v2_update, v3_update, sigma, P_max, r1, r2, r3,H1, H2, H3, H1H, H2H, H3H)
        
        return v1_update,v2_update,v3_update,counter_num,negative_count
    def network_struct(self,variables):
        '''
        MLP backbone for the NN model.
        '''
        output1 = self.linear_layer1 (variables)
        output1 = self.dropout(output1)
        output1 = self.relufunc(output1)
        output2 = self.linear_layer2(output1)
        # output2 = self.input_bn2(output2)
        output2 = self.dropout(output2)
        output3 = self.relufunc(output2)
        # output3 = self.linear_layer3(output2)
        if self.proj_type == 'hop':
            output3 = self.linear_layer3_hop(output3)
        else:
            output3 = self.linear_layer3_org(output3)
        return output3
        


class TransformerNetwork(nn.Module):
    def __init__(self, input_dim=128, output_dim=121, embedding_dim=256, num_layers=6, nhead=8, hidden_dim=128):
        super().__init__()
        # Linear projection: scalar -> high-dim embedding
        self.input_embedding = nn.Linear(input_dim, embedding_dim)

        # Single Transformer encoder layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,       # input/output feature dim
            nhead=nhead,                 # number of attention heads
            dim_feedforward=hidden_dim,  # feedforward hidden dim
            dropout=0.1                  # dropout probability
        )

        # Stacked Transformer encoder
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers        # number of stacked layers
        )

        # Output projection to target dim
        self.output_layer = nn.Linear(embedding_dim, output_dim)

    def forward(self, x):
        # Input shape: [batchsize, 128]

        # Add a trailing dim: scalar -> sequence [batchsize, 128, 1]
        x = x.unsqueeze(-1)

        # Linear embedding -> [batchsize, 128, embedding_dim]
        x = self.input_embedding(x)

        # Transformer encoder -> [batchsize, 128, embedding_dim]
        x = self.transformer_encoder(x)

        # Pool over sequence dim (mean) -> [batchsize, embedding_dim]
        x = torch.mean(x, dim=1)

        # Output projection -> [batchsize, 121]
        x = self.output_layer(x)
        
        return x
    

class MyNetwork(nn.Module):
    '''
    The main api to start the model
    '''
    def __init__(self,num_layers,model_type,proj_type):
        super(MyNetwork, self).__init__()
        # self.initialize = Initialization_layer()
        if model_type == 'du':
            self.model_func = model_type
            self.layers = nn.ModuleList([DU_layer(proj_type) for _ in range(num_layers)])
        if model_type == 'nn':
            self.model_func = model_type
            self.nn_model = nn_mode(proj_type)
        
    def forward(self,H1,H2,H3,f1,f2,f3,r1,r2,r3,sigma,P_max,v1_int,v2_int,v3_int):
        if self.model_func == 'du':
            # Store outputs of every DU layer
            layer_outputs = []
            # DU initial beamformers
            count=0
            v1 = H1/ 10
            v2 = H2/ 10
            v3 = H3/ 10
            H1H = torch.transpose(H1, 1, 2).conj()
            H2H = torch.transpose(H2, 1, 2).conj()
            H3H = torch.transpose(H3, 1, 2).conj()
            for layer in self.layers:
                count = count + 1
                v1, v2, v3,vio_count,vio_level= layer(H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max, v1, v2, v3, H1H,H2H,H3H,v1_int,v2_int,v3_int)
                layer_outputs.append((v1, v2, v3,vio_count,vio_level))
            return layer_outputs,vio_count
        if self.model_func == 'nn':
            # Store the (single) output set
            layer_outputs = []
            # Dummy initialisation (unused by nn_mode)
            count=0
            v1 = H1/ 10
            v2 = H2/ 10
            v3 = H3/ 10
            H1H = torch.transpose(H1, 1, 2).conj()
            H2H = torch.transpose(H2, 1, 2).conj()
            H3H = torch.transpose(H3, 1, 2).conj()
              
            v1, v2, v3,vio_count,vio_level= self.nn_model(H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max, v1, v2, v3,H1H,H2H,H3H,v1_int,v2_int,v3_int)
            layer_outputs.append((v1, v2, v3,vio_count,vio_level))
            return layer_outputs,vio_count
        