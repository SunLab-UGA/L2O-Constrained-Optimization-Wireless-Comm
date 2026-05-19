from NN_func import MyNetwork
from loss_func import du_loss, soft_penalty, hard_loss,du_loss_hop
from data_loading import data_loading_OOD
import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import numpy
import os
import train_loop
current_path = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_path)

def curve_plt(curve_list,str):
    plt.figure(figsize=(10, 5))
    plt.plot(curve_list, label=str)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()
# Load data
dataset_label = "basic"
MyDataset = data_loading_OOD("./data_reserve/snr/snr15/")
# MyDataset = data_loading_OOD("./data_reserve/nakagami/nakagami05/")
num_epochs = 50
train_size = 700
test_ASR_record_iteration = []
violation_rate_record_iteration = []
test_size = len(MyDataset) - train_size

train_dataset, test_dataset = torch.utils.data.random_split(MyDataset, [train_size, test_size])
train_dataset=DataLoader(dataset=train_dataset, batch_size=100,shuffle=True)
test_dataset=DataLoader(dataset=test_dataset, batch_size=10000, shuffle=True)

# Instantiate the model
layer_num=5
# approach = 'du'
# approach = 'penalty'
# approach = 'DC3'
approach = 'HoP'
# approach = 'HoP_duloss'
# approach = 'dc3_duloss'
if approach == 'du':
    model_type = 'du'
    proj_type = 'vanilla'
    lossfunction = du_loss()

if approach == 'penalty':
    model_type = 'nn'
    proj_type = 'vanilla'
    lossfunction = soft_penalty()

if approach == 'DC3':
    # model_type = 'nn'
    model_type = 'du'
    proj_type = 'dc3'
    lossfunction = soft_penalty()

if approach == 'HoP':
    # model_type = 'nn'
    model_type = 'du'
    proj_type = 'hop'
    lossfunction = hard_loss()

if approach == 'HoP_duloss':
    # model_type = 'nn'
    model_type = 'du'
    proj_type = 'hop'
    lossfunction = du_loss_hop()

if approach == 'dc3_duloss':
    # model_type = 'nn'
    model_type = 'du'
    proj_type = 'dc3'
    lossfunction = du_loss()
model = MyNetwork(layer_num,model_type,proj_type).double()
# Load a previously saved model state
# model.load_state_dict(torch.load('model.pth'))
# print("model loaded")
# Load model and optimizer state
optimizer = optim.AdamW(model.parameters(), lr=0.003,weight_decay=1e-2)

# checkpoint = torch.load('checkpoint.pth')
# model.load_state_dict(checkpoint['model_state_dict'])
# optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
# print("full training state loaded")
# CosineAnnealingWarmRestarts scheduler
# scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-5)
# Set to training mode

# Loss function and optimizer
# lossfunction=torch.nn.MSELoss()

# num_epochs=200*4*2*5
# num_epochs = 1
print("Training Start...")
loss_history = []
asr_history = []
torch.autograd.set_detect_anomaly(True)
# Training loop
for epoch in range(num_epochs):
    print(epoch)
    batch = 0
    for H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max, v1, v2, v3,v1_int,v2_int,v3_int in train_dataset:
        batch =  batch+1
        loss,asr,vio_count,model,optimizer = train_loop.train_start(H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max, v1, v2, v3,v1_int,v2_int,v3_int, model, optimizer,lossfunction, layer_num)
        asr_history.append(asr)
        loss_history.append(loss.detach().numpy())
        if batch ==1:
            print("epoch: ", epoch, "ASR: ", asr, "violation count: ",vio_count)  
        model.zero_grad()
    for H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max, v1, v2, v3,v1_int,v2_int,v3_int  in test_dataset:
        loss,asr,vio_count = train_loop.test_start(H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max, v1, v2, v3,v1_int,v2_int,v3_int , model, optimizer,lossfunction, layer_num)
        print("epoch: ", epoch,"ASR: ", asr, "violation count: ",vio_count)
        

torch.save(model.state_dict(), './model_save/'+model_type+'_model.pth')
loss_df = pd.DataFrame(numpy.array(loss_history)).T
loss_df.to_excel('./result_excel/'+dataset_label+'layer'+str(layer_num)+'loss.xlsx', index=False, header=False)

asr_df = pd.DataFrame(numpy.array(asr_history)).T
asr_df.to_excel('./result_excel/'+dataset_label+'layer'+str(layer_num)+'train_MAPE.xlsx', index=False, header=False)
# print("model saved")
# # Plot loss curve
# curve_plt(loss_history)
# torch.save(model.state_dict(), 'model_weights.pth')
# weights_dict = {}
# for name, param in model.named_parameters():
#     # Convert weights to numpy and store in a dict
#     weights_dict[name] = param.detach().numpy().flatten()

# df = pd.DataFrame(dict([(k, pd.Series(v)) for k,v in weights_dict.items()]))

# Save DataFrame to Excel
# df.to_excel('model_weights.xlsx', index=False)
# torch.save(model.state_dict(), 'model_weights.pth')
print("training terminated, testing started...........................\n")
# # model = model()
# asd
# model.load_state_dict(torch.load('model.pth'))
# model_const_test_flag = 1
model.eval()
# test_size = len(MyDataset)
# train_dataset, test_dataset = torch.utils.data.random_split(MyDataset, [0, test_size])
# train_dataset, test_dataset = torch.utils.data.random_split(MyDataset, [train_size, test_size])
# train_dataset=DataLoader(dataset=train_dataset, batch_size=100,shuffle=True)
test_dataset=DataLoader(dataset=test_dataset, batch_size=10000, shuffle=True)
# test_dataset =  MyDataset
with torch.no_grad():
    print(epoch)
    batch = 0
        # R1c, R2c, R3c, rc1, rc2, rc3, H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max,v0, v1, v2, v3 
    for R1c, R2c, R3c, rc1, rc2, rc3, H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max,v0, v1, v2, v3 in test_dataset:
        batch =  batch+1
        R1c = torch.unsqueeze(R1c, 1)
        R2c = torch.unsqueeze(R2c, 1)
        R3c = torch.unsqueeze(R3c, 1)

        rc1 = torch.unsqueeze(rc1, 1)
        rc2 = torch.unsqueeze(rc2, 1)
        rc3 = torch.unsqueeze(rc3, 1)

        H1 = torch.unsqueeze(H1, 2)
        H2 = torch.unsqueeze(H2, 2)
        H3 = torch.unsqueeze(H3, 2)

        v0 = torch.unsqueeze(v0, 2)
        v1 = torch.unsqueeze(v1, 2)
        v2 = torch.unsqueeze(v2, 2)
        v3 = torch.unsqueeze(v3, 2)

        P_max = torch.unsqueeze(P_max, 1)
        sigma = torch.unsqueeze(sigma, 1)

        f1 = torch.unsqueeze(f1, 1)
        f2 = torch.unsqueeze(f2, 1)
        f3 = torch.unsqueeze(f3, 1)
        sum_f = f1 + f2 + f3
        r1 = torch.unsqueeze(r1, 1)
        r2 = torch.unsqueeze(r2, 1)
        r3 = torch.unsqueeze(r3, 1)

        optimizer.zero_grad()
        layer_outputs,counter_num,count_hist_gamma,count_hist_g = model(H1,H2,H3,f1,f2,f3,r1,r2,r3,sigma,P_max)
        [v1_pre, v2_pre, v3_pre,counter_num]= layer_outputs[-1]
        # Forward pass to get predicted beamformers
        loss, WSR_MAPE_last_layer, violation, sample_vio= lossfunction.forward(v1,v2,v3, v1_pre, v2_pre,v3_pre,H1,H2,H3,f1,f2,f3,r1,r2,r3,sigma,P_max)
        # Compute loss


        print(WSR_MAPE_last_layer)
        print("equations violation: ",violation)
        print("sample violation: ",sample_vio)
        