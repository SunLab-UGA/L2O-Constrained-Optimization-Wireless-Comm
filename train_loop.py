import torch

def train_start(H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max, v1, v2, v3, v1_int, v2_int, v3_int, model, optimizer, lossfunction, layer_num):
    model.train()
    H1 = torch.unsqueeze(H1, 2)
    H2 = torch.unsqueeze(H2, 2)
    H3 = torch.unsqueeze(H3, 2)

    v1 = torch.unsqueeze(v1, 2)
    v2 = torch.unsqueeze(v2, 2)
    v3 = torch.unsqueeze(v3, 2)

    v1_int = torch.unsqueeze(v1_int, 2)
    v2_int = torch.unsqueeze(v2_int, 2)
    v3_int = torch.unsqueeze(v3_int, 2)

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
    # H1,H2,H3,f1,f2,f3,r1,r2,r3,sigma,P_max
    layer_outputs,vio_count = model(H1,H2,H3,f1,f2,f3,r1,r2,r3,sigma,P_max,v1_int,v2_int,v3_int)
    loss,asr,vio_count = lossfunction.forward(v1,v2,v3,layer_outputs,H1,H2,H3,f1,f2,f3,r1,r2,r3,sigma,layer_num,P_max)
    loss.backward()
    optimizer.step()
    return loss,asr,vio_count,model,optimizer

def test_start(H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max, v1, v2, v3, v1_int,v2_int,v3_int,model, optimizer, lossfunction, layer_num):
    model.eval()
    # with torch.enable_grad():
    H1 = torch.unsqueeze(H1, 2)
    H2 = torch.unsqueeze(H2, 2)
    H3 = torch.unsqueeze(H3, 2)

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
    # H1,H2,H3,f1,f2,f3,r1,r2,r3,sigma,P_max
    layer_outputs,vio_count = model(H1,H2,H3,f1,f2,f3,r1,r2,r3,sigma,P_max,v1_int,v2_int,v3_int)
    loss,asr,vio_count = lossfunction.forward(v1,v2,v3,layer_outputs,H1,H2,H3,f1,f2,f3,r1,r2,r3,sigma,layer_num,P_max)
    optimizer.zero_grad(set_to_none=True)
    return loss,asr,vio_count