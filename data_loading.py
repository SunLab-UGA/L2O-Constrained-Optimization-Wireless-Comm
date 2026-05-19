import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
import os
current_path = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_path)
# from phase_delta import phase_dif

# Read Excel files (default sheet 0)
class MyDataset(Dataset):

    def __init__(self,H1,H2,H3,f1,f2,f3,r1,r2,r3,sigma,P_max,v1,v2,v3,int_v1,int_v2,int_v3):
        self.H1 = H1
        self.H2 = H2
        self.H3 = H3

        self.f1 = f1
        self.f2 = f2
        self.f3 = f3

        self.r1 = r1
        self.r2 = r2
        self.r3 = r3

        self.sigma = sigma
        self.P_max = P_max

        self.v1 = v1
        self.v2 = v2
        self.v3 = v3

        self.int_v1 = int_v1
        self.int_v2 = int_v2
        self.int_v3 = int_v3

    def __len__(self):
        return len(self.f1)
    def __getitem__(self, idx):
        # Fetch one sample by index idx
        H1 = self.H1[idx]
        H2 = self.H2[idx]
        H3 = self.H3[idx]

        f1 = self.f1[idx]
        f2 = self.f2[idx]
        f3 = self.f3[idx]

        r1 = self.r1[idx]
        r2 = self.r2[idx]
        r3 = self.r3[idx]

        sigma = self.sigma[idx]
        P_max = self.P_max[idx]

        v1 = self.v1[idx]
        v2 = self.v2[idx]
        v3 = self.v3[idx]

        int_v1 = self.int_v1[idx]
        int_v2 = self.int_v2[idx]
        int_v3 = self.int_v3[idx]

        # Convert raw arrays to torch.Tensor
        H1 = torch.Tensor(H1)
        H2 = torch.Tensor(H2)
        H3 = torch.Tensor(H3)

        f1 = torch.Tensor(f1)
        f2 = torch.Tensor(f2)
        f3 = torch.Tensor(f3)

        r1 = torch.Tensor(r1)
        r2 = torch.Tensor(r2)
        r3 = torch.Tensor(r3)

        v1 = torch.Tensor(v1)
        v2 = torch.Tensor(v2)
        v3 = torch.Tensor(v3)

        int_v1 = torch.Tensor(int_v1)
        int_v2 = torch.Tensor(int_v2)
        int_v3 = torch.Tensor(int_v3)

        P_max = torch.Tensor(P_max)
        sigma = torch.Tensor(sigma)

        # Return a sample tuple
        return  H1,H2,H3,f1,f2,f3,r1,r2,r3,sigma,P_max,v1,v2,v3,int_v1,int_v2,int_v3

def data_loading_OOD(str):
    H1_re = pd.read_excel(str+"H1_re.xlsx", header=None)
    H2_re = pd.read_excel(str+"H2_re.xlsx", header=None)
    H3_re = pd.read_excel(str+"H3_re.xlsx", header=None)
    H1_im = pd.read_excel(str+"H1_im.xlsx", header=None)
    H2_im = pd.read_excel(str+"H2_im.xlsx", header=None)
    H3_im = pd.read_excel(str+"H3_im.xlsx", header=None)

    f1 = pd.read_excel(str+"f1.xlsx", header=None)
    f2 = pd.read_excel(str+"f2.xlsx", header=None)
    f3 = pd.read_excel(str+"f3.xlsx", header=None)

    r1 = pd.read_excel(str+"r1.xlsx", header=None)
    r2 = pd.read_excel(str+"r2.xlsx", header=None)
    r3 = pd.read_excel(str+"r3.xlsx", header=None)

    sigma = pd.read_excel(str+"sigma.xlsx", header=None)
    P_max = pd.read_excel(str+"P_max.xlsx", header=None)

    v1_re = pd.read_excel(str+"v1_re.xlsx", header=None)
    v2_re = pd.read_excel(str+"v2_re.xlsx", header=None)
    v3_re = pd.read_excel(str+"v3_re.xlsx", header=None)
    int_v1_re = pd.read_excel(str+"int_v1_re.xlsx", header=None)
    int_v2_re = pd.read_excel(str+"int_v2_re.xlsx", header=None)
    int_v3_re = pd.read_excel(str+"int_v3_re.xlsx", header=None)

    v1_im = pd.read_excel(str+"v1_im.xlsx", header=None)
    v2_im = pd.read_excel(str+"v2_im.xlsx", header=None)
    v3_im = pd.read_excel(str+"v3_im.xlsx", header=None)
    int_v1_im = pd.read_excel(str+"int_v1_im.xlsx", header=None)
    int_v2_im = pd.read_excel(str+"int_v2_im.xlsx", header=None)
    int_v3_im = pd.read_excel(str+"int_v3_im.xlsx", header=None)

    # Convert DataFrames to numpy arrays
    H1_re_array = H1_re.to_numpy()
    H2_re_array = H2_re.to_numpy()
    H3_re_array = H3_re.to_numpy()
    H1_im_array = H1_im.to_numpy()
    H2_im_array = H2_im.to_numpy()
    H3_im_array = H3_im.to_numpy()

    f1_array = f1.to_numpy()
    f2_array = f2.to_numpy()
    f3_array = f3.to_numpy()

    r1_array = r1.to_numpy()
    r2_array = r2.to_numpy()
    r3_array = r3.to_numpy()

    sigma_array = sigma.to_numpy()
    P_max_array = P_max.to_numpy()

    v1_re_array = v1_re.to_numpy()
    v2_re_array = v2_re.to_numpy()
    v3_re_array = v3_re.to_numpy()
    int_v1_re_array = int_v1_re.to_numpy()
    int_v2_re_array = int_v2_re.to_numpy()
    int_v3_re_array = int_v3_re.to_numpy()

    v1_im_array = v1_im.to_numpy()
    v2_im_array = v2_im.to_numpy()
    v3_im_array = v3_im.to_numpy()
    int_v1_im_array = int_v1_im.to_numpy()
    int_v2_im_array = int_v2_im.to_numpy()
    int_v3_im_array = int_v3_im.to_numpy()

    # Combine real and imaginary parts into complex tensors
    H1 = H1_re_array + 1j * H1_im_array
    H2 = H2_re_array + 1j * H2_im_array
    H3 = H3_re_array + 1j * H3_im_array

    v1 = v1_re_array + 1j * v1_im_array
    v2 = v2_re_array + 1j * v2_im_array
    v3 = v3_re_array + 1j * v3_im_array
    int_v1 = int_v1_re_array + 1j * int_v1_im_array
    int_v2 = int_v2_re_array + 1j * int_v2_im_array
    int_v3 = int_v3_re_array + 1j * int_v3_im_array

    H1 = torch.tensor(H1)
    H2 = torch.tensor(H2)
    H3 = torch.tensor(H3)

    v1 = torch.tensor(v1)
    v2 = torch.tensor(v2)
    v3 = torch.tensor(v3)
    int_v1 = torch.tensor(int_v1)
    int_v2 = torch.tensor(int_v2)
    int_v3 = torch.tensor(int_v3)

    # X=torch.tensor(X)
    H1 = H1.type(torch.complex128)
    H2 = H2.type(torch.complex128)
    H3 = H3.type(torch.complex128)

    v1 = v1.type(torch.complex128)
    v2 = v2.type(torch.complex128)
    v3 = v3.type(torch.complex128)
    int_v1 = int_v1.type(torch.complex128)
    int_v2 = int_v2.type(torch.complex128)
    int_v3 = int_v3.type(torch.complex128)

    f1 = torch.tensor(f1_array)
    f2 = torch.tensor(f2_array)
    f3 = torch.tensor(f3_array)

    r1 = torch.tensor(r1_array)
    r2 = torch.tensor(r2_array)
    r3 = torch.tensor(r3_array)

    sigma = torch.tensor(sigma_array)
    P_max = torch.tensor(P_max_array)

    data_struct=MyDataset(H1,H2,H3,f1,f2,f3,r1,r2,r3,sigma,P_max,v1,v2,v3,int_v1,int_v2,int_v3)
    return data_struct
