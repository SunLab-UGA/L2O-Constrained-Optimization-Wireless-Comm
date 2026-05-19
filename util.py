import torch
import torch.nn as nn
# print(torch.__version__)
import numpy as np
import numpy.linalg as la
import cvxpy as cp
from cvxpylayers.torch import CvxpyLayer
## HoP Utils

class Map_Point(nn.Module):
    '''
    The core part of HoP to adjust the angle mapping to map the points back to cartesian coordinate system
    '''
    def __init__(self):
        super(Map_Point, self).__init__()

    def forward(self, outputs, A_constraints, b_constraints, center_point):
        theta = outputs[:, :-1] 
        phi_scale = outputs[:, -1]

        direction_vector = direct_vec(theta)

        # Broadcast A_constraints if it is non-batched
        if A_constraints.dim() == 2:
            batch_size = b_constraints.size(0)
            A_constraints = A_constraints.unsqueeze(0).repeat(batch_size, 1, 1)

        # Closest ray-surface elevation angle
        max_phi = elev_ang(center_point, direction_vector, A_constraints, b_constraints)

        # Mapped point on the feasibility ray
        mapped_points = center_point + direction_vector * torch.tan(phi_scale * max_phi).unsqueeze(1)
        return mapped_points

def direction_and_scale(a, b, eps=1e-8):
    vec = b - a
    scale = torch.norm(vec, dim=1, keepdim=True)
    direction = vec / (scale + eps)
    return direction, scale

def direct_vec(angles):
    '''
    calculate the direction vector
    '''
    cartesian = angles/torch.norm(angles, dim=1,keepdim=True)
    return cartesian

def elev_ang(center_point, direction, A, b_org, eps=1e-10):
    '''
    calculate the elevation angle of the point
    '''
    t_min = torch.pi / 2          # default max elevation
    dis_comp = b_org.clone() * 0  # per-quadric elevation angle
    t_values = b_org.clone() * 0  # per-quadric t value
    x_closest = None              # intersection at the minimal distance
    for k in range(4):
        cond = 0
        A_k = A[:, k]                 # k-th constraint matrix
        b_org_k = b_org[:, :, :, k]   # k-th offset
        # b_org_k = b_org[:, k]
        # Ray-equation coefficients a, b, c
        a = (torch.transpose(direction.unsqueeze(-1),dim0=1,dim1=2) @ A_k @ direction.unsqueeze(-1))
        b = 2 * (torch.transpose(center_point.unsqueeze(-1),dim0=1,dim1=2) @ A_k @ direction.unsqueeze(-1))
        c = (torch.transpose(center_point.unsqueeze(-1),dim0=1,dim1=2) @ A_k @ center_point.unsqueeze(-1)) - b_org_k

        # Discriminant
        discriminant = b**2 - 4 * a * c
        sqrt_disc = torch.sqrt(torch.clamp(discriminant, min=eps))  # avoid negative under sqrt

        # Ray parameter t at the surface intersection
        t = (-b + sqrt_disc) / (2 * a)  # keep only the +sqrt root (t must be >= 0)

        # Require discriminant > 0 and t > 0
        cond = (discriminant > 0) & (t > 0)

        # Elevation angle from t
        dis = torch.where(cond, torch.atan(t), t_min)  # fall back to t_min when condition fails
        dis_comp[:, :, :, k] = dis
        t_values[:, :, :, k] = torch.where(cond, t, torch.tensor(float("inf")))  # t = inf when condition fails

    # Smallest elevation across quadrics
    angle_min, idx = torch.min(dis_comp, dim=-1)

    # t value at the smallest elevation
    t_min_values = torch.gather(t_values, dim=-1, index=idx.unsqueeze(-1)).squeeze(-1)

    # Coordinates of the closest intersection
    x_closest = center_point + t_min_values.squeeze(-1) * direction

    return angle_min.squeeze(-1).squeeze(-1)

def get_largest_eigenvector(matrix):
    """
    Eigen-decompose `matrix` and return the eigenvector corresponding to the
    largest eigenvalue, scaled by sqrt(largest eigenvalue).
    """
    w, v = la.eig(matrix)
    max_idx = np.argmax(w)
    largest_eigenvalue = w[max_idx]
    largest_eigenvector = v[:, max_idx]

    # If the largest eigenvalue is complex, check that its imaginary part is small
    if np.abs(largest_eigenvalue.imag) > 1e-8:  # threshold below which imag is negligible
        print("Warning: Largest eigenvalue has significant imaginary part:", largest_eigenvalue)
    
    return largest_eigenvector * np.sqrt(largest_eigenvalue)

def int_point_search(AWGN_var,H1,H2,H3,R1_min,R2_min,R3_min,PT):
    '''
    Search for a strictly feasible interior point via cvxpy.
    '''
    M = 20
    Pc = 0
    # Interior-point computation
    logtwo = np.log(2)
    # Define the problem
    batch = len(H1)

    # Variables
    V1 = cp.Variable((M, M), hermitian=True)
    V2 = cp.Variable((M, M), hermitian=True)
    V3 = cp.Variable((M, M), hermitian=True)

    # Parameters (inputs)
    H1_cp = cp.Parameter((M, 1), complex=True)
    H2_cp = cp.Parameter((M, 1), complex=True)
    H3_cp = cp.Parameter((M, 1), complex=True)

    Pc_cp = cp.Parameter((1,))
    PT_cp = cp.Parameter((1,))
    R1_min_cp = cp.Parameter((1,))
    R2_min_cp = cp.Parameter((1,))
    R3_min_cp = cp.Parameter((1,))
    AWGN_var_cp = cp.Parameter((1,))
    logtwo_cp = cp.Parameter((1,))

    # Signal-power expressions
    signal1 = cp.real(cp.trace(H1_cp.H @ V1 @ H1_cp))  # ()
    signal2 = cp.real(cp.trace(H2_cp.H @ V2 @ H2_cp))
    signal3 = cp.real(cp.trace(H3_cp.H @ V3 @ H3_cp))

    # Interference expressions
    inr1 = cp.real(cp.trace(H1_cp.H @ V2 @ H1_cp + H1_cp.H @ V3 @ H1_cp))  # ()
    inr2 = cp.real(cp.trace(H2_cp.H @ V1 @ H2_cp + H2_cp.H @ V3 @ H2_cp))
    inr3 = cp.real(cp.trace(H3_cp.H @ V2 @ H3_cp + H3_cp.H @ V1 @ H3_cp))

    # RHS of the SINR constraints
    sinr1_rhs = (cp.exp(R1_min_cp * logtwo_cp) - 1) * (AWGN_var_cp + inr1)
    sinr2_rhs = (cp.exp(R2_min_cp * logtwo_cp) - 1) * (AWGN_var_cp + inr2)
    sinr3_rhs = (cp.exp(R3_min_cp * logtwo_cp) - 1) * (AWGN_var_cp + inr3)

    # Constraints
    constraints = [
        V1 >> 0,
        V2 >> 0,
        V3 >> 0,
        cp.real(cp.trace(V1 + V2 + V3) + Pc_cp) <= PT_cp,
        signal1 >= sinr1_rhs,
        signal2 >= sinr2_rhs,
        signal3 >= sinr3_rhs
    ]

    # Objective
    objective = cp.Maximize(cp.trace(V1 + V2 + V3))

    # Build the problem
    problem = cp.Problem(objective, constraints)

    # Reshape for output (usable in a loss / training pipeline)
    signal1_out = cp.reshape(signal1, (1,))
    signal2_out = cp.reshape(signal2, (1,))
    signal3_out = cp.reshape(signal3, (1,))
    inr1_out = cp.reshape(inr1, (1,))
    inr2_out = cp.reshape(inr2, (1,))
    inr3_out = cp.reshape(inr3, (1,))

    # Build the CvxpyLayer
    cvxpylayer = CvxpyLayer(
        problem,
        parameters=[
            H1_cp, H2_cp, H3_cp,
            Pc_cp, PT_cp,
            R1_min_cp, R2_min_cp, R3_min_cp,
            AWGN_var_cp, logtwo_cp
        ],
        variables=[
            V1, V2, V3,
            signal1_out, signal2_out, signal3_out,
            inr1_out, inr2_out, inr3_out
        ]
    )
    # result = prob.solve()
    if problem.status == cp.INFEASIBLE:
                print("Problem is infeasible.")
                flag = 1

    # Retrieve the V1, V2, V3 solutions
    V1 = V1.value
    V2 = V2.value
    V3 = V3.value
    # Recover v1, v2, v3 via rank-1 approximation
    v1 = get_largest_eigenvector(V1)
    v2 = get_largest_eigenvector(V2)
    v3 = get_largest_eigenvector(V3)
    v1_cob = np.concatenate([np.real([v1]),np.imag([v1])],axis=1)
    v2_cob = np.concatenate([np.real([v2]),np.imag([v2])],axis=1)
    v3_cob = np.concatenate([np.real([v3]),np.imag([v3])],axis=1)
    center_point_record = np.concatenate([v1_cob, v2_cob, v3_cob], axis=1).squeeze()
    if problem.status == cp.INFEASIBLE:
        print("No feasible interior point.")
        flag = 1
    else:
        flag = 0
    return center_point_record,flag


def matrix_cons(H1,H2,H3,r1,r2,r3,noise_power,P_max):
    '''
    Build the (A, b) constraint matrices used by HoP, in the real-isomorphic
    representation: complex C^M is embedded into R^{2M} via Re/Im stacking.
    '''
    H = torch.stack([H1, H2, H3], dim=1)
    r = torch.stack([r1, r2, r3], dim=1)
    batch,U, M, N = H.shape
    H = torch.tensor(H)
    H_sim_cob = torch.zeros((batch,U, 2*M, 2*M))  # storage for all B_k blocks
    beta = 2**r - 1
    # Loop over each complex channel matrix H_k
    for k in range(U):
        H_k = H[:,k]                                                       # k-th channel
        H_psd = H_k @ torch.transpose(torch.conj(H_k),dim0=-2,dim1=-1)     # A_k = H_k H_k^H

        Re_H_psd = torch.real(H_psd)  # real part
        Im_H_psd = torch.imag(H_psd)  # imag part

        # Real-isomorphic block matrix B_k
        top_left = Re_H_psd
        top_right = -Im_H_psd
        bottom_left = Im_H_psd
        bottom_right = Re_H_psd
        top_row = torch.cat((top_left, top_right), dim=2)
        bottom_row = torch.cat((bottom_left, bottom_right), dim=2)
        H_sim = torch.cat((top_row, bottom_row), dim=1)


        H_sim_cob[:,k] = H_sim  # store
    H_bar_cob = torch.zeros((batch,U+1, 2*M*U, 2*M*U))
    b_bar_cob = torch.zeros((batch,U+1))
    H_bar = torch.zeros((batch,2*M*U, 2*M*U))
    for k in range(U):
        for j in range(U):
            if k != j:
                f_beta = -beta[:,k]
            else:
                f_beta = 1
            H_bar[:,j*2*M:(j+1)*2*M,j*2*M:(j+1)*2*M] = H_sim_cob[:,k]*f_beta
        H_bar_cob[:,k] = -H_bar
    H_bar_cob[:,U] = torch.eye(2*M*U)
    b_bar_cob[:,0:U] = -beta.squeeze(-1).squeeze(-1)*noise_power.squeeze(-1)  # first U entries store -beta_k * sigma
    b_bar_cob[:,U] = P_max.squeeze(-1).squeeze(-1)
    b_bar_cob = torch.tensor(b_bar_cob.unsqueeze(-2).unsqueeze(-2),dtype = torch.float64)
    H_bar_cob = torch.tensor(H_bar_cob, dtype = torch.float64)
    return H_bar_cob, b_bar_cob

def normalized_vec(x):
    norm_tensor = (x - torch.mean(x,dim=1).unsqueeze(-1)) / (torch.std(x,dim=1).unsqueeze(-1) + 1e-6)
    return norm_tensor

def complex_decomp(tensor):
    '''
    Split a complex tensor into its real and imaginary parts.
    '''
    real_part = torch.real(tensor)
    imag_part = torch.imag(tensor)
    return real_part, imag_part
def H_decomp(H1, H2, H3):
    '''
    Split H1, H2, H3 into real and imaginary parts.
    '''
    H1_real, H1_imag = complex_decomp(H1)
    H2_real, H2_imag = complex_decomp(H2)
    H3_real, H3_imag = complex_decomp(H3)
    
    
    return H1_real, H1_imag, H2_real, H2_imag, H3_real, H3_imag
def var_cat(H1, H2, H3, f1=None, f2=None, f3=None, r1=None, r2=None, r3=None, sigma=None, P_max=None,normalized=False):
    '''
    Concatenate variables into a single flat feature vector.
    '''
    
    
    
    H1_real, H1_imag, H2_real, H2_imag, H3_real, H3_imag = H_decomp( H1, H2, H3)
    if f1==None:
        tensors = [H1_real, H1_imag, H2_real, H2_imag, H3_real, H3_imag]
    else:
        tensors = [H1_real, H1_imag, H2_real, H2_imag, H3_real, H3_imag, f1, f2, f3, r1, r2, r3, sigma, P_max]
    output = torch.cat(tensors, dim=1).squeeze(-1) 
    if normalized:
        output = normalized_vec(output)
    return output

def split_complex_tensor(x, dtype=torch.complex64):
    v1 = x[:,:20]+ 1j * x[:,20:40]
    v2 = x[:,40:60] + 1j * x[:,60:80]
    v3 = x[:,80:100] + 1j * x[:,100:120]
    # for i in range(0, 6, 2):
    #     real = chunks[i]
    #     imag = chunks[i+1]
    #     # ensure dtype consistency
    #     c = real + 1j * imag
    #     complex_list.append(c.unsqueeze(2))  # keep last dim
    return v1,v2,v3  # [v1, v2, v3]

def results_decomp(x):
    '''
    Decompose a flat output tensor into v1, v2, v3.
    '''
    v1,v2,v3 = split_complex_tensor(x)
    v1 = v1.unsqueeze(-1)  # keep last dim
    v2 = v2.unsqueeze(-1)  # keep last dim
    v3 = v3.unsqueeze(-1)  # keep last dim
    return v1, v2, v3

def violation_feedback(v1_update, v2_update, v3_update, sigma, P_max, r1, r2, r3,H1, H2, H3, H1H, H2H, H3H):
    '''
    Compute constraint-violation feedback (per-sample, per-constraint).
    '''
    # Compute violation rates
    v1H_update = torch.transpose(v1_update, 1, 2).conj()
    v2H_update = torch.transpose(v2_update, 1, 2).conj()
    v3H_update = torch.transpose(v3_update, 1, 2).conj()
    # print("power constraints validation")
    power_vio = torch.real(
        v1H_update @ v1_update + v2H_update @ v2_update + v3H_update @ v3_update - P_max)
    # print(torch.sum(power_vio-1e-2>0))
    # print("QoS constraints validation")
    r1_vio = ( torch.real(
        H1H @ v1_update @ v1H_update @ H1) / torch.real(
        sigma + H1H @ v2_update @ v2H_update @ H1 + H1H @ v3_update @ v3H_update @ H1) - r1)
    # print(torch.sum(r1_vio < 0 ))
    r2_vio = ( torch.real(
        H2H @ v2_update @ v2H_update @ H2) / torch.real(
        sigma + H2H @ v1_update @ v1H_update @ H2 + H2H @ v3_update @ v3H_update @ H2) - r2)
    # print(torch.sum(r2_vio < 0 ))
    r3_vio = ( torch.real(
        H3H @ v3_update @ v3H_update @ H3) / torch.real(
        sigma + H3H @ v2_update @ v2H_update @ H3 + H3H @ v1_update @ v1H_update @ H3) - r3)
    # print(torch.sum(r3_vio < 0 ))
    # print('next layer')
    negative_count = torch.sum(torch.relu(-r1_vio-1e-4)) + torch.sum(torch.relu(-r2_vio-1e-4)) + torch.sum(torch.relu(-r3_vio-1e-4)) + torch.sum(torch.relu(power_vio-1e-4))
    counter_num = torch.sum((r3_vio+1e-4< 0) + (r2_vio+1e-4< 0) + (r1_vio + 1e-4< 0) + (power_vio -1e-4>0))/len(H2)
    simple_count = (r3_vio < 0) + (r2_vio < 0) + (r1_vio < 0) + (power_vio>0)
    return counter_num,negative_count, simple_count


def mimo_vio(outputs_org,sigma, P_max, r1, r2, r3,H1, H2, H3, H1H, H2H, H3H):
    v1_update,v2_update,v3_update = results_decomp(outputs_org)
    # Compute violation rates
    v1H_update = torch.transpose(v1_update, 1, 2).conj()
    v2H_update = torch.transpose(v2_update, 1, 2).conj()
    v3H_update = torch.transpose(v3_update, 1, 2).conj()
    # print("power constraints validation")
    power_vio = torch.real(
        v1H_update @ v1_update + v2H_update @ v2_update + v3H_update @ v3_update - P_max)
    # print(torch.sum(power_vio-1e-2>0))
    # print("QoS constraints validation")
    r1_vio = ( torch.real(
        H1H @ v1_update @ v1H_update @ H1) / torch.real(
        sigma + H1H @ v2_update @ v2H_update @ H1 + H1H @ v3_update @ v3H_update @ H1) - r1)
    # print(torch.sum(r1_vio < 0 ))
    r2_vio = ( torch.real(
        H2H @ v2_update @ v2H_update @ H2) / torch.real(
        sigma + H2H @ v1_update @ v1H_update @ H2 + H2H @ v3_update @ v3H_update @ H2) - r2)
    # print(torch.sum(r2_vio < 0 ))
    r3_vio = ( torch.real(
        H3H @ v3_update @ v3H_update @ H3) / torch.real(
        sigma + H3H @ v2_update @ v2H_update @ H3 + H3H @ v1_update @ v1H_update @ H3) - r3)
    # print(torch.sum(r3_vio < 0 ))
    # print('next layer')
    negative_count = torch.sum(torch.relu(-r1_vio)) + torch.sum(torch.relu(-r2_vio)) + torch.sum(torch.relu(-r3_vio)) + torch.sum(torch.relu(power_vio))
    counter_num = torch.sum((r3_vio < 0) + (r2_vio < 0) + (r1_vio < 0) + (power_vio>0))/len(H2)
    return counter_num, negative_count/len(outputs_org)

def dc3_correction_mimo(x,violations):
    
    step_size =5
    # Correction direction = negative gradient of the violation
    violation_grad = torch.autograd.grad(torch.sum(violations), x, retain_graph=True, create_graph=True)[0]

    # Step toward feasibility with step_size
    x_corrected = x - step_size * violation_grad

    return x_corrected
    

def binary_search_tensor(sigma, P_max, r1, r2, r3,H1, H2, H3, H1H, H2H, H3H, a, b, tol=1e-5, max_iter=100):
    """
    Element-wise binary search along the segment [a, b] in the variable tensor.

    Args:
        a:        tensor (lower bound; should be feasible)
        b:        tensor (upper bound; may be infeasible)
        tol:      convergence tolerance
        max_iter: maximum iterations
    Returns:
        c:        tensor halfway between the final [a, b]
    """
    for _ in range(max_iter):
        c = (a + b) / 2
        satisfied = binary_feasible_check(c,sigma, P_max, r1, r2, r3,H1, H2, H3, H1H, H2H, H3H)  # bool tensor, same shape as c

        # Where feasible, shrink the upper bound
        b = torch.where(satisfied, c, b)

        # Where infeasible, raise the lower bound
        a = torch.where(satisfied, a, c)

        # Convergence check
        if torch.max(torch.abs(b - a)) < tol:
            break

    return (a + b) / 2

def binary_feasible_check(c, sigma, P_max, r1, r2, r3,H1, H2, H3, H1H, H2H, H3H):
    """
    Test whether c satisfies the QoS + power constraints.
    """
    v1_update, v2_update, v3_update = results_decomp(c)
    # Run the violation check
    counter_num,negative_count,simple_count = violation_feedback(v1_update, v2_update, v3_update, sigma, P_max, r1, r2, r3,H1, H2, H3, H1H, H2H, H3H)
    simple_count_return = simple_count.squeeze(-1)  # ensure a 2-D tensor

    # Bool tensor: True where any constraint is violated
    return simple_count_return