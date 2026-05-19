import numpy
import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import util
class hop(nn.Module):
    '''
    Homeomorphic mapping to set a one by one mapping between cartesian coordinate system and polar coordinate system
    '''
    def __init__(self):
        super(hop, self).__init__()
        self.mappedpoints = util.Map_Point()
    def forward(self,H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max, outputs_org, H1H,H2H,H3H,v1_int,v2_int,v3_int):
        # Build constraint matrices A, b for the quadric feasibility region
        A_constraints,b_constraints = util.matrix_cons(H1, H2, H3, r1, r2, r3, sigma, P_max)
        # Interior (strictly feasible) center point
        center_point = util.var_cat(v1_int,v2_int,v3_int)
        theta = outputs_org[:, :-1]
        phi_scale = outputs_org[:, -1]
        outputs = outputs_org.clone()
        outputs[:, :-1] = torch.where(phi_scale.unsqueeze(-1)>0,(theta),-(theta))
        phi_scale_rec = torch.where(phi_scale>0,phi_scale,-phi_scale)
        outputs[:, -1] = torch.sigmoid(phi_scale_rec)
        mapped_points = self.mappedpoints(outputs, A_constraints, b_constraints, center_point)
        v1_hop, v2_hop, v3_hop = util.results_decomp(mapped_points)
        return v1_hop, v2_hop, v3_hop



class dc3(nn.Module):
    '''
    Utilize the gradient method in DC3 to control the violation
    ''' 
    def __init__(self):
        super(dc3, self).__init__()
          # Number of iterations for DC3 correction
    def forward(self,H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max, predicted_results, H1H,H2H,H3H,v1_int=None,v2_int=None,v3_int=None):
        v1, v2, v3 = util.results_decomp(predicted_results)
        x = util.var_cat(v1, v2, v3)
        if self.training:
            loop_num = 2  # Number of iterations for DC3 correction during training
        else:
            loop_num = 5
        for i in range(loop_num):
            counter_num,vio_level = util.mimo_vio(x,sigma, P_max, r1, r2, r3,H1, H2, H3, H1H, H2H, H3H)
            x = util.dc3_correction_mimo(x,vio_level)
            # Perform DC3 correction
        v1, v2, v3 = util.results_decomp(x)
        return v1, v2, v3


class vanilla(nn.Module):
    '''
    without any violation control, just output results directly
    '''
    def __init__(self):
        super(vanilla, self).__init__()
    def forward(self,H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max, predicted_results, H1H,H2H,H3H,v1_int=None,v2_int=None,v3_int=None):
        v1, v2, v3 = util.results_decomp(predicted_results)
        return v1, v2, v3

class du_hop(nn.Module):
    '''
    Homeomorphic mapping for DU approach
    '''
    def __init__(self):
        super(du_hop, self).__init__()
        self.mappedpoints = util.Map_Point()
    def forward(self,H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max, outputs_org, H1H,H2H,H3H,v1_int,v2_int,v3_int):
        # Decompose flat output into v1, v2, v3
        v1_update, v2_update, v3_update = util.results_decomp(outputs_org)
        counter_num,negative_count,cont_tensor = util.violation_feedback(v1_update, v2_update, v3_update, sigma, P_max, r1, r2, r3,H1, H2, H3, H1H, H2H, H3H)
        A_constraints,b_constraints = util.matrix_cons(H1, H2, H3, r1, r2, r3, sigma, P_max)
        center_point = util.var_cat(v1_int,v2_int,v3_int)
        mapped_points = util.binary_search_tensor(sigma, P_max, r1, r2, r3,H1, H2, H3, H1H, H2H, H3H, center_point,outputs_org)
        
        v1_map, v2_map, v3_map = util.results_decomp(mapped_points)
        # Mix mapped / unprojected results: use mapped only where a violation exists
        cond = torch.tensor(cont_tensor > 0)
        v1_hop = torch.where(cond, v1_map, v1_update)
        v2_hop = torch.where(cond, v2_map, v2_update)
        v3_hop = torch.where(cond, v3_map, v3_update)
        return v1_hop, v2_hop, v3_hop


