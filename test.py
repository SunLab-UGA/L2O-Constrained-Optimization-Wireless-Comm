import numpy
import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import util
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
        # TODO: replace the branch below with torch.where; tensor-valued
        # condition makes the rewrite tricky

            # Build constraint matrices A, b
        A_constraints,b_constraints = util.matrix_cons(H1, H2, H3, r1, r2, r3, sigma, P_max)
        # Interior (strictly feasible) center point
        center_point = util.var_cat(v1_int,v2_int,v3_int)
        # angle = outputs_org - center_point
        # theta = angle[:]/torch.norm(angle[:, :-1], dim=-1, keepdim=True)  # normalise theta

        theta, scale =  util.direction_and_scale(center_point, outputs_org, eps=1e-8)
        phi_scale = (outputs_org[:, -1]/outputs_org[:, -1]).unsqueeze(-1)-1e-3 # project to the farthest feasible point
        outputs = torch.cat([theta,phi_scale],dim=1)
        # outputs = outputs_org.clone()
        # outputs[:, :-1] = torch.where(phi_scale.unsqueeze(-1)>0,(theta),-(theta))
        # phi_scale_rec = torch.where(phi_scale>0,phi_scale,-phi_scale)
        # outputs[:, -1] = torch.sigmoid(phi_scale_rec)
        mapped_points = self.mappedpoints(outputs, A_constraints, b_constraints, center_point)
        v1_map, v2_map, v3_map = util.results_decomp(mapped_points)
        # Generate the mapped (feasibility-projected) result
        v1_hop = v1_map.clone()
        v2_hop = v2_map.clone()
        v3_hop = v3_map.clone()
        # cond = torch.tensor(cont_tensor > 0)
        # v1_hop = torch.where(cond, v1_map, v1_update)
        # v2_hop = torch.where(cond, v2_map, v2_update)
        # v3_hop = torch.where(cond, v3_map, v3_update)
        return v1_hop, v2_hop, v3_hop
