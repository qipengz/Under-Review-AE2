import torch
from torch import nn
import numpy as np


class GeodesicBasedLoss(nn.Module):
    def __init__(self, D=None):
        super(GeodesicBasedLoss, self).__init__()
        # D is the distance matrix
        self.D = D
        self.D = torch.from_numpy(self.D).float()
        self.D.requires_grad = False
    
    def change_D(self, D):
        self.D = D
        self.D = torch.from_numpy(self.D).float()
        self.D.requires_grad = False
    
    def _get_latent_distance(self, z):
        # compute the pairwise distance matrix for latent vectors
        z = z.view(z.size(0), -1)
        z_expanded = z.unsqueeze(1)
        z_t = z.unsqueeze(0)
        p = z_expanded - z_t
        p = torch.norm(p, p=2, dim=2)
        return p
    
    def forward(self, x):
        pass

#Geodesic loss
class GeoLoss(GeodesicBasedLoss):
    def __init__(self, D):
        super(GeoLoss, self).__init__(D)

    def forward(self, z):
        p = self._get_latent_distance(z)
        loss = torch.mean((p - self.D) ** 2)
        return loss

#Lipschitz loss
class LipLoss(GeodesicBasedLoss):
    def __init__(self, D):
        super(LipLoss, self).__init__(D)
        
    def forward(self, z):
        D = self.D.clone()
        D.fill_diagonal_(1)
        p = self._get_latent_distance(z)
        
        lip = p / D
        lip.fill_diagonal_(1)

        mask = torch.ones_like(lip) - torch.eye(lip.size(0), device=lip.device)
        loss = torch.sum((lip - 1) ** 2 * mask) / (D.size(0) * (D.size(0) - 1))
        return loss

#SPAE loss
class SPAELoss(GeodesicBasedLoss):
    def __init__(self, D, type = 'R1', epsilon = 1e-12):
        super(SPAELoss, self).__init__(D)
        self.type = type
        self.epsilon = torch.tensor(epsilon)
        
    def forward(self, z):
        D = self.D.clone()
        D.fill_diagonal_(1)
        p = self._get_latent_distance(z)
        lip = p / D + torch.ones_like(p) * self.epsilon
    
        # remove the diagonal elements
        n = lip.size(0)
        mask = ~torch.eye(n, dtype=bool, device=lip.device)
        lip_no_diag = lip[mask].view(n, n-1)
        log_lip = torch.log(lip_no_diag)
        
        if self.type == 'R1':
            #compute variance for each row
            Xi = torch.var(log_lip, dim=1)
            loss = torch.mean(Xi)
        elif self.type == 'R2':
            #compute variance for whole matrix
            loss = torch.var(log_lip)
        else:
            raise ValueError('Invalid type: %s' % self.type)
        
        return loss

class VarianceReg(nn.Module):
    def __init__(self, alpha, type = 'var', normalize = False):
        super(VarianceReg, self).__init__()
        self.alpha = torch.tensor(alpha)
        self.type = type
        self.normalize = normalize
    
    def forward(self, z):
        #compute variance for each column
        Sig = torch.var(z, dim=0)
        if self.normalize:
            normalizer = torch.sum(Sig)
        else:
            normalizer = 1
        if self.type == 'var':
            return torch.sum(Sig * self.alpha)/normalizer
        elif self.type == 'std':
            return torch.sum(torch.sqrt(Sig) * self.alpha)
        else:
            raise ValueError('Invalid type: %s' % self.type)

class ConLoss(nn.Module):
    def __init__(self, D):
        super(ConLoss, self).__init__()
        self.D = D
        self.cos = nn.CosineSimilarity(dim=1)
        self.pi = torch.tensor(np.pi)
    
    def forward(self, z, z1, z2, x, x1, x2):
        #compute cosine similarity
        cos_z = self.cos(z1 - z, z2 - z)
        cos_x = self.cos(x1 - x, x2 - x)
        
        diff_cos = cos_z - cos_x
        
        return torch.mean(-torch.log( (2 - diff_cos)*(2 + diff_cos)/4 ) )


        