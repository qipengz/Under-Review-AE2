import numpy as np
import torch
from sklearn.manifold import Isomap

def get_Distance_Mat(X, n_neighbors=20, Geodesic = True, n_neighbors_dist = 10):
    if Geodesic:
        #get geodesic distance
        embedding = Isomap(n_neighbors=n_neighbors, n_components=2)
        embedding.fit(X)

        #images_Dist = get_Distance_Mat(images.detach().numpy())
        D = embedding.dist_matrix_
    else:
        D = np.zeros((X.shape[0],X.shape[0]))
        for i in range(X.shape[0]):
            for j in range(X.shape[0]):
                D[i,j] = np.linalg.norm(X[i] - X[j])
    
    dist_list, indices = embedding.nbrs_.kneighbors(X, 10, return_distance=True)
    
    return D, dist_list[:,1:], indices[:,1:]

def compute_jacobian(model, x):
    """
    compute the jacobian of a neural network model with respect to the input x
    
    input:
    model: instance of nn.Module
    x: torch.tensor [batch_size, input_dim]
    
    return:
    jacobian: [batch_size, output_dim, input_dim]
    """
    x.requires_grad_(True)
    y = model(x)
    
    batch_size = x.size(0)
    input_dim = x.size(1)
    output_dim = y.size(1)
    
    # initialize jacobian
    jacobian = torch.zeros(batch_size, output_dim, input_dim, device=x.device)
    
    # compute jacobian
    for i in range(output_dim):
        # zero gradients
        grad_output = torch.zeros_like(y)
        grad_output[:, i] = 1.0
        
        # compute gradient
        grad = torch.autograd.grad(y, x, grad_outputs=grad_output, 
                                   create_graph=True,
                                   #is_grads_batched=True,
                                   retain_graph=True)[0]
        
        # store gradient
        jacobian[:, i, :] = grad

    return jacobian
                
