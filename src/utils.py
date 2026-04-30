import torch
import numpy as np
from scipy import sparse

def scipy_csr_to_torch_coo(csr, dtype=torch.float64, device = 'cpu'):
    coo = csr.tocoo()
    return torch.sparse_coo_tensor(np.array([coo.row, coo.col]), coo.data, size = torch.Size(csr.shape), dtype = dtype, device = device)

def torch_coo_to_scipy_csr(coo):
    indices = coo.indices().numpy()
    values = coo.values().numpy()
    shape = coo.shape
    return sparse.csr_matrix((values, (indices[0], indices[1])), shape = shape)

def non_negative(x):
    return x if x >= 0 else 0

def l2_label(l2, tol=1e-7):
    if np.isclose(l2, 0.0, atol=tol):
        return 0
    return int(round(-np.log10(l2) * 10))

def lambda_mat(split, parts, lambs = (0.1, 0.1), flt = torch.float64, device = torch.device('cpu')):
    """
    Generate block lambda matrix based on the provided variable split and partitions.
    The matrix will have lambs[0] on the diagonal blocks and lambs[1] elsewhere.
    Diagonal entries are set to zero.
    """
    if len(split) == 2:
        out = lambs[0] * torch.ones(parts[1] - parts[0], split[-1] - split[0], dtype=flt, device=device)
        out.diagonal(offset=parts[0]).copy_(0.0)
    else:
        out = lambs[1] * torch.ones(parts[1] - parts[0], split[-1] - split[0], dtype=flt, device=device)
        for i in range(len(split) - 1):
            if split[i] >= parts[1]:
                break
            if split[i+1] < parts[0]:
                continue
            out[non_negative(split[i] - parts[0]):non_negative(split[i+1] - parts[0]), split[i]:split[i+1]] = lambs[0]
        # Set diagonal entries to zero
        out.diagonal(offset=parts[0]).copy_(0.0)
    return out

def partition_range(start, stop, num_partitions):
    """
    Partitions a range(start, stop) into num_partitions roughly equal parts.
    """
    if num_partitions <= 0:
        return [(0,None)]
    step = (stop - start) // num_partitions
    remainder = (stop - start) % num_partitions
    partitions = []
    current = start
    
    for i in range(num_partitions):
        extra = 1 if i < remainder else 0  # Distribute remainder across the first few partitions
        next_value = current + step + extra
        partitions.append((current, next_value))
        current = next_value
    
    return partitions