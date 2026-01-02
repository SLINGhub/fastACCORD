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