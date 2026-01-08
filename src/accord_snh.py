import numpy as np
from scipy import sparse
import torch
import torch.multiprocessing as mp
import time

# from .util import *
#from .algorithms import *

def non_negative(x):
    return x if x >= 0 else 0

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

def T_lambda(omega, lamb):
    """
    Apply the soft-thresholding operator to omega with threshold lamb.
    """
    return torch.sign(omega) * (omega.abs() - lamb).clamp(min=0)

def obj_F2(omega, d, lamb, diag_ind):
    """
    Compute objective function ||F||² per row for given row ind.
    S @ omega + d is assumed to be 0, since it is constantly 0 throughout the seminewton update
    when d = - S @ omega from the start.
    """
    ind = torch.arange(omega.shape[0], device=omega.device)
    prox_log = (omega[ind, diag_ind] - d[ind, diag_ind] - torch.sqrt((omega[ind, diag_ind] + d[ind, diag_ind]) ** 2 + 4))/2

    dd = omega - T_lambda(omega + d, lamb)
    dd[ind, diag_ind] = prox_log

    return torch.square(dd).sum(dim = 1)/2

def Z(x):
    return - x / (2 * torch.sqrt(x**2 + 4))

def proxg_update(X, omega, diag_ind, lamb_mat, cfg, logger, round = 0, device='cpu'):
    """
    Proximal Gradient Descent algorithm in ACCORD paper
    """
    eps = float(cfg["eps"])
    max_outer = int(cfg["max_outer"])
    max_inner = int(cfg["max_inner"])
    tau_init = float(cfg["tau_init"])
    rho = float(cfg["rho"])
    gamma = float(cfg["gamma"]) # loop control parameter
    log_interval = int(cfg["log_interval"])

    n, _ = X.shape
    nrow = torch.arange(omega.shape[0], device=device)

    if len(omega.shape) == 1:
        omega = omega.unsqueeze(0)
    
    if len(lamb_mat.shape) == 1:
        lamb_mat = lamb_mat.unsqueeze(0)

    if len(diag_ind.shape) == 0:
        diag_ind = diag_ind.unsqueeze(0)

    omega_old = omega.clone() # Clone the initial matrix
    Y = omega_old @ X.T
    grad = (Y @ X)/n

    # Calculate the initial value of the objective function
    org_F_square = obj_F2(omega, - grad, lamb_mat, diag_ind).sum().item()
    g_old = 0.5 * torch.norm(Y, p='fro')**2 / n

    for i in range(max_outer):
        #f_old = g_old - torch.log(omega_old[nrow,diag_ind]).sum() + torch.sum(lamb_mat * torch.abs(omega_old))
        tau = tau_init # Initialize step size
        for j in range(max_inner):
            # Forward step: Update the matrix o_tilde
            o_tilde = omega_old - tau * grad
    
            # Backward step: Extract diagonal elements and update them
            omega_d = o_tilde[nrow, diag_ind] 
            omega_d = (omega_d + torch.sqrt(omega_d ** 2 + 4.0 * tau)) * 0.5 
            
            omega = T_lambda(o_tilde, lamb_mat * tau)
            omega[nrow, diag_ind] = omega_d # Update diagonal elements
    
            # Calculate the new objective function value
            Y = omega @ X.T
            g_new = 0.5 * torch.norm(Y, p="fro")**2 / n

            # Check convergence condition
            D = omega - omega_old
            Q = g_old + torch.sum(D * grad) + torch.norm(D, p='fro')**2 / (2.0 * tau)
    
            if g_new < Q:
                break
            tau *= rho # Reduce the step size
        grad = (Y @ X)/n 
        f_new = g_new -torch.log(omega_d).sum() + torch.sum(lamb_mat * torch.abs(omega))
        g_new = g_old
        new_F_square = obj_F2(omega, - grad, lamb_mat, diag_ind).sum().item()
        nnz_per_row = torch.sum(torch.abs(omega) > eps).item()/omega.shape[0]

        if gamma * org_F_square > new_F_square: # change to cfg
            # print(torch.square(omega @ X.T @ X / n + -grad).sum().item())
            # grad_d = grad[nrow, diag_ind]
            # grad.clamp_(min = -lamb_mat, max = lamb_mat)
            # grad[nrow, diag_ind] = grad_d
            # return omega, -grad  # Return the updated omega matrix if the objective function improves
            logger.info("({i:3d}) Prox round {j:02d}: F2 = {F2:10.4f}, tau = {tau:10.4f}, f = {f:10.4f}, nnz/row = {nnz:6.2f}".format(i=round, j=i, tau=tau, F2=new_F_square, f = f_new, nnz=nnz_per_row))
            break
        if i % log_interval == 0:
            logger.info("({i:3d}) Prox round {j:02d}: F2 = {F2:10.4f}, tau = {tau:10.4f}, f = {f:10.4f}, nnz/row = {nnz:6.2f}".format(i=round, j=i, tau=tau, F2=new_F_square, f = f_new, nnz=nnz_per_row))
        g_old = 0.5 * torch.norm(Y, p='fro')**2 / n
        #g_old = g_new
        omega_old, omega = omega, omega_old 
    
    # grad_d = grad[nrow, diag_ind]
    # grad.clamp_(min = -lamb_mat, max = lamb_mat)
    # grad[nrow, diag_ind] = grad_d
    return omega, -grad

def accord_update(X, omega, diag_ind, lamb_mat, cfg, logger, device='cpu'):
    """
    Proximal Gradient Descent algorithm in ACCORD paper
    """
    eps = float(cfg["eps"])
    beta = float(cfg["rho"])
    max_outer = int(cfg["max_outer"])
    max_inner = int(cfg["max_inner"])
    tau_init = float(cfg["tau_init"])
    log_interval = int(cfg["log_interval"])

    n, _ = X.shape
    nrow = torch.arange(omega.shape[0], device=device)

    omega_old = omega.clone() # Clone the initial matrix
    Y = omega_old @ X.T
    g_old = 0.5 * torch.norm(Y, p='fro')**2 / n
    f_old = float('inf')

    # Calculate the initial value of the objective function
    #org_F_square = obj_F2(omega, - grad, lamb_mat, diag_ind).sum().item()

    for i in range(max_outer):
        #f_old = g_old - torch.log(omega_old[nrow,diag_ind]).sum() + torch.sum(lamb_mat * torch.abs(omega_old))
        tau = tau_init # Initialize step size
        grad = (Y @ X)/n
        for j in range(max_inner):
            # Forward step: Update the matrix o_tilde
            o_tilde = omega_old - tau * grad
    
            # Backward step: Extract diagonal elements and update them
            omega_d = o_tilde[nrow, diag_ind] 
            omega_d = (omega_d + torch.sqrt(omega_d ** 2 + 4.0 * tau)) * 0.5 
            
            omega = T_lambda(o_tilde, lamb_mat * tau)
            omega[nrow, diag_ind] = omega_d # Update diagonal elements
    
            # Calculate the new objective function value
            Y = omega @ X.T
            g_new = 0.5 * torch.norm(Y, p="fro")**2 / n

            # Check convergence condition
            D = omega - omega_old
            Q = g_old + torch.sum(D * grad) + torch.norm(D, p='fro')**2 / (2.0 * tau)
    
            if g_new < Q:
                break
            tau *= beta # Reduce the step size
        grad = (Y @ X)/n 
        g_old = 0.5 * torch.norm(Y, p='fro')**2 / n
        if i % log_interval == 0:
            f_new = g_old -torch.log(omega_d).sum() + torch.sum(lamb_mat * torch.abs(omega))
            logger.info("Round {i:02d}.{j}: tau = {tau:10.4f}, f={f:10.4f}, g = {g_new:10.4f}, Q = {Q:10.4f}, nnz/row = {nnz:6.2f}".format(i=i, j=j, tau=tau, f=f_new, g_new=g_new, Q=Q, nnz=torch.sum(torch.abs(omega) > eps).item()/omega.shape[0]))
            if ((f_old - f_new)/torch.abs(f_new)).item() <= eps:
                return omega, True
            f_old = f_new
        omega_old, omega = omega, omega_old 
    
    return omega, False

def newt_update(X, omega, d, lamb, ind, device):
    """
    Semismooth newton algorithm for single row update.
    """
    n, p = X.shape
    #lamb = lamb_mat[ind, :]
    next_omega = torch.zeros_like(d)
    next_d = torch.zeros_like(d)
    all_ind = torch.arange(p, device=device)

    # Calcualte active set and inactive set
    pos_set = omega + d > lamb
    pos_set[ind] = False
    pos_ind = all_ind[pos_set]

    neg_set = omega + d < -lamb
    neg_set[ind] = False
    neg_ind = all_ind[neg_set]

    active_set = torch.cat((pos_ind, neg_ind))
    inactive_set = all_ind[~(pos_set | neg_set | (all_ind == ind))]

    omega_d = omega[ind] + d[ind]
    zk = Z(omega_d) 
    bk = -(zk + 1/2)/(zk - 1/2)
    ck = (zk * omega_d + torch.sqrt(omega_d ** 2 + 4)/2)/(zk - 1/2)
    dk_active = torch.cat((lamb[pos_set], -lamb[neg_set]))

    # generate submatrix s_active
    indices = torch.cat((torch.tensor([ind], device=device), active_set))
    s_active = X[:, indices].T @ X[:, indices] / n
    s_active[0, 0] += bk.item()

    # Solve linear system Ax = b
    # omega_solved = torch.linalg.solve(s_active, -torch.cat([ck.view(1), dk_active]))
    L, info = torch.linalg.cholesky_ex(s_active, check_errors=False)
    diag_L = torch.diagonal(L)
    omega_solved = torch.cholesky_solve(-torch.cat([ck.view(1), dk_active]).unsqueeze(1), L).squeeze(1)
    temp = torch.matmul(X[:, active_set], omega_solved[1:])
    vec = X[:, ind].flatten() * omega_solved[0] + temp
    #d_solved = - torch.matmul(X[:, inactive_set].T, X[:, ind].flatten() * omega_solved[0] + temp) / n
    full_d_solved = - torch.matmul(X.T, vec) / n

    # Update search direction
    next_omega[active_set] = omega_solved[1:]
    next_omega[ind] = omega_solved[0]
    next_d[active_set] = dk_active
    next_d[ind] = bk * omega_solved[0] + ck
    # next_d[inactive_set] = d_solved
    next_d[inactive_set] = full_d_solved[inactive_set]
    
    return next_omega, next_d, (info == 0) * (diag_L.max() / diag_L.min() < 300)

def newt_update_deb(X, omega, d, active_set, ind, device):
    """
    Semismooth newton algorithm for single row update for devicing
    """
    n, p = X.shape
    #lamb = lamb_mat[ind, :]
    next_omega = torch.zeros_like(d)
    next_d = torch.zeros_like(d)
    all_ind = torch.arange(p, device=device)
    mask = torch.zeros(p, dtype=torch.bool, device=device)
    mask[active_set] = False
    mask[ind] = False

    # Calcualte active set and inactive set
    #active_set = torch.cat((pos_ind, neg_ind))
    inactive_set = all_ind[mask]

    omega_d = omega[ind] + d[ind]
    zk = Z(omega_d) 
    bk = -(zk + 1/2)/(zk - 1/2)
    ck = (zk * omega_d + torch.sqrt(omega_d ** 2 + 4)/2)/(zk - 1/2)
    #dk_active = torch.cat((lamb[pos_set], -lamb[neg_set]))

    # generate submatrix s_active
    indices = torch.cat((torch.tensor([ind], device=device), active_set))
    s_active = X[:, indices].T @ X[:, indices] / n
    s_active[0, 0] += bk.item()

    # Solve linear system Ax = b
    omega_solved = torch.linalg.solve(s_active, -torch.cat([ck.view(1), torch.zeros(len(active_set), device=device)]))
    temp = torch.matmul(X[:, active_set], omega_solved[1:])
    vec = X[:, ind].flatten() * omega_solved[0] + temp
    #d_solved = - torch.matmul(X[:, inactive_set].T, X[:, ind].flatten() * omega_solved[0] + temp) / n
    full_d_solved = - torch.matmul(X.T, vec) / n

    # Update search direction
    next_omega[active_set] = omega_solved[1:]
    next_omega[ind] = omega_solved[0]
    next_d[active_set] = 0.0
    next_d[ind] = bk * omega_solved[0] + ck
    # next_d[inactive_set] = d_solved
    next_d[inactive_set] = full_d_solved[inactive_set]
    
    return next_omega, next_d

def backtrack_line_search(omega, d, omega_next, d_next, lamb, diag_ind, cfg):
    """
    Backtracking line search to find an appropriate step size.
    changes omega_next and d_next
    """
    max_inner = int(cfg["max_inner"])
    sigma = float(cfg["sigma"])
    rho = float(cfg["rho"])
    rho_mk = 1.0

    F_old = obj_F2(omega, d, lamb, diag_ind)
    F_new = obj_F2(omega_next, d_next, lamb, diag_ind)

    active_mask = F_new > (1 - 2 * sigma * rho_mk) * F_old
    for j in range(max_inner):
        # if not torch.any(active_mask):
        #     break
        # backtracking line search
        rho_mk *= rho
        omega_next[active_mask] =  (1 - rho) * omega[active_mask] + rho * omega_next[active_mask]
        d_next[active_mask] = (1 - rho) * d[active_mask] + rho * d_next[active_mask]
        F_new[active_mask] = obj_F2(omega_next[active_mask], d_next[active_mask], lamb[active_mask], diag_ind[active_mask])

        # check if the progressing condition is made
        still_active = F_new[active_mask] > (1 - 2 * sigma * rho_mk) * F_old[active_mask]
        active_indices = torch.nonzero(active_mask).squeeze()
        active_mask[active_indices] = still_active

    return F_new, torch.where(active_mask.unsqueeze(-1), omega, omega_next), torch.where(active_mask.unsqueeze(-1), d, d_next), ~active_mask

def accord_snh(X, lambs, cfg, logger, part, omega=None, label = 0, device = 'cpu'):
    """
    Semismooth Newton method for solving the accord problem on a partition of the data.
    """
    flt = torch.float64 if cfg["float64"] else torch.float32
    eps = float(cfg["eps"])

    n, p = X.shape
    try:
        split = torch.tensor([0] + cfg["split"] + [p])
    except KeyError:
        split = torch.tensor([0, p])
    # compute for all entries in default
    d_off = 0
    b_size = p

    if part[1] > 0: 
        b_size = part[1] - part[0]
        d_off = part[0]
        if d_off + b_size > p:
            b_size = p - d_off

    lamb_mat = lambda_mat(split, part, lambs=lambs, flt=flt, device=device)
    all_ind = torch.arange(b_size, device=device)
    # cur_ind = torch.arange(b_size, device=device)
    # diag_ind = all_ind + d_off  # Adjust indices for the partition

    # Initialize omega and d
    if omega is None:
        omega = torch.zeros(b_size, p,dtype=flt).to(device)
        omega.diagonal(d_off).copy_(torch.ones(b_size, dtype=flt, device = device))

    d = - (omega @ X.T) @ X / n

    omega_next = omega.clone()
    d_next = d.clone()

    f2 = obj_F2(omega, d, lamb_mat, all_ind + d_off)
    converged = f2 < eps

    logger.info("Penalty lambda: (%.2f, %.2f)" % (lambs[0], lambs[1]))
    # logger.info("Omega_nnz: %d" % torch.sum(omega != 0.0))
    logger.info("Initial F2: {f2:6.4f}".format(f2=f2.sum().item()))
    ended = True

    # Iterate over each row in the partition
    for i in range(cfg["max_round"]):
        if torch.all(converged).item():
            logger.info("All rows converged. Exiting.")
            break
        cur_ind = all_ind[~converged]
        newt_set = cur_ind[(torch.abs(omega[cur_ind] + d[cur_ind]) > lamb_mat[cur_ind]).sum(dim=1) <= n - 1]
        if len(newt_set) > 0:
            logger.info("({i:3d}) {row:d} rows for Newton update".format(i=i, row=len(newt_set)))
            for k in range(cfg["max_inner"]): # Semi-newton update with backtracking
                sucess_flags = torch.zeros_like(newt_set, dtype=torch.bool, device=device)
                for j in range(len(newt_set)):
                    omega_next[newt_set[j]], d_next[newt_set[j]], sucess_flags[j] = newt_update(X, omega[newt_set[j]], d[newt_set[j]], lamb_mat[newt_set[j]], newt_set[j] + d_off, device)
                newt_set = newt_set[sucess_flags]
                F_new, omega_newt, d_newt, sucess_flags = backtrack_line_search(omega[newt_set], d[newt_set], omega_next[newt_set], d_next[newt_set], lamb_mat[newt_set], newt_set + d_off, cfg)
                newt_set = newt_set[sucess_flags]
                if len(newt_set) == 0:
                    break
                omega[newt_set] = omega_newt[sucess_flags]
                d[newt_set] = d_newt[sucess_flags]
                not_converged = F_new[sucess_flags] > eps
                converged[newt_set[~(not_converged)]] = True
                newt_set = newt_set[not_converged]
        if (~converged).sum().item() > 0: # Proximal update for rows that did not converge
            omega[all_ind[~converged], :], d[all_ind[~converged], :] = proxg_update(X, omega[all_ind[~converged], :], all_ind[~converged] + d_off, lamb_mat[all_ind[~converged]], cfg, logger, round = i, device = device)


        f2 = obj_F2(omega[cur_ind], d[cur_ind], lamb_mat[cur_ind], cur_ind + d_off)
        converged[cur_ind[f2 < eps]] = True
        logger.info("{converged:d}/{all_ind:d} rows converged.".format(i=i, converged=converged.sum().item(), all_ind=b_size))
    
    if not torch.all(converged).item():
        logger.info("Shifting to ACCORD-only phase.")
        omega[~converged], ended = accord_update(X, omega[~converged], all_ind[~converged] + d_off, lamb_mat[~converged], cfg, logger, device=device)

    logger.info("Saving Results")
    sparse.save_npz("%s_%s_%s_%s" % (cfg["out_file"], round(lambs[0]*100), round(lambs[1]*100), label), sparse.csr_matrix(omega.cpu().numpy()))
    logger.info("Saving Complete!")

    return omega, ended

def accord_snh_deb(X, lambs, cfg, logger, part, omega, label = 0, device = 'cpu'):
    """
    Apply semismooth Newton method for solving the accord problem on a partition of the data for debiasing.
    """
    flt = torch.float64 if cfg["float64"] else torch.float32
    eps = float(cfg["eps"])

    n, p = X.shape
    try:
        split = torch.tensor([0] + cfg["split"] + [p])
    except KeyError:
        split = torch.tensor([0, p])
    # compute for all entries in default
    d_off = 0
    b_size = p

    if part[1] > 0: 
        b_size = part[1] - part[0]
        d_off = part[0]
        if d_off + b_size > p:
            b_size = p - d_off

    lamb_mat = torch.where(torch.abs(omega) > eps, lambs[1], lambs[0]).to(dtype=flt, device=device)
    lamb_mat.diagonal(d_off).copy_(0.0)
    all_ind = torch.arange(b_size, device=device)
    # cur_ind = torch.arange(b_size, device=device)
    # diag_ind = all_ind + d_off  # Adjust indices for the partition

    # Initialize d
    d = - (omega @ X.T) @ X / n
    converged = torch.zeros(b_size, dtype=torch.bool, device=device)

    omega_next = omega.clone()
    d_next = d.clone()

    f2 = obj_F2(omega, d, lamb_mat, all_ind + d_off)
    converged = f2 < eps

    logger.info("Penalty lambda: (%.2f, %.2f)" % (lambs[0], lambs[1]))
    # logger.info("Omega_nnz: %d" % torch.sum(omega != 0.0))
    logger.info("Initial F2: {f2:6.4f}".format(f2=f2.sum().item()))
    ended = True

    # Iterate over each row in the partition
    for i in range(cfg["max_round"]):
        if torch.all(converged).item():
            logger.info("All rows converged. Exiting.")
            break
        cur_ind = all_ind[~converged]
        newt_set = cur_ind[(torch.abs(omega[cur_ind] + d[cur_ind]) > lamb_mat[cur_ind]).sum(dim=1) <= n - 1]
        if len(newt_set) > 0:
            logger.info("({i:3d}) {row:d} rows for Newton update".format(i=i, row=len(newt_set)))
            for k in range(cfg["max_inner"]): # Semi-newton update with backtracking
                sucess_flags = torch.zeros_like(newt_set, dtype=torch.bool, device=device)
                for j in range(len(newt_set)):
                    omega_next[newt_set[j]], d_next[newt_set[j]], sucess_flags[j] = newt_update(X, omega[newt_set[j]], d[newt_set[j]], lamb_mat[newt_set[j]], newt_set[j] + d_off, device)
                newt_set = newt_set[sucess_flags]
                F_new, omega_newt, d_newt, sucess_flags = backtrack_line_search(omega[newt_set], d[newt_set], omega_next[newt_set], d_next[newt_set], lamb_mat[newt_set], newt_set + d_off, cfg)
                newt_set = newt_set[sucess_flags]
                if len(newt_set) == 0:
                    break
                omega[newt_set] = omega_newt[sucess_flags]
                d[newt_set] = d_newt[sucess_flags]
                not_converged = F_new[sucess_flags] > eps
                converged[newt_set[~(not_converged)]] = True
                newt_set = newt_set[not_converged]
        if (~converged).sum().item() > 0: # Proximal update for rows that did not converge
            omega[all_ind[~converged], :], d[all_ind[~converged], :] = proxg_update(X, omega[all_ind[~converged], :], all_ind[~converged] + d_off, lamb_mat[all_ind[~converged]], cfg, logger, round = i, device = device)

        f2 = obj_F2(omega[cur_ind], d[cur_ind], lamb_mat[cur_ind], cur_ind + d_off)
        converged[cur_ind[f2 < eps]] = True
        logger.info("{converged:d}/{all_ind:d} rows converged.".format(i=i, converged=converged.sum().item(), all_ind=b_size))
    
    if not torch.all(converged).item():
        logger.info("Shifting to ACCORD-only phase.")
        omega[~converged], ended = accord_update(X, omega[~converged], all_ind[~converged] + d_off, lamb_mat[~converged], cfg, logger, device=device)

    logger.info("Saving Results")
    sparse.save_npz("%s_deb_%s" % (cfg["out_file"], label), sparse.csr_matrix(omega.cpu().numpy()))
    logger.info("Saving Complete!")

    return omega, ended

def obj_F2_sp(omega, d, lamb, diag_ind):
    """
    Compute objective function ||F||² per row for given row ind.
    """
    ind = torch.arange(omega.shape[0], device=omega.device)
    row, col = omega.indices()
    diag_mask = (col == diag_ind[row])
    omega_diags = omega.values()[diag_mask]
    prox_log = (omega_diags - d[ind, diag_ind] - torch.sqrt(((omega_diags + d[ind, diag_ind]) ** 2 + 4))) / 2

    # Apply soft-thresholding operator
    o_tilde = d + omega

    pos_mask = o_tilde >= lamb
    o_tilde[pos_mask] -= lamb[pos_mask]

    neg_mask = o_tilde <= -lamb
    o_tilde[neg_mask] += lamb[neg_mask]

    pos_mask |= neg_mask
    indices = pos_mask.nonzero(as_tuple = False).t()

    t_lambda = torch.sparse_coo_tensor(indices, o_tilde[pos_mask], omega.shape, device = omega.device).coalesce()
    dd = (omega - t_lambda).coalesce()

    # switch diagonal entries
    row, col = dd.indices()
    diag_mask = (col == diag_ind[row])
    dd.values()[diag_mask] = prox_log

    return torch.square(dd).sum(dim = 1).values()/2

### Still working from here
def backtrack_line_search_sp(omega, d, omega_next, d_next, lamb, diag_ind, cfg):
    """
    Backtracking line search to find an appropriate step size.
    changes omega_next and d_next
    """
    max_inner = int(cfg["max_inner"])
    sigma = float(cfg["sigma"])
    rho = float(cfg["rho"])
    rho_mk = 1.0

    F_old = obj_F2_sp(omega, d, lamb, diag_ind)
    F_new = obj_F2_sp(omega_next, d_next, lamb, diag_ind)

    active_mask = F_new > (1 - 2 * sigma) * F_old
    for j in range(max_inner):
        if not torch.any(active_mask):
            break
        rho_mk *= rho
        omega_delta = omega - omega_next
        # backtracking line search
        omega_next = torch.where(active_mask.unsqueeze(-1), (1 - rho) * omega + rho * omega_next, omega_next)
        d_next = torch.where(active_mask.unsqueeze(-1), (1 - rho) * d + rho * d_next, d_next)
        F_new = obj_F2_sp(omega_next, d_next, lamb, diag_ind)

        # check if the progressing condition is made
        active_mask = F_new > (1 - 2 * sigma * rho_mk) * F_old
    return F_new, omega_next, d_next

def proxg_update_sp(X, om, diag_ind, lamb_mat, cfg, logger, round = 0, device='cpu'):
    """
    Proximal Gradient Descent algorithm in ACCORD paper for sparse omega
    """
    eps = float(cfg["eps"])
    max_outer = int(cfg["max_outer"])
    max_inner = int(cfg["max_inner"])
    tau_init = float(cfg["tau_init"])
    rho = float(cfg["rho"])
    gamma = float(cfg["gamma"]) # loop control parameter
    log_interval = int(cfg["log_interval"])

    n, _ = X.shape
    omega = om.to_sparse_coo()
    nrow = torch.arange(omega.shape[0], device=device)
    
    if len(lamb_mat.shape) == 1:
        lamb_mat = lamb_mat.unsqueeze(0)

    if len(diag_ind.shape) == 0:
        diag_ind = diag_ind.unsqueeze(0)

    omega_old = omega.clone() # Clone the initial matrix
    Y = omega_old @ X.T
    grad = (Y @ X)/n

    # Calculate the initial value of the objective function
    org_F_square = obj_F2_sp(omega, - grad, lamb_mat, diag_ind).sum().item()
    g_old = 0.5 * torch.norm(Y, p='fro')**2 / n

    for i in range(max_outer):
        #f_old = g_old - torch.log(omega_old[nrow,diag_ind]).sum() + torch.sum(lamb_mat * torch.abs(omega_old))
        tau = tau_init # Initialize step size
        for j in range(max_inner):
            # Forward step: Update the matrix o_tilde
            o_tilde = omega_old - tau * grad
    
            # Backward step: Extract diagonal elements and update them
            omega_d = o_tilde[nrow, diag_ind] 
            omega_d = (omega_d + torch.sqrt(omega_d ** 2 + 4.0 * tau)) * 0.5 
            
            omega = T_lambda(o_tilde, lamb_mat * tau)
            omega[nrow, diag_ind] = omega_d # Update diagonal elements
    
            # Calculate the new objective function value
            Y = omega @ X.T
            g_new = 0.5 * torch.norm(Y, p="fro")**2 / n

            # Check convergence condition
            D = omega - omega_old
            Q = g_old + torch.sum(D * grad) + torch.norm(D, p='fro')**2 / (2.0 * tau)
    
            if g_new < Q:
                break
            tau *= rho # Reduce the step size
        grad = (Y @ X)/n 
        f_new = g_new -torch.log(omega_d).sum() + torch.sum(lamb_mat * torch.abs(omega))
        g_new = g_old
        new_F_square = obj_F2(omega, - grad, lamb_mat, diag_ind).sum().item()
        nnz_per_row = torch.sum(torch.abs(omega) > eps).item()/omega.shape[0]

        if gamma * org_F_square > new_F_square: # change to cfg
            # print(torch.square(omega @ X.T @ X / n + -grad).sum().item())
            # grad_d = grad[nrow, diag_ind]
            # grad.clamp_(min = -lamb_mat, max = lamb_mat)
            # grad[nrow, diag_ind] = grad_d
            # return omega, -grad  # Return the updated omega matrix if the objective function improves
            logger.info("Prox round {i:03d}.{j:02d}: tau = {tau:10.4f}, F2 = {F2:10.4f}, f = {f:10.4f}, nnz/row = {nnz:6.2f}".format(i=round, j=i, tau=tau, F2=new_F_square, f = f_new, nnz=nnz_per_row))
            break
        if i % log_interval == 0:
            logger.info("Prox round {i:03d}.{j:02d}: tau = {tau:10.4f}, F2 = {F2:10.4f}, f = {f:10.4f}, nnz/row = {nnz:6.2f}".format(i=round, j=i, tau=tau, F2=new_F_square, f = f_new, nnz=nnz_per_row))
        g_old = 0.5 * torch.norm(Y, p='fro')**2 / n
        #g_old = g_new
        omega_old, omega = omega, omega_old 
    
    return omega, -grad

def accord_update_sp(X, omega, diag_ind, lamb_mat, cfg, logger, device='cpu'):
    """
    Proximal Gradient Descent algorithm in ACCORD paper
    """
    eps = float(cfg["eps"])
    beta = float(cfg["rho"])
    max_outer = int(cfg["max_outer"])
    max_inner = int(cfg["max_inner"])
    tau_init = float(cfg["tau_init"])
    log_interval = int(cfg["log_interval"])

    n, _ = X.shape
    nrow = torch.arange(omega.shape[0], device=device)

    omega_old = omega.clone() # Clone the initial matrix
    Y = omega_old @ X.T
    g_old = 0.5 * torch.norm(Y, p='fro')**2 / n
    f_old = float('inf')

    # Calculate the initial value of the objective function
    #org_F_square = obj_F2(omega, - grad, lamb_mat, diag_ind).sum().item()

    for i in range(max_outer):
        #f_old = g_old - torch.log(omega_old[nrow,diag_ind]).sum() + torch.sum(lamb_mat * torch.abs(omega_old))
        tau = tau_init # Initialize step size
        grad = (Y @ X)/n
        for j in range(max_inner):
            # Forward step: Update the matrix o_tilde
            o_tilde = omega_old - tau * grad
    
            # Backward step: Extract diagonal elements and update them
            omega_d = o_tilde[nrow, diag_ind] 
            omega_d = (omega_d + torch.sqrt(omega_d ** 2 + 4.0 * tau)) * 0.5 
            
            omega = T_lambda(o_tilde, lamb_mat * tau)
            omega[nrow, diag_ind] = omega_d # Update diagonal elements
    
            # Calculate the new objective function value
            Y = omega @ X.T
            g_new = 0.5 * torch.norm(Y, p="fro")**2 / n

            # Check convergence condition
            D = omega - omega_old
            Q = g_old + torch.sum(D * grad) + torch.norm(D, p='fro')**2 / (2.0 * tau)
    
            if g_new < Q:
                break
            tau *= beta # Reduce the step size
        grad = (Y @ X)/n 
        g_old = 0.5 * torch.norm(Y, p='fro')**2 / n
        if i % log_interval == 0:
            f_new = g_old -torch.log(omega_d).sum() + torch.sum(lamb_mat * torch.abs(omega))
            logger.info("Round {i:02d}.{j}: tau = {tau:10.4f}, f={f:10.4f}, g = {g_new:10.4f}, Q = {Q:10.4f}, nnz/row = {nnz:6.2f}".format(i=i, j=j, tau=tau, f=f_new, g_new=g_new, Q=Q, nnz=torch.sum(torch.abs(omega) > eps).item()/omega.shape[0]))
            if ((f_old - f_new)/torch.abs(f_new)).item() <= eps:
                return omega, True
            f_old = f_new
        omega_old, omega = omega, omega_old 
    
    return omega, False

# def accord_snh_sp(X, lambs, cfg, logger, part, omega=None, label = 0, device = 'cpu'):
#     """
#     Semismooth Newton method for solving the accord problem on a partition of the data.
#     omega iterate in sparse format.
#     """
#     flt = torch.float64 if cfg["float64"] else torch.float32
#     eps = float(cfg["eps"])

#     n, p = X.shape
#     try:
#         split = torch.tensor([0] + cfg["split"] + [p])
#     except KeyError:
#         split = torch.tensor([0, p])
#     # compute for all entries in default
#     d_off = 0
#     b_size = p

#     if part[1] > 0: 
#         b_size = part[1] - part[0]
#         d_off = part[0]
#         if d_off + b_size > p:
#             b_size = p - d_off

#     lamb_mat = lambda_mat(split, part, lambs=lambs, flt=flt, device=device)
#     all_ind = torch.arange(b_size, device=device)
#     # cur_ind = torch.arange(b_size, device=device)
#     # diag_ind = all_ind + d_off  # Adjust indices for the partition

#     # Initialize omega and d
#     if omega is None:
#         omega = torch.sparse_coo_tensor(torch.tensor([range(b_size), range(d_off,d_off + b_size)], dtype = torch.int64), 
#                                        torch.ones(b_size, dtype=flt), [b_size, p], device = device).coalesce()
#         # omega = torch.sparse_csr_tensor(torch.arange(b_size + 1, device=device), 
#         #                                 torch.arange(d_off, b_size + d_off, device=device), 
#         #                                 torch.ones(b_size, dtype=flt, device=device), size = (b_size, p), device=device)

#     d = -X.T[part[0]:part[1],:] @ X / n
#     converged = torch.zeros(b_size, dtype=torch.bool, device=device)

#     # omega_next = omega.clone()
#     d_next = d.clone()

#     f2 = obj_F2(omega, d, lamb_mat, all_ind + d_off)

#     logger.info("Penalty lambda: (%.2f, %.2f)" % (lambs[0], lambs[1]))
#     logger.info("Initial F2: {f2:6.4f}".format(f2=f2.sum().item()))
#     ended = True

#     # Iterate over each row in the partition
#     for i in range(cfg["max_round"]):
#         if torch.all(converged).item():
#             logger.info("All rows converged. Exiting.")
#             break
#         cur_ind = all_ind[~converged]
#         newt_set = cur_ind[(torch.abs(d[cur_ind] + torch.index_select(omega, 0, cur_ind)) > lamb_mat[cur_ind]).sum(dim=1) <= n - 1]
#         if newt_set.numel() > 0:
#             logger.info("({i:3d}) {row:d} rows for Newton update".format(i=i, row=newt_set.numel()))
#         for k in range(cfg["max_inner"]): # Semi-newton update with backtracking
#             if newt_set.numel() == 0:
#                 break
#             omg = torch.index_select(omega, 0, newt_set)
#             om = omg.to_sparse_csr()
#             omega_next = torch.zeros(om, dtype=flt, device=device)
#             r = 0
#             for j in newt_set:
#                 omega_next[r], d_next[j] = newt_update(X, om[r].to_dense(), d[j], lamb_mat[j], j + d_off, device)
#                 r += 1
#             F_new, omega_newt, d_newt = backtrack_line_search(omg, d[newt_set], omega_next.to_sparse_coo(), d_next[newt_set], lamb_mat[newt_set], newt_set + d_off, cfg)
#             omega[newt_set] = omega_newt
#             d[newt_set] = d_newt
#             not_converged = F_new > eps
#             converged[newt_set[~(not_converged)]] = True
#             newt_set = newt_set[not_converged]
#         if (~converged).sum().item() > 0: # Proximal update for rows that did not converge
#             omega[all_ind[~converged], :], d[all_ind[~converged], :] = proxg_update(X, omega[all_ind[~converged], :], all_ind[~converged] + d_off, lamb_mat[all_ind[~converged]], cfg, logger, round = i, device = device)

#         f2 = obj_F2(omega[cur_ind], d[cur_ind], lamb_mat[cur_ind], cur_ind + d_off)
#         converged[cur_ind[f2 < eps]] = True
#         logger.info("{converged:d}/{all_ind:d} rows converged.".format(i=i, converged=converged.sum().item(), all_ind=b_size))
    
#     if not torch.all(converged).item():
#         logger.info("Shifting to ACCORD-only phase.")
#         omega[~converged], ended = accord_update(X, omega[~converged], all_ind[~converged] + d_off, lamb_mat[~converged], cfg, logger, device=device)

#     logger.info("Saving Results")
#     sparse.save_npz("%s_%s_%s_%s" % (cfg["out_file"], round(lambs[0]*100), round(lambs[1]*100), label), sparse.csr_matrix(omega.cpu().numpy()))
#     logger.info("Saving Complete!")

#     return omega, ended