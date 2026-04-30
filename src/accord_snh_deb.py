import numpy as np
from scipy import sparse
import torch
import torch.multiprocessing as mp
from .utils import l2_label

def non_negative(x):
    return x if x >= 0 else 0

def obj_F2(omega, d, diag_ind, eps = 1e-5):
    """
    Compute objective function ||F||² per row for given row ind.
    (S + l2 I) @ omega + d is assumed to be 0, since it is constantly 0 throughout the seminewton update
    when d = - (S + l2 I) @ omega from the start.
    """
    ind = torch.arange(omega.shape[0], device=omega.device)
    prox_log = (omega[ind, diag_ind] - d[ind, diag_ind] - torch.sqrt((omega[ind, diag_ind] + d[ind, diag_ind]) ** 2 + 4))/2

    dd = torch.where(torch.abs(omega) > eps, -d, torch.zeros_like(d))
    dd[ind, diag_ind] = prox_log

    return torch.square(dd).sum(dim = 1)/2

def Z(x):
    return - x / (2 * torch.sqrt(x**2 + 4))

def newt_update(X, omega, d, lamb, ind):
    """
    Semismooth newton algorithm for single row update.
    """
    n, p = X.shape
    next_omega = torch.zeros_like(d)
    # next_d = torch.zeros_like(d)

    omega_d = omega[ind] + d[ind]
    zk = Z(omega_d) 
    bk = -(zk + 1/2)/(zk - 1/2)
    ck = (zk * omega_d + torch.sqrt(omega_d ** 2 + 4)/2)/(zk - 1/2)
    dk_active = torch.zeros_like(d)
    dk_active[ind] = -ck

    # generate submatrix s_active
    s_active = X.T @ X / n
    s_active.diagonal().add_(lamb)
    s_active[ind, ind] += bk

    # Solve linear system Ax = b
    # omega_solved = torch.linalg.solve(s_active, -torch.cat([ck.view(1), dk_active]))
    L, _ = torch.linalg.cholesky_ex(s_active, check_errors=False)
    # diag_L = torch.diagonal(L)
    next_omega = torch.cholesky_solve(dk_active.unsqueeze(1), L).squeeze(1)
    # next_d = lamb * next_omega
    # next_d[ind] = bk * next_omega[ind] + ck
    
    return next_omega, bk * next_omega[ind] + ck

def backtrack_line_search(omega, d, omega_next, d_next, lamb, diag_ind, cfg):
    """
    Backtracking line search to find an appropriate step size.
    changes omega_next and d_next
    """
    max_inner = int(cfg["max_inner"])
    sigma = float(cfg["sigma"])
    rho = float(cfg["rho"])
    eps = float(cfg["eps"])
    rho_mk = 1.0

    F_old = obj_F2(omega, d, diag_ind, eps)
    F_new = obj_F2(omega_next, d_next, diag_ind, eps)

    active_mask = F_new > (1 - 2 * sigma * rho_mk) * F_old
    for j in range(max_inner):
        # if not torch.any(active_mask):
        #     break
        # backtracking line search
        rho_mk *= rho
        omega_next[active_mask] =  (1 - rho) * omega[active_mask] + rho * omega_next[active_mask]
        d_next[active_mask] = (1 - rho) * d[active_mask] + rho * d_next[active_mask]
        F_new[active_mask] = obj_F2(omega_next[active_mask], d_next[active_mask], diag_ind[active_mask], eps)

        # check if the progressing condition is made
        still_active = F_new[active_mask] > (1 - 2 * sigma * rho_mk) * F_old[active_mask]
        active_indices = torch.nonzero(active_mask).squeeze()
        active_mask[active_indices] = still_active
    return F_new, torch.where(active_mask.unsqueeze(-1), omega, omega_next), torch.where(active_mask.unsqueeze(-1), d, d_next), ~active_mask

def accord_snh_deb(X, lamb, cfg, logger, part, omega, penalty_idx = 0, task_idx = 0, device = 'cpu'):
    """
    Semismooth Newton method for solving the accord problem on a partition of the data.
    """
    flt = torch.float64 if cfg["float64"] else torch.float32
    eps = float(cfg["eps"])

    n, p = X.shape
    # compute for all entries in default
    d_off = 0
    b_size = p

    if part[1] > 0: 
        b_size = part[1] - part[0]
        d_off = part[0]
        if d_off + b_size > p:
            b_size = p - d_off

    all_ind = torch.arange(b_size, device=device)

    active = torch.abs(omega) > eps
    omega = torch.where(active, omega, 0.0)
    omega_next = omega.clone()

    d = - (omega @ X.T) @ X / n - lamb * omega
    converged = torch.zeros(b_size, dtype=torch.bool, device=device)

    d_next = d.clone()

    f2 = obj_F2(omega, d, all_ind + d_off, eps)

    logger.info("Penalty lambda: %.2f" % lamb)
    # logger.info("Omega_nnz: %d" % torch.sum(omega != 0.0))
    logger.info("Initial F2: {f2:6.4f}".format(f2=f2.sum().item()))
    ended = True

    cur_ind = all_ind[~converged]

    # Iterate over each row in the partition
    for i in range(cfg["max_round"]):
        if torch.all(converged).item():
            logger.info("All rows converged. Exiting.")
            break
        logger.info("({i:3d}) {row:d} rows for Newton update".format(i=i, row=torch.sum(~converged)))
        for j in cur_ind:
            active_set = torch.arange(p, device=device)[active[j]]
            omega_next[j, active_set], d_ind = newt_update(X[:,active_set], omega[j,active_set], d[j,active_set], lamb, torch.where(active_set == j + d_off)[0])
            d_next[j] = - (omega_next[j] @ X.T) @ X / n
            d_next[j, active_set] = 0.0
            d_next[j, j + d_off] = d_ind
        F_new, omega_newt, d_newt, sucess_flags = backtrack_line_search(omega[cur_ind], d[cur_ind], omega_next[cur_ind], d_next[cur_ind], lamb, cur_ind + d_off, cfg)
        omega[cur_ind] = omega_newt
        d[cur_ind] = d_newt

        not_converged = F_new > eps
        converged[cur_ind[~(not_converged)]] = True
        cur_ind = cur_ind[not_converged]

        logger.info("{converged:d}/{all_ind:d} rows converged.".format(i=i, converged=converged.sum().item(), all_ind=b_size))
        f2 = obj_F2(omega[cur_ind], d[cur_ind], cur_ind + d_off, eps)
        logger.info("F2: {f2:6.4f}".format(f2=f2.sum().item()))

    logger.info("Saving Results")
    run_hash = cfg.get("run_hash", "nohash")
    save_path = "%s_%s_%s_%s_debias" % (cfg["out_file"], run_hash, penalty_idx, task_idx)
    sparse.save_npz(save_path, sparse.csr_matrix(omega.cpu().numpy()))
    logger.info("Saving Complete!")

    return omega, ended