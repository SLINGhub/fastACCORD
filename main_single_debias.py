import numpy as np
from scipy import sparse
import torch
import argparse, yaml
from datetime import datetime

from src.accord_snh_deb import accord_snh_deb
from src.logger import setup_logger, setup_main_logger
from src.utils import partition_range

DEFAULT_CONFIG={
    "l1": [(10.0, 0.01)],
    "l1_offset": 0,
    "eps": 1e-7,
    "beta": 0.5,
    "sigma": 0.2,
    "gamma": 0.8,
    "rho": 0.5,
    "tau_init": 0.5,
    "max_outer": 100,
    "max_inner": 10,
    "row_divide": 0,
    "label_start": 0,
    "log_interval": 1,
    "resume": None,
    "resume_from_whole": None,
    "total_device": 1,
    "worker_per_device": 1,
    "CUDA": False,
    "float64": False
}

parser = argparse.ArgumentParser()
parser.add_argument("--config")
parser.add_argument("--log")
args = parser.parse_args()
with open(args.config) as f:
    config = yaml.safe_load(f)

cfg = {**DEFAULT_CONFIG, **config}
flt = torch.float64 if cfg["float64"] else torch.float32

parts = partition_range(int(cfg["row_min"]), int(cfg["row_max"]), int(cfg["row_divide"]))
lambs = cfg["l1"]

if __name__ == "__main__":
    main_logger = setup_main_logger(args.log)
    main_logger.info("Start Time: %s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    num_workers = 1
    num_rows = int(cfg["row_divide"])
    total_tasks = num_rows * (len(lambs))

    task_list = []
    results_list = []
    for j in range(len(lambs)):
        for i in range(num_rows):
            task_list.append((i, j))
        
    rank = 0
    device = torch.device(f"cuda:{rank}" if cfg["CUDA"] and torch.cuda.is_available() else "cpu")
    main_logger = setup_main_logger(args.log)
    logger = setup_logger(cfg, rank)
    main_logger.info("Device: %s" % device)
    X = torch.from_numpy(np.load(cfg["data_file"])).type(flt).to(device)
    whole_omega = sparse.load_npz(cfg["resume_from_whole"])
    for task_id, lamb_no in task_list:
        try:
            omega_old = torch.from_numpy((whole_omega[parts[task_id][0]:parts[task_id][1],:]).todense()).to(dtype = flt, device = device)
            lam = lambs[lamb_no]
            logger.info("Task %d - row size: %d, starting from: %d" % (task_id, parts[task_id][1] - parts[task_id][0], parts[task_id][0]))
            _, finished = accord_snh_deb(X, lam, cfg, logger, part = parts[task_id], omega = omega_old, label = task_id + cfg["label_start"], device = device)
            results_list.append((task_id, lamb_no, finished))
            main_logger.info(f"Task {task_id}-{lamb_no} Completed [{rank}]")
        except Exception as ee:
            main_logger.error(f"Task {task_id}-{lamb_no}: Error {ee} on {rank}")
            results_list.append((task_id, lamb_no, ee))

    main_logger.info("All processes completed: %s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    err_proc = [(proc_id, lamb_no, result) for proc_id, lamb_no, result in results_list if isinstance(result, Exception)]
    if len(err_proc) > 0:
        main_logger.error("Error Occured.")
        for err in err_proc:
            main_logger.error("Task %s-%d: %s" % (err[0], err[1], err[2]))

    false_proc = [f"{proc_id}-{lamb_no:d}" for proc_id, lamb_no, result in results_list if not result]
    if len(false_proc) > 0:
        main_logger.info("Check following processes with maximum loop:")
        main_logger.info(", ".join(false_proc))
