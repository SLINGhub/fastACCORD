import numpy as np
from scipy import sparse
import torch
import torch.multiprocessing as mp
import argparse, yaml
from datetime import datetime

from src.accord_snh import accord_snh
from src.logger import setup_logger, setup_main_logger
#from src.util import scipy_csr_to_torch_coo

DEFAULT_CONFIG={
    "l1": [0.2, 0.2],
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

def partition_range(start, stop, num_partitions):
    """
    Partitions a range(start, stop) into num_partitions roughly equal parts.
    """
    if num_partitions <= 0:
        return [(0,p)]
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

parts = partition_range(int(cfg["row_min"]), int(cfg["row_max"]), int(cfg["row_divide"]))
lambs = cfg["l1"]

def run_process(rank, task_queue, results_queue):
    device = torch.device(f"cuda:{rank}" if cfg["CUDA"] and torch.cuda.is_available() else "cpu")
    main_logger = setup_main_logger(args.log)
    logger = setup_logger(cfg, rank)
    # try:
    X = torch.from_numpy(np.load(cfg["data_file"])).type(flt).to(device)
    while True:
        task_id = task_queue.get()
        if task_id is None:
            break
        
        omega_old = None
        if cfg["resume_from_whole"] is not None:
            whole_omega = sparse.load_npz(cfg["resume_from_whole"])
            omega_old = torch.from_numpy((whole_omega[parts[task_id][0]:parts[task_id][1],:]).todense()).to(dtype = flt, device = device)
        if cfg["resume"] is not None:
            part_omega = sparse.load_npz("%s_%s_%s_%s.npz" % (cfg["resume"], lambs[0][0], lambs[0][1], task_id + cfg["label_start"]))
            omega_old = torch.from_numpy(part_omega.todense()).to(dtype = flt, device = device)

        main_logger.info(f"Task {task_id} Started [{rank}]")
        for lamb in lambs:
            lam = tuple(float(item.strip()) for item in lamb.split(','))
            omega_old, finished = accord_snh(X, lam, cfg, logger, part = parts[task_id], omega = omega_old, label = task_id + cfg["label_start"], device = device)
            results_queue.put((task_id, finished, lam[0], lam[1]))
        main_logger.info(f"Task {task_id} Completed [{rank}]")
        # except Exception as ee:
        #     main_logger.error(f"Task {task_id}: Error {ee} on {task_id}")
        #     results_queue.put((task_id, ee))
        # finally:

if __name__ == "__main__":
    main_logger = setup_main_logger(args.log)
    main_logger.info("Start Time: %s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    num_workers = int(cfg["total_device"])
    num_tasks = int(cfg["row_divide"])

    mp.set_start_method('spawn', force=True)
    manager = mp.Manager()
    task_queue = manager.Queue()
    for i in range(num_tasks):
        task_queue.put(i)
    for _ in range(num_workers):
        task_queue.put(None)
    results_queue = manager.Queue()

    workers = []
    for rank in range(num_workers):
        p = mp.Process(target=run_process, args = (rank, task_queue, results_queue))
        p.start()
        workers.append(p)

    for p in workers:
        p.join()

    main_logger.info("All processes completed: %s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    results = []
    while not results_queue.empty():
        results.append(results_queue.get())
    results.sort()

    err_proc = [(proc_id, result, lamb1, lamb2) for proc_id, result, lamb1, lamb2 in results if isinstance(result, Exception)]
    if len(err_proc) > 0:
        main_logger.error("Error Occured.")
        for err in err_proc:
            main_logger.error("Process %s (%.2f/%.2f): %s" % (err[0], err[2], err[3], err[1]))

    false_proc = [f"{proc_id} ({lamb1:.2f}/{lamb2:.2f})" for proc_id, result, lamb1, lamb2 in results if not result]
    if len(false_proc) > 0:
        main_logger.info("Check following processes with maximum loop:")
        main_logger.info(", ".join(false_proc))
