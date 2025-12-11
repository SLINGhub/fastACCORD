import numpy as np
from scipy import sparse
import torch
import torch.multiprocessing as mp
import argparse, yaml
from datetime import datetime

from src.accord_snh import accord_snh_deb
from src.logger import setup_logger, setup_main_logger
#from src.util import scipy_csr_to_torch_coo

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

parts = partition_range(int(cfg["row_min"]), int(cfg["row_max"]), int(cfg["row_divide"]))
lambs = cfg["l1"]

def run_process(rank, task_queue, results_queue):
    device = torch.device(f"cuda:{rank}" if cfg["CUDA"] and torch.cuda.is_available() else "cpu")
    main_logger = setup_main_logger(args.log)
    logger = setup_logger(cfg, rank)
    X = torch.from_numpy(np.load(cfg["data_file"])).type(flt).to(device)
    while True:
        try:
            task_id, lamb_no = task_queue.get()
            if task_id is None:
                break

            omega_old = None
            if lamb_no > 0:
                try:
                    lam = tuple(float(item.strip()) for item in lambs[lamb_no - 1].split(','))
                    part_omega = sparse.load_npz("%s_%s_%s_%s.npz" % (cfg["out_file"], round(lam[0]*100), round(lam[1]*100), task_id + cfg["label_start"]))
                    omega_old = torch.from_numpy(part_omega.todense()).to(dtype = flt, device = device)
                except FileNotFoundError:
                    main_logger.error(f"Task {task_id}-{lamb_no}: previous omega does not exist.")
                    omega_old = None
            else: # load cfg for first lambda
                if cfg["resume_from_whole"] is not None:
                    whole_omega = sparse.load_npz(cfg["resume_from_whole"])
                    omega_old = torch.from_numpy((whole_omega[parts[task_id][0]:parts[task_id][1],:]).todense()).to(dtype = flt, device = device)
                if cfg["resume"] is not None:
                    part_omega = sparse.load_npz("%s_%s_%s_%s.npz" % (cfg["resume"], round(lam[0]*100), round(lam[1]*100), task_id + int(cfg["label_start"])))
                    omega_old = torch.from_numpy(part_omega.todense()).to(dtype = flt, device = device)

            lam = tuple(float(item.strip()) for item in lambs[lamb_no].split(','))
            # main_logger.info(f"Task {task_id}-{lamb_no} Started [{rank}]")
            logger.info("Task %d - row size: %d, starting from: %d" % (task_id, parts[task_id][1] - parts[task_id][0], parts[task_id][0]))
            # for lamb in lambs:
            _, finished = accord_snh_deb(X, lam, cfg, logger, part = parts[task_id], omega = omega_old, label = task_id + cfg["label_start"], device = device)
            results_queue.put((task_id, lamb_no + 1, finished))
            main_logger.info(f"Task {task_id}-{lamb_no} Completed [{rank}]")
        except Exception as ee:
            main_logger.error(f"Task {task_id}-{lamb_no}: Error {ee} on {rank}")
            results_queue.put((task_id, lamb_no + 1, ee))

if __name__ == "__main__":
    main_logger = setup_main_logger(args.log)
    main_logger.info("Start Time: %s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    num_workers = int(cfg["total_device"])
    num_rows = int(cfg["row_divide"])
    total_tasks = num_rows * (len(lambs) - int(cfg["l1_offset"]))

    mp.set_start_method('spawn', force=True)
    manager = mp.Manager()
    task_queue = manager.Queue()
    for i in range(num_rows):
        task_queue.put((i, int(cfg["l1_offset"])))
    results_queue = manager.Queue()

    workers = []
    for rank in range(num_workers):
        p = mp.Process(target=run_process, args = (rank, task_queue, results_queue))
        p.start()
        workers.append(p)

    results = []
    finished_tasks = 0
    while finished_tasks < total_tasks:
        task_id, lamb_no, result = results_queue.get()
        results.append((task_id, lamb_no - 1, result))
        finished_tasks += 1

        if lamb_no < len(lambs):
            task_queue.put((task_id, lamb_no))
        #main_logger.info(f"Progress: {finished_tasks}/{total_tasks} tasks completed.")

    for _ in range(num_workers):
        task_queue.put((None, None))

    for p in workers:
        p.join()

    main_logger.info("All processes completed: %s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    results.sort()

    err_proc = [(proc_id, lamb_no, result) for proc_id, lamb_no, result in results if isinstance(result, Exception)]
    if len(err_proc) > 0:
        main_logger.error("Error Occured.")
        for err in err_proc:
            main_logger.error("Task %s-%d: %s" % (err[0], err[1], err[2]))

    false_proc = [f"{proc_id}-{lamb_no:d}" for proc_id, lamb_no, result in results if not result]
    if len(false_proc) > 0:
        main_logger.info("Check following processes with maximum loop:")
        main_logger.info(", ".join(false_proc))
