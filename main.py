import numpy as np
from scipy import sparse
import torch
import torch.multiprocessing as mp
import argparse, yaml, uuid
from datetime import datetime

from src.accord_snh import accord_snh
from src.logger import setup_logger, setup_main_logger
from src.utils import partition_range, l2_label

DEFAULT_CONFIG={
    "l12": [(0.2, 0.01)],
    "eps": 1e-7,
    "beta": 0.5,
    "sigma": 0.2,
    "gamma": 0.8,
    "rho": 0.5,
    "tau_init": 0.5,
    "max_outer": 100,
    "max_inner": 10,
    "max_active": 1000,
    "row_divide": 0,
    "label_offset": 0,
    "log_interval": 1,
    "resume": None,
    "resume_from_whole": None,
    "total_device": 1,
    "worker_per_device": 1,
    "l12_offset": 0,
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
lambs = cfg["l12"]

def process_task(task_id, lamb_no, X, cfg, main_logger, logger, device):
    omega_old = None
    start_lamb = int(cfg.get("l12_offset", 0))
    if lamb_no > start_lamb:
        try:
            part_omega = sparse.load_npz("%s_%s_%s_%s.npz" % (cfg["out_file"], cfg["run_hash"], lamb_no - 1, task_id + int(cfg["label_offset"])))
            omega_old = torch.from_numpy(part_omega.todense()).to(dtype = flt, device = device)
        except Exception:
            main_logger.error(f"Task {task_id}-{lamb_no}: previous omega does not exist.")
            omega_old = None
    else: # lamb_no == start_lamb
        if cfg["resume_from_whole"] is not None:
            whole_omega = sparse.load_npz(cfg["resume_from_whole"])
            omega_old = torch.from_numpy((whole_omega[parts[task_id][0]:parts[task_id][1],:]).todense()).to(dtype = flt, device = device)
        if cfg["resume"] is not None:
            # In resume case, we load from the provided prefix
            # If start_lamb > 0, we expect the files to have the penalty index (start_lamb - 1)
            if start_lamb > 0:
                part_omega = sparse.load_npz("%s_%s_%s.npz" % (cfg["resume"], start_lamb - 1, task_id + int(cfg["label_offset"])))
            else:
                part_omega = sparse.load_npz("%s_%s.npz" % (cfg["resume"], task_id + int(cfg["label_offset"])))
            omega_old = torch.from_numpy(part_omega.todense()).to(dtype = flt, device = device)

    lam = tuple(float(item.strip()) for item in lambs[lamb_no].split(','))
    logger.info("Task %d - row size: %d, starting from: %d" % (task_id, parts[task_id][1] - parts[task_id][0], parts[task_id][0]))
    _, finished = accord_snh(X, lam, cfg, logger, part = parts[task_id], omega = omega_old, penalty_idx = lamb_no, task_idx = task_id + int(cfg["label_offset"]), device = device)
    return finished

def run_process(rank, cfg, task_queue, results_queue):
    device = torch.device(f"cuda:{rank}" if cfg["CUDA"] and torch.cuda.is_available() else "cpu")
    main_logger = setup_main_logger(args.log)
    logger = setup_logger(cfg, rank)
    X = torch.from_numpy(np.load(cfg["data_file"])).type(flt).to(device)
    while True:
        try:
            task_id, lamb_no = task_queue.get()
            if task_id is None:
                break
            
            finished = process_task(task_id, lamb_no, X, cfg, main_logger, logger, device)
            results_queue.put((task_id, lamb_no + 1, finished))
            main_logger.info(f"Task {lamb_no}-{task_id} Completed [{rank}]")
        except Exception as ee:
            main_logger.error(f"Task {lamb_no}-{task_id}: Error {ee} on {rank}")
            results_queue.put((task_id, lamb_no + 1, ee))

if __name__ == "__main__":
    main_logger = setup_main_logger(args.log)
    
    # Hash Persistence: Check config, then resume path, then random
    if "run_hash" in config:
        run_hash = config["run_hash"]
    elif cfg["resume"]:
        try:
            parts = cfg["resume"].split('_')
            run_hash = parts[-1]
        except:
            run_hash = uuid.uuid4().hex[:4]
    else:
        run_hash = uuid.uuid4().hex[:4]

    cfg["run_hash"] = run_hash
    num_workers = int(cfg["total_device"])
    num_rows = int(cfg["row_divide"])
    start_lamb = int(cfg["l12_offset"])
    total_tasks = num_rows * (len(lambs) - start_lamb)

    main_logger.info("Start Time: %s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    main_logger.info(f"Run Hash: {run_hash}")
    main_logger.info(f"L12 Penalties: {cfg['l12'][start_lamb:]}")

    if num_workers > 1:
        mp.set_start_method('spawn', force=True)
        manager = mp.Manager()
        task_queue = manager.Queue()
        for i in range(num_rows):
            task_queue.put((i, start_lamb))
        results_queue = manager.Queue()

        workers = []
        for rank in range(num_workers):
            p = mp.Process(target=run_process, args = (rank, cfg, task_queue, results_queue))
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

    else:
        results = []
        rank = 0
        device = torch.device(f"cuda:{rank}" if cfg["CUDA"] and torch.cuda.is_available() else "cpu")
        logger = setup_logger(cfg, rank)
        X = torch.from_numpy(np.load(cfg["data_file"])).type(flt).to(device)

        for lamb_no in range(start_lamb, len(lambs)):
            for task_id in range(num_rows):
                try:
                    finished = process_task(task_id, lamb_no, X, cfg, main_logger, logger, device)
                    results.append((task_id, lamb_no, finished))
                    main_logger.info(f"Task {lamb_no}-{task_id} Completed [{rank}]")
                except Exception as ee:
                    main_logger.error(f"Task {lamb_no}-{task_id}: Error {ee} on {rank}")
                    results.append((task_id, lamb_no, ee))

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
