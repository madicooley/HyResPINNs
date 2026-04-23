import logging, os, json
from tabulate import tabulate
import jax.numpy as jnp
import numpy as np

def get_log_keys(log_dict):
    key_list = []
    for key in log_dict.keys():
        if key.endswith("_loss"):
            key_list.append(key)
        elif key.endswith("_error"):
            key_list.append(key)
    return key_list


class Logger:
    def __init__(self,  workdir: str, name: str = "main"):
        self.name = name
        self.logger = logging.getLogger(name)
        self.logger.handlers.clear()
        formatter = logging.Formatter(
            "[%(asctime)s - %(name)s - %(levelname)s] %(message)s", datefmt="%H:%M:%S"
        )
        streamhandler = logging.StreamHandler()
        streamhandler.setFormatter(formatter)
        streamhandler.setLevel(logging.INFO)

        # log_path = os.path.join(os.getcwd(), name, "logs")
        log_path = os.path.join(workdir, name, "logs")
        if not os.path.isdir(log_path):
            os.makedirs(log_path)

        info_filehandler = logging.FileHandler(log_path+"/"+name+"_info.log") # File handler
        info_filehandler.setFormatter(formatter)
        info_filehandler.setLevel(logging.INFO)

        debug_filehandler = logging.FileHandler(log_path+"/"+name+"_debug.log") # File handler
        debug_filehandler.setFormatter(formatter)
        debug_filehandler.setLevel(logging.DEBUG)

        self.logger.addHandler(streamhandler)
        self.logger.addHandler(info_filehandler)
        self.logger.addHandler(debug_filehandler)
        self.logger.propagate = False

        # Open JSONL file once for the whole run ---
        # stats_dir = os.path.join(os.getcwd(), name, "trnstats")
        stats_dir = os.path.join(workdir, name, "trnstats")
        os.makedirs(stats_dir, exist_ok=True)
        self._jsonl_path = os.path.join(stats_dir, "trnstats.jsonl")
        # line‐buffered so each '\n' flushes automatically
        self._jsonl_fh = open(self._jsonl_path, "a", buffering=1)

    def __del__(self):
        try:
            self._jsonl_fh.close()
        except Exception:
            pass

    def info(self, message):
        self.logger.info(message)

    def log_iter(self, step, start_time, end_time, log_dict, savejson=True):
        log_keys = get_log_keys(log_dict)
        log_list = [[key, "{:.3e}".format(log_dict[key])] for key in log_keys]

        message = tabulate(
            log_list,
            headers=[
                "Iter: {:3d}".format(step),
                "Time: {:.3f}".format(end_time - start_time),
            ],
            tablefmt="simple",
            numalign="right",
            disable_numparse=True,
        )

        header_length = len(message.split("\n")[0]) + 2
        dashed_line = "-" * header_length
        message = dashed_line + "\n" + message

        for line in message.split("\n"):
            self.logger.info(line)

        if savejson:
            log_dict["step"] = step
            # compact JSON (no spaces), + newline
            line = json.dumps(log_dict, separators=(",", ":"), ensure_ascii=False)
            self._jsonl_fh.write(line + "\n")
            # if you want double‐safety, uncomment the next line:
            # self._jsonl_fh.flush()

            # logdict_path = os.path.join(os.getcwd(), self.name, "trnstats")
            # if not os.path.isdir(logdict_path):
            #     os.makedirs(logdict_path)
            # log_dict["step"]=step
            # with open(logdict_path+'/trnstats.json', 'a+') as f:
            #     json.dump(log_dict, f, indent=2)







