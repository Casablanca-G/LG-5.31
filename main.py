# here put the import lib
import os
import argparse
import torch

from generators.generator import CDSRRegSeq2SeqGeneratorUser
from trainers.cdsr_trainer import CDSRTrainer
from trainers.sel_cdsr_trainer import SelCDSRTrainer                   # <-- 新增
from zujian.utils import set_seed
from zujian.logger import Logger
from zujian.argument import *

import setproctitle
setproctitle.setproctitle("LLM4CDSR")


parser = argparse.ArgumentParser()
parser = get_main_arguments(parser)
parser = get_model_arguments(parser)
parser = get_train_arguments(parser)

# ============================================================
# 新增：选择性学习相关超参
# ============================================================
parser.add_argument("--r_u", type=float, default=1.0,
                    help="Uncertainty mask ratio")
parser.add_argument("--r_a", type=float, default=1.0,
                    help="Anomaly mask ratio")
parser.add_argument("--history_window", type=int, default=3,
                    help="循环缓冲区长度 K（用于跨 epoch 残差方差估计）")
parser.add_argument("--warmup_epochs", type=int, default=5,
                    help="掩码启动前的预热 epoch 数（需 >= history_window）")
parser.add_argument("--lambda_est", type=float, default=0.1,
                    help="估计器 loss 的权重")

torch.autograd.set_detect_anomaly(True)

args = parser.parse_args()
set_seed(args.seed)
args.output_dir = os.path.join(args.output_dir, args.dataset)
args.pretrain_dir = os.path.join(args.output_dir, args.pretrain_dir)
args.output_dir = os.path.join(args.output_dir, args.model_name)
args.output_dir = os.path.join(args.output_dir, args.check_path)
args.llm_emb_path = os.path.join(
    "data/" + args.dataset + "/handled/", "{}.pkl".format(args.llm_emb_file))


def main():

    log_manager = Logger(args)
    logger, writer = log_manager.get_logger()
    args.now_str = log_manager.get_now_str()

    device = torch.device("cuda:" + str(args.gpu_id)
                          if torch.cuda.is_available() and not args.no_cuda
                          else "cpu")

    os.makedirs(args.output_dir, exist_ok=True)

    # -------- generator --------
    if args.model_name in ["llm4cdsr", "sel_llm4cdsr"]:                # <-- 新增 sel_llm4cdsr
        generator = CDSRRegSeq2SeqGeneratorUser(args, logger, device)
    else:
        raise ValueError

    # -------- trainer --------
    if args.model_name == "llm4cdsr":
        trainer = CDSRTrainer(args, logger, writer, device, generator)
    elif args.model_name == "sel_llm4cdsr":                            # <-- 新增分支
        trainer = SelCDSRTrainer(args, logger, writer, device, generator)
    else:
        raise ValueError

    if args.do_test:
        trainer.test()
    elif args.do_emb:
        trainer.save_item_emb()
    elif args.do_group:
        trainer.test_group()
    else:
        trainer.train()

    log_manager.end_log()


if __name__ == "__main__":
    main()