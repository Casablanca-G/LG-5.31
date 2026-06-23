# here put the import lib
from trainers.cdsr_trainer import CDSRTrainer
from models.SelLLMCDSR import SelLLM4CDSR
from models.selective_mask import SelectiveMask


class SelCDSRTrainer(CDSRTrainer):
    """
    LLM4CDSR + Selective Learning 专用 trainer。

    相对 CDSRTrainer 的唯一差异：
      1. _create_model 里构造 SelLLM4CDSR 并挂载 SelectiveMask
      2. _train_one_epoch 末尾调用 mask 的 on_epoch_end 触发不确定性掩码更新

    eval / save_item_emb / eval_cold 等路径完全不需要改，
    因为 selective_mask 只在 self.training == True 时生效。
    """

    def __init__(self, args, logger, writer, device, generator):
        super().__init__(args, logger, writer, device, generator)

    def _create_model(self):
        self.item_num_dict = self.generator.get_item_num_dict()

        if self.args.model_name == "sel_llm4cdsr":
            self.model = SelLLM4CDSR(
                self.user_num, self.item_num_dict, self.device, self.args)
        else:
            raise ValueError(
                f"SelCDSRTrainer does not support model_name={self.args.model_name}")

        self.model.to(self.device)

        # 构造并挂载选择性掩码
        self.mask_module = SelectiveMask(
            num_users=self.user_num,
            max_len=self.args.max_len,
            r_u=getattr(self.args, "r_u", 0.3),
            r_a=getattr(self.args, "r_a", 0.3),
            history_window=getattr(self.args, "history_window", 3),
            warmup_epochs=getattr(self.args, "warmup_epochs", 5),
            device=self.device,
        )
        self.model.selective_mask = self.mask_module

        self.logger.info(
            "[SelectiveMask] r_u=%.2f, r_a=%.2f, K=%d, warmup=%d" % (
                self.mask_module.r_u, self.mask_module.r_a,
                self.mask_module.K, self.mask_module.warmup_epochs)
        )

    def _train_one_epoch(self, epoch):
        # 父类（SeqTrainer）完成一个 epoch 的训练
        super()._train_one_epoch(epoch)

        # epoch 末更新不确定性掩码
        self.mask_module.on_epoch_end()

        stats = self.mask_module.get_stats()
        self.logger.info("[SelectiveMask] epoch %d done | %s" % (epoch, str(stats)))
