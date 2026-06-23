# here put the import lib
import torch


class SelectiveMask:
    """
    选择性学习双掩码模块（CDSR 适配版）
    ==================================================
    对应论文: Selective Learning for Deep Time Series Forecasting (NeurIPS 2025)

    设计要点：
      - 不确定性掩码 M_u: 基于残差在最近 K 个 epoch 上的方差估计熵
          （高斯假设下 H(eps) = 0.5*ln(2*pi*e*sigma^2)，与 sigma^2 单调一致，直接用方差）
          掩掉残差方差最大的 top-r_u%（"学不稳"，即不同上下文下预测忽高忽低的位置）
      - 异常掩码 M_a: 基于主模型残差与估计器残差的差值 S = main_res - est_res
          掩掉 S 最小的 top-r_a%（"学不到"，即连简单基线都无法压榨的位置——本质噪声）
      - 最终 keep_mask = not(M_u or M_a) = not_M_u and not_M_a

    推荐场景下的关键映射：
      - 残差 = 每个序列位置上的 pos_BCE + neg_BCE (与训练目标一致，无额外开销)
      - "多次预测" = 跨 epoch 累积（循环缓冲区），替代原论文的滑动窗口内重复预测
      - 通道独立 = 域独立 (AB / A / B 三流各自维护)
      - 预热 warmup_epochs 个 epoch 填满循环缓冲区后才启动掩码（定理 1 保证方差估计可靠）

    使用方式（由 trainer 持有）：
      >>> mask = SelectiveMask(num_users, max_len, r_u=0.3, r_a=0.3, ...)
      >>> model.selective_mask = mask                       # 挂载到模型
      >>> # 每个 step: model.forward 内部自动调用 update_residuals + combine_mask
      >>> mask.on_epoch_end()                               # epoch 末更新不确定性掩码
    """

    def __init__(
        self,
        num_users: int,
        max_len: int,
        r_u: float = 0.3,
        r_a: float = 0.3,
        history_window: int = 3,
        warmup_epochs: int = 5,
        device: str = "cpu",
        domains=("AB", "A", "B"),
    ):
        self.num_users = num_users
        self.max_len = max_len
        self.r_u = r_u
        self.r_a = r_a
        self.K = history_window
        self.warmup_epochs = warmup_epochs
        self.device = device
        self.domains = tuple(domains)

        self.epoch_counter = 0
        self.activated = False   # warmup 之后才置为 True

        # 每个域的循环缓冲区 (num_users+1, max_len, K)  ——  CPU 存储，省显存
        self.buffers = {d: torch.zeros(num_users + 1, max_len, self.K)
                        for d in self.domains}
        # 每个用户在该域被访问的次数，决定循环缓冲区写入槽位
        self.counters = {d: torch.zeros(num_users + 1, dtype=torch.long)
                         for d in self.domains}
        # 当前 epoch 的不确定性掩码: (num_users+1, max_len) bool, True = keep
        self.unc_masks = {d: None for d in self.domains}

    # ======================================================================
    # 写入残差（训练步内调用）
    # ======================================================================
    @torch.no_grad()
    def update_residuals(self, user_ids: torch.Tensor,
                         residuals: torch.Tensor, domain: str):
        """
        user_ids : (B,)  long
        residuals: (B, max_len)  已 detach 的 per-position BCE 残差
        domain   : 'AB' | 'A' | 'B'
        """
        assert domain in self.buffers, f"Unknown domain: {domain}"

        uids = user_ids.detach().cpu().long()
        res = residuals.detach().cpu().float()

        # 当前该用户该域应写入的循环槽位
        slot = (self.counters[domain][uids] % self.K).long()       # (B,)

        # 向量化写入: buffers[domain][uids[b], :, slot[b]] = res[b]
        # 注意：同 batch 内若同一 user_id 重复出现且 slot 相同，后写覆盖前写（实际 CDSR 中不会）
        self.buffers[domain][uids, :, slot] = res

        self.counters[domain][uids] += 1

    # ======================================================================
    # epoch 末：更新不确定性掩码（对应论文 Eq. 11）
    # ======================================================================
    @torch.no_grad()
    def on_epoch_end(self):
        self.epoch_counter += 1

        # 预热未完成 —— 不启动掩码
        if self.epoch_counter < self.warmup_epochs:
            return

        for d in self.domains:
            # 只有循环缓冲区被完整填满的用户才参与方差估计（对应定理 1 对迭代次数的要求）
            full = self.counters[d] >= self.K                       # (N,)
            if full.sum() == 0:
                continue

            # 方差 ∝ 熵（高斯假设）
            var = self.buffers[d].var(dim=-1, unbiased=False)       # (N, L)

            # 全域统一阈值 (channel-independent spirit: 每个域独立算，但域内统一)
            valid_var = var[full]
            valid_var = valid_var[valid_var > 1e-10]                 # 去掉 padding 和常数位置
            if valid_var.numel() == 0:
                continue

            threshold = torch.quantile(valid_var, 1 - self.r_u)      # 上 r_u% 分位
            keep = var < threshold                                   # True = keep
            keep[~full] = True                                       # 未填满的默认保留
            self.unc_masks[d] = keep

        self.activated = True

    # ======================================================================
    # 合成最终 keep 掩码（训练 forward 内调用）
    # ======================================================================
    @torch.no_grad()
    def combine_mask(self,
                     user_ids: torch.Tensor,
                     main_residual: torch.Tensor,
                     est_residual: torch.Tensor,
                     valid_mask: torch.Tensor,
                     domain: str) -> torch.Tensor:
        """
        返回 (B, L) float keep_mask，1 = 保留参与 loss，0 = 过滤。
        warmup 未结束时返回 valid_mask（即只过滤 padding）。
        """
        if not self.activated:
            return valid_mask.float()

        B, L = main_residual.shape

        # --- M_u: 查表 ---
        unc_mask_cpu = self.unc_masks.get(domain)
        if unc_mask_cpu is None:
            unc_keep = torch.ones(B, L, dtype=torch.bool, device=self.device)
        else:
            unc_keep = unc_mask_cpu[user_ids.detach().cpu()].to(self.device)

        # --- M_a: S = main_res - est_res, 过滤每样本 r_a 分位数以下的位置 ---
        S = main_residual - est_residual
        # padding 位置填 +inf，保证它们在排序后位于末尾、不参与 quantile
        S_padded = S.masked_fill(~valid_mask, float('inf'))
        # 沿 L 维排序后用 gather 取每样本的 r_a 分位索引（向量化 per-sample quantile）
        S_sorted, _ = S_padded.sort(dim=1)                           # (B, L)
        n_valid = valid_mask.sum(dim=1).clamp(min=1)                 # (B,)
        k_idx = (n_valid.float() * self.r_a).long().clamp(
            min=0, max=L - 1)
        thr = S_sorted.gather(1, k_idx.unsqueeze(1))                 # (B, 1)
        ano_keep = S > thr                                           # (B, L)

        # M_u or M_a 过滤 → 等价于 keep_mask = not_M_u and not_M_a and valid
        keep = unc_keep & ano_keep & valid_mask
        return keep.float()

    # ======================================================================
    # 诊断
    # ======================================================================
    def get_stats(self):
        """返回可打印的统计信息，方便观察掩码激活状况"""
        stats = {
            "epoch": self.epoch_counter,
            "activated": self.activated,
        }
        if self.activated:
            for d in self.domains:
                if self.unc_masks[d] is not None:
                    m = self.unc_masks[d]
                    stats[f"unc_keep_ratio_{d}"] = m.float().mean().item()
        return stats
