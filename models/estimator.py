# here put the import lib
import torch
import torch.nn as nn


class SeqEstimator(nn.Module):
    """
    轻量级序列估计器 g(·; phi)
    用作"可达残差下界"的经验估计，对应原文的 Anomaly Mask 分支。

    关键设计约束（来自原文的理论可达性假设）：
      - 必须欠拟合主模型 —— 否则 S = f_res - g_res 的符号会错乱，异常检测失效
      - 这里通过「隐藏维度减半 + 单层 GRU + 共享时序结构」实现

    输出维度保持和主模型一致（hidden_size），从而可以用主模型同样的 BCE 框架计算残差。
    """

    def __init__(self, item_num: int, hidden_size: int, max_len: int,
                 dropout_rate: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.est_hidden = max(hidden_size // 2, 16)

        self.item_emb = nn.Embedding(item_num + 1, self.est_hidden, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len + 1, self.est_hidden)
        self.dropout = nn.Dropout(dropout_rate)

        # 单层 GRU，感受野相对 SASRec 显著受限（因果的但无多头注意力）
        self.gru = nn.GRU(self.est_hidden, self.est_hidden,
                          num_layers=1, batch_first=True)

        # 投影回主模型维度，便于计算与主模型对齐的残差
        self.proj = nn.Linear(self.est_hidden, hidden_size)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode_seq(self, seq: torch.Tensor,
                   positions: torch.Tensor) -> torch.Tensor:
        """(B, L) -> (B, L, hidden_size)"""
        x = self.item_emb(seq) + self.pos_emb(positions.long())
        x = self.dropout(x)
        h, _ = self.gru(x)
        return self.proj(h)

    def item_embedding(self, items: torch.Tensor) -> torch.Tensor:
        """供估计器计算 pos/neg logits 用"""
        return self.proj(self.item_emb(items))
