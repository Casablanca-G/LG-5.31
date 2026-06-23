# here put the import lib
import torch
import torch.nn as nn

from models.LLMCDSR import LLM4CDSR
from models.estimator import SeqEstimator


class SelLLM4CDSR(LLM4CDSR):
    """
    LLM4CDSR + Selective Learning
    ==================================================
    在 LLM4CDSR 基础上嵌入选择性学习双掩码机制：

      1. 保留 LLM4CDSR 的所有原有组件：
           - 三个域流（AB / A / B）的 SASRec backbone + LLM item embedding
           - α · L_reg   (LLM item emb 跨域对齐的对比 loss)
           - β · L_user  (LLM user emb 引导的对比 loss)
           - A/B 流的 logits 加上 AB 流对应位置的 logits（域增强）

      2. 替换"seq-to-seq BCE loss"为「掩码后 BCE loss」：
           - 每个位置的 residual = pos_BCE + neg_BCE
           - 为每个流配一个 SeqEstimator，计算估计器残差（供 M_a 使用）
           - forward 内调用 selective_mask.combine_mask 得到 keep_mask
           - 最终 loss 只在 keep_mask == 1 的位置求均值

      3. 新增 λ_est · L_est：估计器 g 的独立预测 loss，保证它收敛到"朴素下界"

    `selective_mask` 属性由 trainer 在 _create_model 时挂载进来。
    eval/predict 路径完全不走掩码，继承自父类。
    """

    def __init__(self, user_num, item_num_dict, device, args):
        super().__init__(user_num, item_num_dict, device, args)

        # --- 三个流各自的估计器 ---
        self.estAB = SeqEstimator(
            item_num=self.item_numA + self.item_numB,
            hidden_size=args.hidden_size,
            max_len=args.max_len,
            dropout_rate=args.dropout_rate,
        )
        self.estA = SeqEstimator(
            item_num=self.item_numA,
            hidden_size=args.hidden_size,
            max_len=args.max_len,
            dropout_rate=args.dropout_rate,
        )
        self.estB = SeqEstimator(
            item_num=self.item_numB,
            hidden_size=args.hidden_size,
            max_len=args.max_len,
            dropout_rate=args.dropout_rate,
        )

        # 估计器 loss 的权重
        self.lambda_est = getattr(args, "lambda_est", 0.1)

        # 由 trainer 挂载：见 SelCDSRTrainer._create_model
        self.selective_mask = None

    # ----------------------------------------------------------------------
    # 工具：per-position BCE loss (pos + neg)
    # ----------------------------------------------------------------------
    def _per_pos_bce(self, pos_logits: torch.Tensor,
                    neg_logits: torch.Tensor) -> torch.Tensor:
        pos_labels = torch.ones_like(pos_logits)
        neg_labels = torch.zeros_like(neg_logits)
        pl = self.loss_func(pos_logits, pos_labels)     # (B, L)
        nl = self.loss_func(neg_logits, neg_labels)     # (B, L)
        return pl + nl

    # ----------------------------------------------------------------------
    # 估计器前向（BCE 形式）—— 得到估计器的 per-position 残差
    # ----------------------------------------------------------------------
    def _estimator_per_pos_loss(self, estimator, seq_x, pos_x, neg_x, positions_x):
        feats = estimator.encode_seq(seq_x, positions_x)         # (B, L, H)
        pos_emb_est = estimator.item_embedding(pos_x)            # (B, L, H)
        neg_emb_est = estimator.item_embedding(neg_x)            # (B, L, H)
        pos_logits = (feats * pos_emb_est).sum(dim=-1)           # (B, L)
        neg_logits = (feats * neg_emb_est).sum(dim=-1)           # (B, L)
        return self._per_pos_bce(pos_logits, neg_logits)         # (B, L)

    # ----------------------------------------------------------------------
    # 主 forward
    # ----------------------------------------------------------------------
    def forward(self,
                seq, pos, neg, positions,
                seqA, posA, negA, positionsA,
                seqB, posB, negB, positionsB,
                target_domain, domain_mask,
                reg_A, reg_B,
                user_id,
                **kwargs):

        # ==================================================================
        # 1. 主模型三流前向，得到 logits 和 per-position 残差
        # ==================================================================
        # --- AB 流 ---
        log_feats = self.log2feats(seq, positions, domain="AB")
        pos_embs = self._get_embedding(pos, domain="AB")
        neg_embs = self._get_embedding(neg, domain="AB")
        pos_logits = (log_feats * pos_embs).sum(dim=-1)
        neg_logits = (log_feats * neg_embs).sum(dim=-1)

        # --- A 流 ---
        log_featsA = self.log2feats(seqA, positionsA, domain="A")
        pos_embsA = self._get_embedding(posA, domain="A")
        neg_embsA = self._get_embedding(negA, domain="A")
        pos_logitsA = (log_featsA * pos_embsA).sum(dim=-1)
        neg_logitsA = (log_featsA * neg_embsA).sum(dim=-1)
        # 域增强：A 流加上 AB 流在对应位置的贡献（保留 LLM4CDSR 原设计）
        pos_logitsA = pos_logitsA.clone()
        neg_logitsA = neg_logitsA.clone()
        pos_logitsA[posA > 0] = pos_logitsA[posA > 0] + pos_logits[domain_mask == 0]
        neg_logitsA[posA > 0] = neg_logitsA[posA > 0] + neg_logits[domain_mask == 0]

        # --- B 流 ---
        log_featsB = self.log2feats(seqB, positionsB, domain="B")
        pos_embsB = self._get_embedding(posB, domain="B")
        neg_embsB = self._get_embedding(negB, domain="B")
        pos_logitsB = (log_featsB * pos_embsB).sum(dim=-1)
        neg_logitsB = (log_featsB * neg_embsB).sum(dim=-1)
        pos_logitsB = pos_logitsB.clone()
        neg_logitsB = neg_logitsB.clone()
        pos_logitsB[posB > 0] = pos_logitsB[posB > 0] + pos_logits[domain_mask == 1]
        neg_logitsB[posB > 0] = neg_logitsB[posB > 0] + neg_logits[domain_mask == 1]

        # Per-position 残差 (B, L)
        res_AB = self._per_pos_bce(pos_logits, neg_logits)
        res_A = self._per_pos_bce(pos_logitsA, neg_logitsA)
        res_B = self._per_pos_bce(pos_logitsB, neg_logitsB)

        valid_AB = (pos != 0)
        valid_A = (posA != 0)
        valid_B = (posB != 0)

        # ==================================================================
        # 2. 估计器前向 + 残差
        # ==================================================================
        res_est_AB = self._estimator_per_pos_loss(self.estAB, seq,  pos,  neg,  positions)
        res_est_A  = self._estimator_per_pos_loss(self.estA,  seqA, posA, negA, positionsA)
        res_est_B  = self._estimator_per_pos_loss(self.estB,  seqB, posB, negB, positionsB)

        # ==================================================================
        # 3. 残差写入循环缓冲区 (只在训练时)
        # ==================================================================
        if self.training and self.selective_mask is not None:
            self.selective_mask.update_residuals(user_id, res_AB.detach(), "AB")
            self.selective_mask.update_residuals(user_id, res_A.detach(), "A")
            self.selective_mask.update_residuals(user_id, res_B.detach(), "B")

        # ==================================================================
        # 4. 组合双掩码
        # ==================================================================
        if self.training and self.selective_mask is not None:
            keep_AB = self.selective_mask.combine_mask(
                user_id, res_AB.detach(), res_est_AB.detach(), valid_AB, "AB")
            keep_A = self.selective_mask.combine_mask(
                user_id, res_A.detach(), res_est_A.detach(), valid_A, "A")
            keep_B = self.selective_mask.combine_mask(
                user_id, res_B.detach(), res_est_B.detach(), valid_B, "B")
        else:
            keep_AB = valid_AB.float()
            keep_A = valid_A.float()
            keep_B = valid_B.float()

        # ==================================================================
        # 5. 掩码加权聚合主 loss
        # ==================================================================
        def masked_mean(loss_pp, keep):
            tot = (loss_pp * keep).sum()
            cnt = keep.sum().clamp(min=1.0)
            return tot / cnt

        loss_main = (masked_mean(res_AB, keep_AB)
                     + masked_mean(res_A,  keep_A)
                     + masked_mean(res_B,  keep_B))

        # ==================================================================
        # 6. 估计器自身 loss (不用 selective mask，只用 valid_mask)
        # 估计器要独立收敛到"朴素可达下界"
        # ==================================================================
        loss_est = (masked_mean(res_est_AB, valid_AB.float())
                    + masked_mean(res_est_A, valid_A.float())
                    + masked_mean(res_est_B, valid_B.float()))

        loss = loss_main + self.lambda_est * loss_est

        # ==================================================================
        # 7. LLM item embedding 正则 (对应 LLM4CDSR.forward 的 α·L_reg)
        # ==================================================================
        reg_A_ = reg_A[reg_A > 0]
        reg_B_ = reg_B[reg_B > 0]
        if reg_A_.numel() > 0 and reg_B_.numel() > 0:
            reg_A_emb = self._get_embedding(reg_A_, domain="AB")
            reg_B_emb = self._get_embedding(reg_B_, domain="AB")
            reg_loss = self.reg_loss_func(reg_A_emb, reg_B_emb)
            loss = loss + self.alpha * reg_loss

        # ==================================================================
        # 8. LLM user embedding 引导 (对应 β·L_user)
        # ==================================================================
        final_feat = log_feats[:, -1, :]
        llm_feats = self.user_emb_llm(user_id)
        llm_feats = self.user_adapter(llm_feats)
        user_loss = self.user_loss_func(llm_feats, final_feat)
        loss = loss + self.beta * user_loss

        return loss
