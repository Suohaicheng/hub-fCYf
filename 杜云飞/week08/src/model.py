#region 0. 模块说明
"""
文本匹配模型定义

教学重点：
  1. BiEncoder（表示型）— 共享 BERT 骨干，对两句分别编码，计算余弦相似度
     对应 Sentence-BERT 论文中的 Siamese 架构
  2. CrossEncoder（交互型）— 两句拼接后整体送入 BERT，直接输出匹配概率
  3. L2 归一化 — encode() 输出归一化向量后，余弦相似度等价于点积（更高效）
  4. num_hidden_layers — 限制 BERT 层数加速训练（4 层约为全量的 1/3 时间）
     原理：从完整 12 层权重中只加载前 N 层，其余丢弃

使用方式：
  from model import BiEncoder, CrossEncoder, build_biencoder, build_crossencoder

依赖：
  pip install torch transformers
"""
#endregion

#region 1. 导入库
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers import BertConfig, BertModel
#endregion


# ── BiEncoder ─────────────────────────────────────────────────────────────

#region 2. BiEncoder 表示型模型
#region 2.1 类：BiEncoder（共享 BERT 双塔）【类:BiEncoder,return (emb_a, emb_b)】
class BiEncoder(nn.Module):
    """
    表示型文本匹配：Siamese Bi-Encoder

    结构：
      shared BertModel → 池化 → Dropout → L2 归一化 → 句向量

    匹配方式：
      sim = cosine_similarity(encode(s1), encode(s2))
      sim ∈ [-1, 1]，越接近 1 越相似

    支持两种 Loss：
      CosineEmbeddingLoss — 直接用相似度与标签计算损失
      TripletLoss         — 拉近 (anchor, positive)，推远 (anchor, negative)

    参数：
      bert_path         : 预训练权重路径（本地目录或 HuggingFace 模型名）
      pool              : 向量提取策略，'cls' / 'mean' / 'max'
                          mean 在句子相似度任务上通常优于 cls（Sentence-BERT 结论）
      dropout           : Dropout 比例
      num_hidden_layers : BERT Transformer 层数；None = 全量 12 层，
                          建议课堂快速验证用 4 层，留 12 层给学生自行实验
    """

    #region 2.1.1 初始化：__init__（配置 BERT、池化与 Dropout）
    def __init__(self, bert_path, pool="mean", dropout=0.1, num_hidden_layers=None):
        super().__init__()
        # 校验池化方式，只允许 cls/mean/max 三种
        assert pool in ("cls", "mean", "max"), f"pool 须为 cls/mean/max，收到: {pool}"

        # 读取预训练配置；后续可覆盖 num_hidden_layers
        config = BertConfig.from_pretrained(bert_path)
        # 若指定层数，则限制 BERT Transformer 层数，加速训练
        if num_hidden_layers is not None:
            config.num_hidden_layers = num_hidden_layers

        # 临时降低 transformers 日志级别，避免加载权重时刷屏
        _prev = transformers.logging.get_verbosity()
        transformers.logging.set_verbosity_error()
        # 加载共享 BERT 骨干：BiEncoder 的“共享”体现在两句复用同一个 self.bert
        self.bert = BertModel.from_pretrained(bert_path, config=config)
        # 恢复原日志级别
        transformers.logging.set_verbosity(_prev)

        # 保存池化策略
        self.pool    = pool
        # Dropout 层，防止过拟合
        self.dropout = nn.Dropout(dropout)
    #endregion

    #region 2.1.2 方法：encode（单句编码并 L2 归一化）【函数:encode(input_ids, attention_mask, token_type_ids),return 句向量 [B,H]】
    def encode(self, input_ids, attention_mask, token_type_ids):
        """
        单句编码，返回 L2 归一化后的句向量 [B, H]

        L2 归一化后：cosine_sim(u, v) == dot(u, v)
        可用矩阵乘法批量计算所有两两相似度，适合向量检索场景（如 RAG）
        """
        # BERT 前向：输入 (B,L) 的 ID/掩码/句段，输出 last_hidden_state (B,L,H)
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        # 池化：把 token 序列 (B,L,H) 压成句向量 (B,H)
        vec = self._pool(out.last_hidden_state, attention_mask)  # [B, H]
        # 训练时随机置零，推理时自动关闭
        vec = self.dropout(vec)
        # L2 归一化：vec / ||vec||₂，使后续余弦相似度可用点积计算
        return F.normalize(vec, p=2, dim=-1)
    #endregion

    #region 2.1.3 方法：forward（分别编码两句）【函数:forward(batch_a, batch_b),return (emb_a, emb_b)】
    def forward(self, batch_a, batch_b):
        """返回 (emb_a, emb_b)，各形状 [B, H]，可直接计算余弦相似度"""
        # 编码句子 A：batch_a 是 **字典，键为 input_ids/attention_mask/token_type_ids
        emb_a = self.encode(**batch_a)
        # 编码句子 B：与 A 共享同一 BERT 参数
        emb_b = self.encode(**batch_b)
        # 返回两个句向量，形状均为 (B,H)
        return emb_a, emb_b
    #endregion

    #region 2.1.4 方法：_pool（cls/mean/max 三种池化）【函数:_pool(last_hidden, attention_mask),return 句向量 [B,H]】
    def _pool(self, last_hidden, attention_mask):
        # cls：取 [CLS] 位置向量 last_hidden[:,0,:]
        if self.pool == "cls":
            return last_hidden[:, 0, :]

        # attention_mask 扩展成 (B,L,1)，用于屏蔽 PAD 位置
        mask = attention_mask.unsqueeze(-1).float()  # [B, L, 1]

        # mean：对非 PAD token 求和后除以真实长度，得到平均向量
        if self.pool == "mean":
            sum_h = (last_hidden * mask).sum(dim=1)
            count = mask.sum(dim=1).clamp(min=1e-9)
            return sum_h / count

        # max：把 PAD 位置置为极小值 -1e9，再取最大，避免 PAD 干扰
        if self.pool == "max":
            masked = last_hidden + (1 - mask) * (-1e9)
            return masked.max(dim=1).values
    #endregion
#endregion
#endregion


# ── CrossEncoder ──────────────────────────────────────────────────────────

#region 3. CrossEncoder 交互型模型
#region 3.1 类：CrossEncoder（句对拼接后整体分类）【类:CrossEncoder,return logits [B,2]】
class CrossEncoder(nn.Module):
    """
    交互型文本匹配：Cross-Encoder

    结构：
      BertModel([CLS] s1 [SEP] s2 [SEP]) → CLS 向量 → Dropout → Linear(H, 2) → logits

    对比 BiEncoder：
      优点：两句在每一层都交互，表达能力更强，精度更高
      缺点：无法预计算向量，每对句子都要完整过 BERT，不适合大规模检索
      典型用途：Reranker（对召回的 Top-K 候选精排），即 rag_annual_report 中的做法

    参数：
      bert_path         : 预训练权重路径
      dropout           : 分类头 Dropout 比例
      num_hidden_layers : 同 BiEncoder，限层数加速
    """

    #region 3.1.1 初始化：__init__（配置 BERT 与二分类头）
    def __init__(self, bert_path, dropout=0.1, num_hidden_layers=None):
        super().__init__()

        # 读取预训练配置；后续可覆盖 num_hidden_layers
        config = BertConfig.from_pretrained(bert_path)
        # 若指定层数，则限制 BERT Transformer 层数，加速训练
        if num_hidden_layers is not None:
            config.num_hidden_layers = num_hidden_layers

        # 临时降低 transformers 日志级别，避免加载权重时刷屏
        _prev = transformers.logging.get_verbosity()
        transformers.logging.set_verbosity_error()
        # 加载 BERT 骨干，输入为拼接后的句对
        self.bert = BertModel.from_pretrained(bert_path, config=config)
        # 恢复原日志级别
        transformers.logging.set_verbosity(_prev)

        # BERT 隐藏维度 H
        hidden_size  = self.bert.config.hidden_size
        # Dropout 层，防止分类头过拟合
        self.dropout = nn.Dropout(dropout)
        # 分类头：H → 2 类 logits（匹配/不匹配）
        self.classifier = nn.Linear(hidden_size, 2)
    #endregion

    #region 3.1.2 方法：forward（句对分类）【函数:forward(input_ids, attention_mask, token_type_ids),return logits [B,2]】
    def forward(self, input_ids, attention_mask, token_type_ids):
        """返回 logits [B, 2]，未经 softmax（CrossEntropyLoss 内部处理）"""
        # BERT 前向：输入为拼接后的句对 (B,L)，输出 last_hidden_state (B,L,H)
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        # 取 [CLS] 向量作为整对句子的交互表示 (B,H)
        cls_vec = out.last_hidden_state[:, 0, :]  # [B, H]
        # 训练时随机置零，推理时自动关闭
        cls_vec = self.dropout(cls_vec)
        # 输出 logits (B,2)，CrossEntropyLoss 内部会做 softmax
        return self.classifier(cls_vec)            # [B, 2]
    #endregion
#endregion
#endregion


# ── 工厂函数 ──────────────────────────────────────────────────────────────

#region 4. 工厂函数与参数量打印
#region 4.1 函数：build_biencoder（构建 BiEncoder）【函数:build_biencoder(bert_path, pool, dropout, num_hidden_layers),return BiEncoder】
def build_biencoder(bert_path, pool="mean", dropout=0.1, num_hidden_layers=None):
    """构建 BiEncoder 并打印参数量。"""
    # 实例化 BiEncoder；参数原样传入
    model = BiEncoder(bert_path, pool=pool, dropout=dropout,
                      num_hidden_layers=num_hidden_layers)
    # 打印参数量，便于课堂观察层数对模型大小的影响
    _print_param_info(model, f"BiEncoder (pool={pool}, layers={num_hidden_layers or 12})")
    return model
#endregion

#region 4.2 函数：build_crossencoder（构建 CrossEncoder）【函数:build_crossencoder(bert_path, dropout, num_hidden_layers),return CrossEncoder】
def build_crossencoder(bert_path, dropout=0.1, num_hidden_layers=None):
    """构建 CrossEncoder 并打印参数量。"""
    # 实例化 CrossEncoder；参数原样传入
    model = CrossEncoder(bert_path, dropout=dropout,
                         num_hidden_layers=num_hidden_layers)
    # 打印参数量，便于课堂观察层数对模型大小的影响
    _print_param_info(model, f"CrossEncoder (layers={num_hidden_layers or 12})")
    return model
#endregion

#region 4.3 函数：_print_param_info（打印总参数量与 BERT 骨干参数量）【函数:_print_param_info(model, name),return 无】
def _print_param_info(model, name):
    # 总参数量（百万）
    total = sum(p.numel() for p in model.parameters()) / 1e6
    # BERT 骨干参数量（百万）
    bert  = sum(p.numel() for p in model.bert.parameters()) / 1e6
    # 打印模型名
    print(f"模型: {name}")
    # 打印总参数量与 BERT 骨干参数量
    print(f"参数量: {total:.1f}M  (BERT 骨干: {bert:.1f}M)")
#endregion
#endregion
