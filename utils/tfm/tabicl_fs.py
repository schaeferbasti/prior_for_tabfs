"""Feature-importance model on the TabICLv2 backbone, mirroring ``NanoTabPFNModel``'s importance path.

nanoTabPFN version (utils/tfm/nanoTabPFN.py)       this version
-------------------------------------------       -----------------------------------------------
FeatureEncoder + TargetEncoder: cell embeddings   TabICLv2 column embedder: cell embeddings,
                                                  target-aware (each column sees y)
TransformerEncoderLayer x3: attention between     TabICLv2 row interaction: attention between
features and between rows                         features (all blocks run in full, incl. the last,
                                                  which TabICLv2 runs on its CLS tokens only)
src[:, :, :D, :]: one embedding per cell          same, after undoing TabICLv2's feature grouping
pooling over rows                                 attention pooling over rows with a learned query
importance_head MLP -> (B, D)                     same
SmoothL1 against the teacher's importance         same (loss lives in the training script)

All rows are context (no X_test), as in the nanoTabPFN importance path. TabICLv2's in-context
learning stage (``icl_predictor``) is not used for the importance; it is kept in the module so
that its prediction loss can be added as an auxiliary loss.

Every parameter is trainable: the loss on the importance prediction backpropagates through the
pooling, the row interaction and the column embedder, so the backbone learns to encode feature
importance, exactly as in the nanoTabPFN version. The only difference is the initialization:
the backbone starts from the pretrained TabICLv2 weights instead of random weights
(``pretrained=False`` gives the from-scratch variant). ``freeze`` freezes stages, e.g. to train
the head alone for the first steps.
"""

from __future__ import annotations

from typing import Iterable, Optional

import torch
from torch import Tensor, nn

from tabicl._model.tabicl import TabICL
from utils.fs.tabicl_teacher import load_tabicl


class TabICLFeatureImportanceModel(nn.Module):
    def __init__(
        self,
        checkpoint: Optional[str] = None,
        pretrained: bool = True,
        num_pool_heads: int = 4,
        freeze: Iterable[str] = (),
    ):
        """
        :param checkpoint: TabICLv2 checkpoint path; the released classifier is downloaded if None.
        :param pretrained: start the backbone from the pretrained weights (else: same architecture,
            random weights).
        :param freeze: backbone stages to freeze, any of "col_embedder", "row_interactor".
        """
        super().__init__()
        backbone, config = load_tabicl(checkpoint)
        if not pretrained:
            backbone = TabICL(**config)
        self.backbone: TabICL = backbone
        self.config = config
        E = config["embed_dim"]
        self.num_cls = self.backbone.row_interactor.num_cls

        col = self.backbone.col_embedder
        grouped = bool(col.feature_group)
        if grouped and col.feature_group not in (True, "same"):
            raise NotImplementedError("only the 'same' feature grouping of the released TabICLv2 is supported")
        self.group_size = col.feature_group_size if grouped else 1

        # Token g of the column embedder holds features (g + 2**i) % H, i < group_size
        # (ColEmbedding.feature_grouping). Each feature is gathered from the tokens it appears in.
        self.ungroup = nn.Linear(self.group_size * E, E)
        self.norm = nn.LayerNorm(E)
        self.pool_query = nn.Parameter(torch.randn(1, 1, E) * 0.02)
        self.pooler = nn.MultiheadAttention(E, num_pool_heads, batch_first=True)
        self.importance_head = nn.Sequential(nn.Linear(E, E), nn.GELU(), nn.Linear(E, 1))

        for stage in freeze:
            for p in getattr(self.backbone, stage).parameters():
                p.requires_grad_(False)

    def feature_token_index(self, H: int, device) -> Tensor:
        """(H, group_size): indices of the tokens that contain feature j."""
        j = torch.arange(H, device=device).unsqueeze(1)
        shifts = torch.tensor([2**i for i in range(self.group_size)], device=device) if self.group_size > 1 \
            else torch.zeros(1, dtype=torch.long, device=device)
        return (j - shifts) % H

    def cell_embeddings(self, X: Tensor, y: Tensor, d: Optional[Tensor] = None) -> Tensor:
        """(B, T, H, E): one embedding per cell after the column embedder and the row interaction."""
        B, T, H = X.shape
        # With feature grouping the column embedder takes no d (padded zero columns are embedded);
        # padded features are masked in the row interaction below.
        col_d = None if self.group_size > 1 else d
        emb = self.backbone.col_embedder._train_forward(X, y.float(), d=col_d)  # (B, T, C+H, E), all rows context
        ri = self.backbone.row_interactor
        C = self.num_cls
        cls = ri.cls_tokens.expand(B, T, C, ri.embed_dim).to(emb.dtype)
        emb = torch.cat([cls, emb[:, :, C:]], dim=2)  # not in place, so frozen embeddings work too
        key_mask = None
        if d is not None:
            idx = torch.arange(C + H, device=X.device).view(1, 1, -1)
            key_mask = (idx >= (d + C).view(B, 1, 1)).expand(B, T, -1)
        for block in ri.tf_row.blocks:
            emb = block(emb, key_padding_mask=key_mask, rope=ri.tf_row.rope)
        return emb[:, :, C:]  # (B, T, H, E)

    def forward(self, X: Tensor, y: Tensor, d: Optional[Tensor] = None) -> Tensor:
        """Importance per feature, (B, H); padded features (index >= d) are 0.

        :param X: (B, T, H) features, padded with zeros beyond d.
        :param y: (B, T) targets of all rows (class indices for classification).
        :param d: (B,) number of real features per table, or None if all H are real.
        """
        B, T, H = X.shape
        cells = self.cell_embeddings(X, y, d)  # (B, T, H, E)
        E = cells.shape[-1]
        tok = self.feature_token_index(H, X.device)  # (H, G)
        feats = cells[:, :, tok]  # (B, T, H, G, E)
        feats = self.norm(self.ungroup(feats.reshape(B, T, H, -1)))  # (B, T, H, E)

        # Attention pooling over rows, one learned query per feature: (B*H, T, E) -> (B*H, 1, E)
        rows = feats.permute(0, 2, 1, 3).reshape(B * H, T, E)
        query = self.pool_query.expand(B * H, 1, E).to(rows.dtype)
        pooled, _ = self.pooler(query, rows, rows, need_weights=False)
        importance = self.importance_head(pooled.view(B, H, E)).squeeze(-1)  # (B, H)

        if d is not None:
            importance = importance.masked_fill(torch.arange(H, device=X.device)[None] >= d[:, None], 0.0)
        return importance
