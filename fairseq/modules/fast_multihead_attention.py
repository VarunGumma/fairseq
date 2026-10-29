# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import json
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from fairseq.modules.multihead_attention import MultiheadAttention
from fairseq.modules.quant_noise import quant_noise
from fairseq.modules.rotary_embedding import RotaryEmbedding

# HACK: This attention variant is mainly for speedup.
# HACK: Attention weights are internalized and None is returned for them.
# HACK: Double check your requirements before using this variant.


class FastMultiheadAttention(MultiheadAttention):
    """Multi-head attention using torch's scaled_dot_product_attention.

    Supports grouped-query attention (``num_kv_heads < num_heads``), fused
    projections and rotary embeddings. Parameter names and shapes match
    :class:`MultiheadAttention`.
    """

    def __init__(
        self,
        embed_dim,
        num_heads,
        kdim=None,
        vdim=None,
        dropout=0.0,
        bias=True,
        add_bias_kv=False,
        add_zero_attn=False,
        self_attention=False,
        encoder_decoder_attention=False,
        dictionary=None,
        q_noise=0.0,
        qn_block_size=8,
        is_decoder=False,
        rope_args=None,
        fused_qkv=False,
        num_kv_heads=None,
    ):
        super().__init__(
            embed_dim,
            num_heads,
            kdim=kdim,
            vdim=vdim,
            dropout=dropout,
            bias=bias,
            add_bias_kv=add_bias_kv,
            add_zero_attn=add_zero_attn,
            self_attention=self_attention,
            encoder_decoder_attention=encoder_decoder_attention,
            dictionary=dictionary,
            q_noise=q_noise,
            qn_block_size=qn_block_size,
        )
        self.is_decoder = is_decoder
        self.fused_qkv = fused_qkv
        self.num_kv_heads = num_kv_heads or num_heads
        self.q_per_kv = self.num_heads // self.num_kv_heads
        self.kv_dim = self.num_kv_heads * self.head_dim

        self.rotary_pos_embed = None
        if rope_args is not None and self_attention:
            rope_args = json.loads(rope_args)
            # partial rotation works better than full rotation
            self.rotary_pos_embed = RotaryEmbedding(
                dim=self.head_dim // 2,
                theta=rope_args.get("theta", 10000),
                scaling_factor=rope_args.get("scaling_factor", 1.0),
            )

        def linear(in_dim, out_dim):
            return quant_noise(
                nn.Linear(in_dim, out_dim, bias=bias), q_noise, qn_block_size
            )

        if fused_qkv:
            if self_attention:
                # all of W_q, W_k, W_v are fused into one weight
                del self.q_proj, self.k_proj, self.v_proj
                self.qkv_proj = linear(embed_dim, embed_dim + 2 * self.kv_dim)
            elif encoder_decoder_attention:
                # q is from the decoder and kv from the encoder: only W_k, W_v are fused
                del self.k_proj, self.v_proj
                self.kv_proj = linear(self.kdim, 2 * self.kv_dim)
            else:
                raise NotImplementedError(
                    "Fused qkv is only supported for self-attention or encoder-decoder attention."
                )
        elif self.kv_dim != embed_dim:
            self.k_proj = linear(self.kdim, self.kv_dim)
            self.v_proj = linear(self.vdim, self.kv_dim)

        self.reset_parameters()

    def reset_parameters(self):
        # Empirically observed the convergence to be much better with
        # the scaled initialization
        gain = 1 / math.sqrt(2) if self.qkv_same_dim else 1.0
        if hasattr(self, "qkv_proj"):
            nn.init.xavier_uniform_(self.qkv_proj.weight, gain=gain)
        elif hasattr(self, "kv_proj"):
            nn.init.xavier_uniform_(self.kv_proj.weight, gain=gain)
        else:
            nn.init.xavier_uniform_(self.k_proj.weight, gain=gain)
            nn.init.xavier_uniform_(self.v_proj.weight, gain=gain)
            nn.init.xavier_uniform_(self.q_proj.weight, gain=gain)

        nn.init.xavier_uniform_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.constant_(self.out_proj.bias, 0.0)
        if self.bias_k is not None:
            nn.init.xavier_normal_(self.bias_k)
        if self.bias_v is not None:
            nn.init.xavier_normal_(self.bias_v)

    def forward(
        self,
        query: Tensor,
        key: Optional[Tensor],
        value: Optional[Tensor],
        key_padding_mask: Optional[Tensor] = None,
        incremental_state: Optional[Dict[str, Dict[str, Optional[Tensor]]]] = None,
        need_weights: bool = False,
        static_kv: bool = False,
        attn_mask: Optional[Tensor] = None,
        before_softmax: bool = False,
        need_head_weights: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Input shape: Time x Batch x Channel

        Args:
            key_padding_mask (BoolTensor, optional): `(batch, src_len)`,
                padding elements are indicated by 1s.
            attn_mask (FloatTensor, optional): additive mask of shape
                `(tgt_len, src_len)` or `(batch * heads, tgt_len, src_len)`.
        """
        tgt_len, bsz, embed_dim = query.size()

        saved_state = None
        if incremental_state is not None:
            saved_state = self._get_input_buffer(incremental_state)
            if "prev_key" in saved_state and static_kv:
                # previous time steps are cached - no need to recompute
                # key and value if they are static
                assert self.encoder_decoder_attention and not self.self_attention
                key = value = None

        if self.self_attention:
            if self.fused_qkv:
                q, k, v = self.qkv_proj(query).split(
                    [embed_dim, self.kv_dim, self.kv_dim], dim=-1
                )
            else:
                q, k, v = self.q_proj(query), self.k_proj(query), self.v_proj(query)
        else:
            q = self.q_proj(query)
            if key is None:
                k = v = None
            elif self.fused_qkv:
                k, v = self.kv_proj(key).chunk(2, dim=-1)
            else:
                k, v = self.k_proj(key), self.v_proj(key)

        if self.bias_k is not None:
            assert k is not None and v is not None
            k, v, key_padding_mask, attn_mask = self._add_bias(
                k, v, key_padding_mask, attn_mask, k.size(1)
            )

        # T x B x C -> B x H x T x D
        q = q.view(tgt_len, bsz, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        if k is not None and v is not None:
            k = k.view(k.size(0), k.size(1), self.num_kv_heads, -1).permute(1, 2, 0, 3)
            v = v.view(v.size(0), v.size(1), self.num_kv_heads, -1).permute(1, 2, 0, 3)

        if self.rotary_pos_embed is not None:
            # rotate new keys before caching them, so the cache is rotated only once
            assert k is not None
            offset = 0
            if saved_state is not None and "prev_key" in saved_state:
                offset = saved_state["prev_key"].size(2)
            q = self.rotary_pos_embed.rotate_queries_or_keys(q, offset=offset)
            k = self.rotary_pos_embed.rotate_queries_or_keys(k, offset=offset)

        if saved_state is not None:
            # saved states are stored with shape (bsz, num_kv_heads, seq_len, head_dim)
            if "prev_key" in saved_state:
                if static_kv:
                    k, v = saved_state["prev_key"], saved_state["prev_value"]
                else:
                    k = torch.cat([saved_state["prev_key"], k], dim=2)
                    v = torch.cat([saved_state["prev_value"], v], dim=2)
            assert k is not None and v is not None
            key_padding_mask = MultiheadAttention._append_prev_key_padding_mask(
                key_padding_mask=key_padding_mask,
                prev_key_padding_mask=saved_state.get("prev_key_padding_mask", None),
                batch_size=k.size(0),
                src_len=k.size(2),
                static_kv=static_kv,
            )
            saved_state["prev_key"] = k
            saved_state["prev_value"] = v
            saved_state["prev_key_padding_mask"] = key_padding_mask
            self._set_input_buffer(incremental_state, saved_state)
        assert k is not None and v is not None

        if self.add_zero_attn:
            k, v, key_padding_mask, attn_mask = self._append_zero_attn(
                k, v, key_padding_mask, attn_mask
            )

        if self.q_per_kv > 1:
            # the kv cache stays small; heads are only expanded for the kernel
            k = k.repeat_interleave(self.q_per_kv, dim=1)
            v = v.repeat_interleave(self.q_per_kv, dim=1)

        dropout_p = self.dropout_module.p
        if not (self.training or self.dropout_module.apply_during_inference):
            dropout_p = 0.0

        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=self._sdpa_mask(attn_mask, key_padding_mask, bsz, q.dtype),
            dropout_p=dropout_p,
        )

        # B x H x T x D -> T x B x C
        attn = attn.permute(2, 0, 1, 3).reshape(tgt_len, bsz, embed_dim)
        return self.out_proj(attn), None

    def _sdpa_mask(
        self,
        attn_mask: Optional[Tensor],
        key_padding_mask: Optional[Tensor],
        bsz: int,
        dtype: torch.dtype,
    ) -> Optional[Tensor]:
        """One SDPA mask that broadcasts to (bsz, heads, tgt_len, src_len), without
        materializing a (bsz * heads, tgt_len, src_len) copy of the padding mask."""
        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.view(bsz, 1, 1, -1).to(torch.bool)
            if attn_mask is None:
                return ~key_padding_mask  # True = attend
        if attn_mask is None:
            return None
        attn_mask = attn_mask.to(dtype)
        if attn_mask.dim() == 3:
            attn_mask = attn_mask.view(bsz, self.num_heads, *attn_mask.shape[1:])
        if key_padding_mask is not None:
            # finite (not -inf) so rows that only see padding do not become NaN
            attn_mask = torch.where(
                key_padding_mask, torch.finfo(dtype).min, attn_mask
            )
        return attn_mask

