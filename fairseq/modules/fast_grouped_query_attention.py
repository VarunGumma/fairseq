# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from fairseq.modules.fast_multihead_attention import FastMultiheadAttention


class FastGroupedQueryAttention(FastMultiheadAttention):
    """Fast Grouped Query Attention: `num_kv_heads` key/value heads are shared by
    groups of query heads. The kv cache holds only `num_kv_heads` heads."""

    def __init__(self, embed_dim, num_heads, num_kv_heads, **kwargs):
        super().__init__(embed_dim, num_heads, num_kv_heads=num_kv_heads, **kwargs)
