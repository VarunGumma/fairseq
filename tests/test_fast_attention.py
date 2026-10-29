# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from fairseq.modules import (
    FastGroupedQueryAttention,
    FastMultiheadAttention,
    MultiheadAttention,
)

T, B, E, H = 7, 3, 32, 4


def _inputs():
    torch.manual_seed(0)
    x = torch.randn(T, B, E)
    key_padding_mask = torch.zeros(B, T, dtype=torch.bool)
    key_padding_mask[1, :2] = True  # left padding
    causal = torch.triu(torch.full((T, T), float("-inf")), 1)
    return x, key_padding_mask, causal


def _decode(attn, x):
    """Feed one position at a time through the incremental-state path."""
    state, out = {}, []
    for t in range(x.size(0)):
        xt = x[t : t + 1]
        out.append(attn(xt, xt, xt, incremental_state=state)[0])
    return torch.cat(out)


class TestFastAttention(unittest.TestCase):
    def assertClose(self, a, b):
        self.assertLess((a - b).abs().max().item(), 1e-5)

    def test_matches_fairseq_attention(self):
        x, kpm, causal = _inputs()
        ref = MultiheadAttention(E, H, self_attention=True).eval()
        fast = FastMultiheadAttention(E, H, self_attention=True).eval()
        fast.load_state_dict(ref.state_dict())
        valid = ~kpm.t()  # padded query positions are don't-care
        for mask in (None, causal):
            y_ref = ref(x, x, x, key_padding_mask=kpm, attn_mask=mask)[0]
            y_fast = fast(x, x, x, key_padding_mask=kpm, attn_mask=mask)[0]
            self.assertClose(y_ref[valid], y_fast[valid])

    def test_incremental_decoding_matches_full_forward(self):
        x, _, causal = _inputs()
        for rope in (None, '{"theta": 10000}'):
            for cls, kw in ((FastMultiheadAttention, {}), (FastGroupedQueryAttention, {"num_kv_heads": 2})):
                attn = cls(E, H, self_attention=True, rope_args=rope, **kw).eval()
                with torch.no_grad():
                    full = attn(x, x, x, attn_mask=causal)[0]
                    self.assertClose(full, _decode(attn, x))

    def test_gqa_matches_mha_with_shared_kv_heads(self):
        x, kpm, causal = _inputs()
        gqa = FastGroupedQueryAttention(E, H, 2, self_attention=True).eval()
        mha = FastMultiheadAttention(E, H, self_attention=True).eval()
        state = gqa.state_dict()
        head_dim = E // H
        for name in ("k_proj", "v_proj"):  # each kv head serves H // 2 query heads
            for p in ("weight", "bias"):
                t = state[f"{name}.{p}"].view(2, head_dim, -1)
                state[f"{name}.{p}"] = t.repeat_interleave(H // 2, dim=0).reshape(E, -1).squeeze(-1)
        mha.load_state_dict(state)
        with torch.no_grad():
            self.assertClose(
                gqa(x, x, x, key_padding_mask=kpm, attn_mask=causal)[0],
                mha(x, x, x, key_padding_mask=kpm, attn_mask=causal)[0],
            )
            # the kv cache holds only the kv heads
            state = {}
            gqa(x[:1], x[:1], x[:1], incremental_state=state)
            (buffer,) = state.values()
            self.assertEqual(buffer["prev_key"].size(1), 2)


if __name__ == "__main__":
    unittest.main()
