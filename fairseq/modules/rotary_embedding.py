import torch
from torch.amp import autocast


def rotate_half(x):
    # rotates interleaved pairs: (x1, x2) -> (-x2, x1)
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


@autocast("cuda", enabled=False)
def apply_rotary_emb(cos, sin, t):
    rot_dim = cos.shape[-1]
    assert rot_dim <= t.shape[-1] and cos.shape == sin.shape

    if rot_dim == t.shape[-1]:
        # Directly rotate the entire 't' without slicing/concatenating
        return (t * cos + rotate_half(t) * sin).type(t.dtype)
    else:
        # Partial rotation: slice off the piece we rotate, then recombine
        t_left, t_right = t[..., :rot_dim], t[..., rot_dim:]
        t_transformed = (t_left * cos) + (rotate_half(t_left) * sin)
        return torch.cat((t_transformed, t_right), dim=-1).type(t.dtype)


class RotaryEmbedding(torch.nn.Module):
    def __init__(self, dim, theta=10000, scaling_factor=1.0, max_seq_len=5120):
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.max_seq_len = max_seq_len
        self.scaling_factor = scaling_factor

        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))

        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.precompute_freqs(max_seq_len)

    def __repr__(self):
        return f"{self.__class__.__name__}(dim={self.dim}, theta={self.theta})"

    def precompute_freqs(self, max_seq_len):
        thetas = self.forward(max_seq_len, device=self.inv_freq.device)
        self.register_buffer("cached_cos", thetas.cos(), persistent=False)
        self.register_buffer("cached_sin", thetas.sin(), persistent=False)

    def rotate_queries_or_keys(self, t, seq_dim=-2, offset=0):
        seq_len = t.shape[seq_dim]

        if offset + seq_len > self.max_seq_len:
            self.max_seq_len = (offset + seq_len) * 2
            self.precompute_freqs(self.max_seq_len)

        cos, sin = (
            self.cached_cos[offset : (offset + seq_len)],
            self.cached_sin[offset : (offset + seq_len)],
        )
        return apply_rotary_emb(cos, sin, t)

    @autocast("cuda", enabled=False)
    def forward(self, seq_len, device):
        seq = (
            torch.arange(seq_len, device=device, dtype=torch.float32)
            / self.scaling_factor
        )
        thetas = torch.outer(seq, self.inv_freq.float())
        # each frequency is used by one interleaved pair
        return thetas.repeat_interleave(2, dim=-1)
