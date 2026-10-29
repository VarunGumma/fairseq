# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

import torch

from fairseq.criterions import register_criterion
from fairseq.criterions.cross_entropy import length_normalize
from fairseq.criterions.label_smoothed_cross_entropy import (
    LabelSmoothedCrossEntropyCriterion,
    LabelSmoothedCrossEntropyCriterionConfig,
)


@dataclass
class CutCrossEntropyCriterionConfig(LabelSmoothedCrossEntropyCriterionConfig):
    pass


@register_criterion("cut_cross_entropy", dataclass=CutCrossEntropyCriterionConfig)
class CutCrossEntropyCriterion(LabelSmoothedCrossEntropyCriterion):
    """(Label smoothed) cross entropy computed with Cut Cross-Entropy
    (Wijmans et al., 2025, https://arxiv.org/abs/2411.09009): the loss is computed
    from the decoder features and the output projection, without materializing
    the (tokens x vocab) logits. Same loss as label_smoothed_cross_entropy (or
    cross_entropy with --label-smoothing 0).

    Requires `pip install cut-cross-entropy`; the fast kernel needs an Ampere or
    newer GPU, elsewhere a torch.compile implementation is used.
    """

    def __init__(
        self,
        task,
        sentence_avg,
        label_smoothing,
        ignore_prefix_size=0,
        report_accuracy=False,
        length_normalize_loss=False,
    ):
        super().__init__(
            task,
            sentence_avg,
            label_smoothing,
            ignore_prefix_size=ignore_prefix_size,
            report_accuracy=report_accuracy,
            length_normalize_loss=length_normalize_loss,
        )
        if report_accuracy:
            raise ValueError("--report-accuracy needs the full logits, which cut_cross_entropy never computes")
        try:
            from cut_cross_entropy import linear_cross_entropy
        except ImportError:
            raise ImportError("cut_cross_entropy requires: pip install cut-cross-entropy")
        self.linear_cross_entropy = linear_cross_entropy

    def forward(self, model, sample, reduce=True):
        features, extra = model(**sample["net_input"], features_only=True)
        loss, nll_loss = self.compute_loss(model, (features, extra), sample, reduce=reduce)
        sample_size = (
            sample["target"].size(0) if self.sentence_avg else sample["ntokens"]
        )
        logging_output = {
            "loss": loss.data,
            "nll_loss": nll_loss.data,
            "ntokens": sample["ntokens"],
            "nsentences": sample["target"].size(0),
            "sample_size": sample_size,
        }
        return loss, sample_size, logging_output

    def compute_loss(self, model, net_output, sample, reduce=True):
        features = net_output[0]
        decoder = model.decoder
        proj = getattr(decoder, "output_projection", None)
        if getattr(decoder, "adaptive_softmax", None) is not None or proj is None:
            raise ValueError("cut_cross_entropy needs a decoder with an output_projection")
        assert proj.bias is None, "output projections with a bias are not supported"
        weight = proj.weight  # (vocab, dim)

        target = model.get_targets(sample, net_output)
        if self.ignore_prefix_size > 0:
            features = features[:, self.ignore_prefix_size :, :]
            target = target[:, self.ignore_prefix_size :]
        e = features.reshape(-1, features.size(-1))
        t = target.reshape(-1)
        pad_mask = t.eq(self.padding_idx)

        nll_loss = self.linear_cross_entropy(
            e,
            weight,
            t,
            ignore_index=self.padding_idx,
            reduction="none",
            impl="cce" if e.is_cuda else "torch_compile",
        ).float()
        nll_loss = nll_loss.masked_fill(pad_mask, 0.0)

        loss = nll_loss
        if self.eps > 0:
            # smoothing term -sum_v log p_v = V * lse - sum_v z_v, where
            # lse = nll + z_target (exact, and differentiable through the kernel)
            z_target = (e.float() * weight[t].float()).sum(-1)
            z_sum = e.float() @ weight.float().sum(0)
            smooth_loss = weight.size(0) * (nll_loss + z_target) - z_sum
            smooth_loss = smooth_loss.masked_fill(pad_mask, 0.0)
            eps_i = self.eps / (weight.size(0) - 1)
            loss = (1.0 - self.eps - eps_i) * nll_loss + eps_i * smooth_loss

        if self.length_normalize_loss:
            target = target.reshape(sample["target"].size(0), -1)
            loss = length_normalize(loss, target, self.padding_idx, reduce)
            nll_loss = length_normalize(nll_loss, target, self.padding_idx, reduce)
        elif reduce:
            loss, nll_loss = loss.sum(), nll_loss.sum()
        return loss, nll_loss
