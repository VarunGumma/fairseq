# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import importlib.util
import unittest

import torch

from fairseq.criterions.cut_cross_entropy import CutCrossEntropyCriterion
from fairseq.criterions.label_smoothed_cross_entropy import (
    LabelSmoothedCrossEntropyCriterion,
)
from fairseq.models.transformer import TransformerModel
from fairseq.tasks.translation import TranslationTask
from tests.test_sequence_generator import get_dummy_task_and_parser


@unittest.skipIf(
    importlib.util.find_spec("cut_cross_entropy") is None, "needs cut-cross-entropy"
)
class TestCutCrossEntropy(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        task, parser = get_dummy_task_and_parser()
        TransformerModel.add_args(parser)
        args = parser.parse_args([])
        args.encoder_layers = args.decoder_layers = 1
        self.task = task
        self.model = TransformerModel.build_model(args, task).eval()  # no dropout
        d = task.target_dictionary
        tokens = torch.randint(d.nspecial, len(d), (3, 6))
        tokens[1, 4:] = d.pad()  # right padded target
        prev = torch.roll(tokens, 1, dims=1)
        prev[:, 0] = d.eos()
        self.sample = {
            "net_input": {
                "src_tokens": torch.randint(d.nspecial, len(d), (3, 5)),
                "src_lengths": torch.full((3,), 5),
                "prev_output_tokens": prev,
            },
            "target": tokens,
            "ntokens": int(tokens.ne(d.pad()).sum()),
        }

    def _loss_and_grads(self, criterion):
        self.model.zero_grad()
        loss, _, log = criterion(self.model, self.sample)
        loss.backward()
        grads = [p.grad.clone() for p in self.model.parameters() if p.grad is not None]
        return log, grads

    def test_matches_label_smoothed_cross_entropy(self):
        for eps in (0.0, 0.1):
            for kwargs in ({}, {"ignore_prefix_size": 1}, {"length_normalize_loss": True}):
                ref = LabelSmoothedCrossEntropyCriterion(self.task, False, eps, **kwargs)
                cce = CutCrossEntropyCriterion(self.task, False, eps, **kwargs)
                log_ref, g_ref = self._loss_and_grads(ref)
                log_cce, g_cce = self._loss_and_grads(cce)
                for key in ("loss", "nll_loss"):
                    self.assertAlmostEqual(log_ref[key].item(), log_cce[key].item(), places=3)
                for a, b in zip(g_ref, g_cce):
                    self.assertLess((a - b).abs().max().item(), 1e-4)


if __name__ == "__main__":
    unittest.main()
