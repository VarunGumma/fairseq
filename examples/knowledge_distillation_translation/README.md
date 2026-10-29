## Knowledge Distillation Translation

This README contains instructions for distilling a seq2seq model (especially transformers).

Here is a bash script that distills the knowledge of a large transformer model into a smaller transformer-base model.
The student can use any of the features of this fork (e.g. factorized embeddings) and must share the vocabularies with the teacher.

The KD loss is the forward KL divergence between the teacher's and the student's token distributions (word-level KD).
`lambda` in `--kd-args` weighs it against the student's NLL loss: `loss = lambda * KD + (1 - lambda) * NLL`, with `lambda` in (0, 1].
The teacher runs in fp16 when training with `--fp16`.

The KD implementation has been sourced from [here](https://github.com/LeslieOverfitting/selective_distillation) and is based on the following: [paper](https://arxiv.org/abs/2105.12967)

```
fairseq-train $bin_dir \
--max-source-positions 210 --max-target-positions 210 --max-update 1000000 --max-tokens 8192 \
--arch transformer --activation-fn gelu --dropout 0.2 \
--task seq2seq_lm_distillation --teacher-checkpoint-path $teacher_checkpoint_path \
--criterion lm_distillation_loss --kd-args '{"lambda": 0.5}' \
--source-lang SRC --target-lang TGT \
--lr-scheduler inverse_sqrt --optimizer adam --adam-betas "(0.9, 0.98)" --clip-norm 1.0 --warmup-init-lr 1e-07 --lr 0.0005 --warmup-updates 4000 \
--save-dir $student_save_dir --save-interval 1 --keep-last-epochs 1 --patience 5 \
--skip-invalid-size-inputs-valid-test \
--fp16 \
--update-freq 8 \
--distributed-world-size 1
```
