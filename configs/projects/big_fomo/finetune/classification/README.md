# Classification — attentive probing over frozen encoders

## Layout

```
primus/<size>.yaml                       shared Primus probe recipe per size
<regime>/<arch>/<size>/<task>.yaml       one config per task
```

| Regime | Split | Tasks |
|---|---|---|
| `30_20_50/` | 30 % train, 20 % val, 50 % test | cls010, cls011, cls015, cls029, cls039, cls056, cls090 |
| `ood/` | train on the source's `split_70_30`, test on the full target | cls012, cls091, cls092, cls102, cls103, cls104 |

`<arch>` is `primus` or `resenc`, `<size>` is `b`, `l`, `h` or `g`.

## Running one

`checkpoint_run_id` is not set in the configs; pass the pretrained checkpoint on the command line:

```bash
python -m asparagus.pipeline.run.attentive_probe \
  --config-name=projects/big_fomo/finetune/classification/30_20_50/primus/h/cls039 \
  checkpoint_run_id=<id> data.fold=0
```

Results are reported as the mean over folds 0–4.

## Protocols

**Primus.** LR 1.5e-3, dropout 0.5, betas [0.9, 0.98], weight decay 0.05, warmup 0.1, `start_lr`
3e-4, `final_lr` 3e-6, spatial augmentation. Features are averaged over four encoder blocks
(1-based):

| Size | Encoder blocks | `training.probing.layers` |
|---|---|---|
| B | 12 | `[8, 9, 10, 11]` |
| L | 24 | `[16, 17, 18, 19]` |
| H | 32 | `[21, 22, 23, 24]` |
| G | 32 | `[21, 22, 23, 24]` |

**ResEnc.** The `default_attentive_probe` defaults: LR 5e-4, dropout 0, betas [0.9, 0.999], last
encoder stage, no augmentation. ResEnc has no transformer blocks, so `layers` does not apply.

Both protocols use 50 epochs, batch 4, `gradient_clip_val` 1.0, target size 160³, and a frozen
encoder under a gated-attention MIL pooler.

ResEnc L/H/G on the four-sequence tasks (cls039, cls090, cls091, cls092) use `batch_size: 2` with
`accumulate_grad_batches: 2` to fit in 40 GB of GPU memory; the effective batch size is still 4.
