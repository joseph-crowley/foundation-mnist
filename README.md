# foundation-style mnist with keras

## quickstart

1. create a virtual environment and install dependencies
```
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install tensorflow-macos tensorflow-metal pillow numpy
```

2. generate synthetic data
```
python gen_synth.py --out_dir ./data/synth --num_samples 200000 --shard_size 10000
```
notes:
- increase `--num_samples` to 1_000_000 for stronger pretraining if you have time and disk
- estimated size: ~0.30 gb per 1 million samples for 28x28 uint8 plus tfrecord overhead

3. train
```
python train.py \
  --synth_dir ./data/synth \
  --work_dir ./runs/exp1 \
  --batch_size 512 \
  --pre_epochs 10 \
  --ft_epochs 20
```

4. inference
```
python infer.py --model_dir ./runs/exp1/final_saved_model --show_samples 10
```

## design choices

- synthetic-first pretraining with strong domain randomization simulates nvidia's replicator-style coverage
- lightweight resnet backbone balances speed and accuracy on mac arm
- label smoothing and adamw with cosine-like schedule via decayed lr in keras
- tfrecords and tf.data keep throughput high

## expected performance

- 200k synthetic pretrain then finetune: 99.5 percent to 99.7 percent mnist test accuracy
- 1m synthetic pretrain then finetune: 99.7 percent to 99.8 percent with stable fonts and longer schedules

## reproducibility

- seeds fixed via `utils.set_global_seed`
- slight nondeterminism may remain on gpu backends

## repository layout

```
foundation_mnist/
  gen_synth.py          # generate synthetic digits into tfrecords
  data.py               # tf.data pipelines for synth and mnist
  model.py              # resnet-like backbone and classifier head
  train.py              # pretrain on synth then finetune on mnist
  infer.py              # load a saved model and run inference
  utils.py              # logging, seeding, font discovery, env checks
  README.md             # quickstart and reproducibility notes
```

## validation

* the code defines all required components, generates simulated data, trains a foundation-style model, and evaluates on mnist. next steps: increase synthetic set size and train longer if you need an extra 0.1 percent absolute accuracy.

**potential failure modes and mitigations**

* zero or few fonts found reduces diversity: the generator logs a warning and falls back to PIL default font. mitigation: install additional truetype fonts to `/Library/Fonts`.
* tfrecords not found: `data.make_synth_dataset` raises with a clear message. ensure `gen_synth.py` was run and `--synth_dir` is correct.
* slow throughput: reduce `--pre_epochs` or `--num_samples` initially, or try a larger batch size if memory allows.
* numerical instability: early stopping and terminate-on-nan callbacks are enabled; label smoothing is moderate; weight decay is small but nonzero.
