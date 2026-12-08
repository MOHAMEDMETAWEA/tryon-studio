# T4 size measurement, 8 Dec 2026

One render on a free Colab Tesla T4 (15360 MiB), pair `t-shirt`, 30 steps, guidance 1.5,
seed 42, after `scripts/colab_build.sh` (BUILD OK: 425 s on a fresh runtime).

Verbatim from `scripts/render_size.py`:

    MEASURED {"pair": "t-shirt", "width": 768, "height": 1024, "steps": 30, "guidance": 1.5, "gpu": "Tesla T4, 15360 MiB", "seconds": 420.9, "peak_mib": 10908.0, "peak_method": "torch.cuda.max_memory_allocated after reset_peak_memory_stats", "output_size": [576, 768], "output": "/content/tryon-colab/big/t-shirt_768x1024_s30_g1.5.png"}

**768x1024 was the input, not the output.** The image that came out is 576x768
(`docs/t4-tshirt-768x1024-input-20261208.png`). The engine has no output-size setting:
`TryOnPipeline` builds `ResizePad((w, h))` from `tryon_model.input_shape` and unpads
the result back (upstream `src/fashn_vton/pipeline.py`, lines 88-90 and 291-333), and
our wrapper `engines/fashn.py` passes no size. So the ceiling on a T4 with this model is
576x768, and no higher-resolution render was attempted.

Official numbers for planning: **421 s per image, 10.9 GB peak VRAM of 15.3 GB, T4,
576x768 output.** A fresh runtime adds ~7 min of build (425 s).

Run notes: the first runtime came up as CPU and had to be switched to T4 in
Runtime > Change runtime type; the first render attempt failed because the notebook
said `tee` and the pair is `t-shirt` (fixed in 928bd9f).
