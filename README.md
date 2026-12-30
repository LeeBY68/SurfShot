# 🎬 Surface-Anchored Correspondence Injection for Video Reshooting

[Boying Li](https://leeby68.github.io/), [Cheng Zhang](https://chengzhag.github.io/), [Meng Wei](https://github.com/Meng-Wei), [Jianfei Cai](https://jianfei-cai.github.io/)

Monash University

[Paper](https://arxiv.org/abs/2612.18434) · [Project Page](https://leeby68.github.io/SurfShot/) · [Demo Video](https://www.youtube.com/watch?v=lrKsHTiK3wI)

[![SurfShot YouTube cover. Click to watch the demo.](https://i.ytimg.com/vi/lrKsHTiK3wI/maxresdefault.jpg)](https://www.youtube.com/watch?v=lrKsHTiK3wI)

## 📢 Updates

- **December 30, 2026.** The SurfShot Quick Demo code was released.
- **December 11, 2026.** SurfShot was submitted to arXiv.

## 🚀 TLDR

SurfShot (Our **[UCPE](https://chengzhag.github.io/publication/ucpe/) 2.0**) integrates camera and scene geometry into a unified positional encoding inside Transformers, together with surface-anchored noise injection, enabling camera-controlled video-to-video (V2V) reshooting and image-to-video (I2V) generation.

## 🛠️ Installation

Use Python 3.10 on Linux with a recent NVIDIA GPU and a driver that supports CUDA 12.4.

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip==26.1.2
python -m pip install -r requirements-torch.txt
python -m pip install -r requirements.txt
```

## ⚡ Quick Demo

### 📦 Prepare Assets

Run from the repository root. The demo reads local files and requires a precomputed cache for each example. Use authorized copies of the model weights and example files.

- Put [`surfshot-14b.ckpt`](https://huggingface.co/BoyingLi68/SurfShot-14B/resolve/213cc2393b7d3276ddc542068def553834dd7150/surfshot-14b.ckpt) and [`Wan2.1_VAE.pth`](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/resolve/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4/Wan2.1_VAE.pth) in `../assets/weights/`.
- Put each example's `manifest.json`, `sample.safetensors` cache, `trajectory.json`, `source.mp4`, `projection.mp4`, and `reference.mp4` in `../assets/samples/<sample>/`.

If you have the default sample archive, extract it next to the repository from the repository root.

```sh
tar -xf surfshot-quick-demo-v1-zoom47-4.tar -C ..
```

### 🎞️ Source Videos

From the repository root, run the following command to download the [official Vista4D evaluation archive](https://huggingface.co/datasets/Eyeline-Labs/Vista4D-Eval-Data/resolve/f084674c1acfc6b9316b1391b50472e76de32997/eval_data.tar) (1.45 GB) once and extract all eight source videos. This command requires only Python 3.10 or later.

```sh
python3.10 scripts/download_sources.py --assets ../assets
```

Videos are saved to `../assets/source-videos/<sample>/source.mp4`. If you already have the official archive, pass `--archive /path/to/eval_data.tar`. Use the prepared sample files above to run inference.

### ▶️ Run Inference

Run the default Mountain Hike example (`zoom47-4`).

```sh
bash scripts/demo.sh --assets ../assets
```

Use `--list` to see the eight examples. To run another example, pass its ID with `--sample` after putting its prepared files in place.

```sh
bash scripts/demo.sh --list
bash scripts/demo.sh --assets ../assets --sample zoom47-36
```

Each run writes `out/<sample>.mp4` and a matching JSON file.

## 🔧 Tools

To verify the model weights and default sample files without running inference, run this command.

```sh
bash scripts/demo.sh --assets ../assets --verify-only
```

## 💡 Acknowledgements

We thank the authors for releasing code for their awesome works: [UCPE](https://github.com/chengzhag/UCPE), [Wan2.1](https://github.com/Wan-Video/Wan2.1), [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio), [ReCamMaster](https://github.com/KlingAIResearch/ReCamMaster), [equilib](https://github.com/haruishi43/equilib), [Vista4D](https://github.com/Eyeline-Labs/Vista4D), and many other inspiring works in the community. See [NOTICE](NOTICE) for third-party notices.

## 📚 Citation

```bibtex
@article{li2026surface,
  title   = {Surface-Anchored Correspondence Injection for Video Reshooting},
  author  = {Li, Boying and Zhang, Cheng and Wei, Meng and Cai, Jianfei},
  journal = {arXiv preprint arXiv:2612.18434},
  year    = {2026}
}

@inproceedings{zhang2026unified,
  title     = {Unified Camera Positional Encoding for Controlled Video Generation},
  author    = {Cheng Zhang and Boying Li and Meng Wei and Yan-Pei Cao and Camilo Cruz Gambardella and Dinh Phung and Jianfei Cai},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year      = {2026},
  url       = {https://arxiv.org/abs/2512.07237}
}
```
