<h1 align="center">
  <img src="images/surfshot-brand.png" width="48" align="middle" alt=""> SurfShot: Surface-Anchored Correspondence Injection for Video Reshooting
</h1>

<p align="center">
  <a href="https://leeby68.github.io/">Boying Li</a> ·
  <a href="https://chengzhag.github.io/">Cheng Zhang</a> ·
  <a href="https://github.com/Meng-Wei">Meng Wei</a> ·
  <a href="https://jianfei-cai.github.io/">Jianfei Cai</a><br>
  <em>Monash University</em>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.18434">Paper</a> ·
  <a href="https://leeby68.github.io/SurfShot/">Project Page</a> ·
  <a href="https://www.youtube.com/watch?v=lrKsHTiK3wI">Demo Video</a>
</p>

<p align="center">
  <a href="https://www.youtube.com/watch?v=lrKsHTiK3wI">
    <img src="https://i.ytimg.com/vi/lrKsHTiK3wI/maxresdefault.jpg" width="800" alt="SurfShot YouTube cover. Click to watch the demo.">
  </a>
</p>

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

Run these commands from the repository root to download both model weights into `../assets/weights/`.

```sh
python -m pip install huggingface_hub
hf download BoyingLi68/SurfShot-14B surfshot-14b.ckpt \
  --revision 213cc2393b7d3276ddc542068def553834dd7150 \
  --local-dir ../assets/weights
hf download Wan-AI/Wan2.1-T2V-14B Wan2.1_VAE.pth \
  --revision a064a6c71f5be440641209c07bf2a5ce7a2ff5e4 \
  --local-dir ../assets/weights
```

If the SurfShot model repository requires authentication, run `hf auth login` with an account that has access before downloading.

The demo requires a prepared cache for each example. Put its `manifest.json`, `sample.safetensors`, `trajectory.json`, `source.mp4`, `projection.mp4`, and `reference.mp4` in `../assets/samples/<sample>/`.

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
