# There and Back Again: Higher-Order Bidirectional Consistency for Few-Step Flow Matching

[Krishna Srikar Durbha](https://krishnasrikard.github.io/)\*, [Shashank Gupta](https://shngt.github.io/)\*, [Alan C. Bovik](https://www.colorado.edu/ecee/al-bovik)

[arXiv](https://arxiv.org/abs/2612.18933) | [Project page](https://krishnasrikard.github.io/research/there-and-back-again/) | [Checkpoints](https://utexas.box.com/s/8ygt4ky6xdvvq09nh06773mkbmxpqcr6)

<p align="center"><img src="assets/method.png" alt="MeanFlow, BiFM and JBiFM" width="850"></p>

PyTorch code of MeanFlow, BiFM and JBiFM for the 2D toy targets, SiT on ImageNet 256×256, SD3-Medium distillation, and editing with RF-Inversion.

## Installation

```bash
conda create -n jbifm python=3.11
conda activate jbifm
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Run every command from the root of the repository.

## Checkpoints

Download the weights from [Box](https://utexas.box.com/s/8ygt4ky6xdvvq09nh06773mkbmxpqcr6) into `checkpoints/`, and [SD3-Medium](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers) into `checkpoints/pretrained_models/`.

```text
checkpoints/imagenet/sit-{xl,l,b}/{mf,bifm,jbifm}_0400320.pt
checkpoints/sd3/p{0.5,0.75,1}/{mf,bifm,jbifm}_0032000.pt
```

## 2D Toy

```bash
python scripts/run_train.py --fname configs/train/toy/toy.yaml
python analysis/toy.py figures
```

## ImageNet 256×256

We use the SD-VAE latents of ImageNet from [iREPA](https://huggingface.co/REPA-E/iREPA-collections). They can also be made with `utils/data/dataset_tools.py` and `utils/data/pack_to_hf.py`.

```bash
# Training
accelerate launch --multi_gpu --num_processes 8 scripts/run_train.py --fname configs/train/imagenet/jbifm-sit-xl.yaml

# Generation and reconstruction
torchrun --nproc_per_node=8 scripts/run_test.py --fname configs/eval/imagenet/sit-xl.yaml
torchrun --nproc_per_node=8 scripts/run_inversion_test.py --fname configs/eval/imagenet/sit-xl.yaml
```

## SD3-Medium

The scripts in `utils/data/` download Recap-DataComp-1M and extract the SD3 features of Recap-DataComp, COCO, PIE-Bench and LSUN.

```bash
# Training
accelerate launch --num_processes 1 scripts/run_train.py --fname configs/train/sd3/jbifm-p0.75.yaml

# Text-to-image on COCO-5K
torchrun --nproc_per_node=2 scripts/run_test.py --fname configs/eval/sd3/coco-512px.yaml

# Editing on PIE-Bench
python engines/editing/piebench_editing.py samples/piebench jbifm_p1,bifm_p1,mf_p1 rf:8:0.0:0.5:0.25 all datasets 4 0

# Stroke-to-image on LSUN
python engines/editing/stroke_students.py jbifm_p1 8 samples/sd3/stroke_to_image/jbifm_p1-8
python engines/editing/stroke_sd3_medium.py samples/sd3/stroke_to_image/sd3_medium
python analysis/stroke_to_image_metrics.py samples/sd3/stroke_to_image/jbifm_p1-8
```

## Acknowledgments

The code builds on [MeanFlow](https://github.com/zhuyu-cs/MeanFlow), [SiT](https://github.com/willisma/SiT), [REPA](https://github.com/sihyun-yu/REPA), [EDM2](https://github.com/NVlabs/edm2), [Flash Diffusion](https://huggingface.co/jasperai/flash-sd3), [RF-Inversion](https://github.com/LituRout/RF-Inversion), [PnPInversion](https://github.com/cure-lab/PnPInversion) and the [ADM evaluation suite](https://github.com/lavinal712/ADM-evaluation-suite-pytorch). We thank the Texas Advanced Computing Center (TACC) at The University of Texas at Austin for providing HPC resources.

## Citation

```bibtex
@article{durbha2026there,
  title   = {There and Back Again: Higher-Order Bidirectional Consistency for Few-Step Flow Matching},
  author  = {Durbha, Krishna Srikar and Gupta, Shashank and Bovik, Alan C.},
  journal = {arXiv preprint arXiv:2612.18933},
  year    = {2026}
}
```
