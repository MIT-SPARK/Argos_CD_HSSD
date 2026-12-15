# Argos-CD-HSSD generation

This repository generates **Argos-CD-HSSD**, the synthetic HSSD part of the Argos-CD scene change
detection benchmark from **Argos: Adapt Rich Geometric Priors for Generalizable Online
Scene-Change-Detection** ([project page](https://www.multyxu.com/argos/),
[arXiv:2610.10181](https://arxiv.org/abs/2610.10181), [code](https://github.com/MIT-SPARK/Argos)).
The released dataset is on [Hugging Face](https://huggingface.co/datasets/MultyXu/Argos-CD); use
this code to regenerate it or to build variants.

It is a fork of the [HSSD repository](https://github.com/3dlg-hcvc/hssd): our code is in
`scripts/change_detection/`, and the original HSSD README follows [below](#hssd-habitat-synthetic-scene-dataset).

For every HSSD scene, the pipeline:

1. samples 3 object subsets ("states") of the scene, removing objects together with everything
   resting on them, and keeping doors and stairs;
2. plans a camera trajectory per state that sees every object (set cover over rendered
   visibility, then a shortest route), and matches frames across trajectories;
3. renders each state along its trajectory, with change masks for every pair of states
   (objects present in one state but not the other).

## Setup

```bash
git clone --recursive https://github.com/MIT-SPARK/Argos_CD_HSSD.git
cd Argos_CD_HSSD

conda create -n hssd python=3.9 -y && conda activate hssd
# habitat-sim 0.3.0 (we built it from source at tag v0.3.0; the conda package should also work)
conda install habitat-sim=0.3.0 -c conda-forge -c aihabitat
pip install -e habitat-lab/habitat-lab   # submodule, v0.3.0
# The conda habitat-sim 0.3.0 package needs numpy < 1.24 (otherwise habitat fails to import).
# The release was generated with habitat-sim built from source, numpy 1.26.4 and ortools 9.15;
# trajectories reproduce exactly with those versions.
pip install "numpy<1.24" ortools elkai numpy-quaternion scipy pyyaml imageio imageio-ffmpeg matplotlib tqdm pytest
```

Download HSSD (accept its terms on Hugging Face first) into `data/scene_datasets/hssd-hab`:

```bash
hf download hssd/hssd-hab --repo-type dataset --local-dir data/scene_datasets/hssd-hab
```

(`git clone` of the same repository also works but keeps a second copy of the files in `.git/lfs`.)

## Generate the dataset

Run from `scripts/change_detection/`. `--split` takes `train` or `val` from
`configs/scene_cd_splits.yaml` (143 and 25 scenes; `val` is written as `test`). Each step also takes
`--scene-id <id>`; trajectory generation and rendering run `--jobs N` scenes in parallel and
skip scenes that are already done.

```bash
cd scripts/change_detection

# 1. Sample 3 states per scene (builds the object bounding-box cache on first use)
python sample_scene_states.py --split train
python sample_scene_states.py --split val

# 2. One coverage trajectory per state, plus cross-trajectory frame matches
python generate_trajectories.py --split train --jobs 4
python generate_trajectories.py --split val --jobs 4

# 3. Render RGB and change masks into data/HSSD_CD/{train,test}
python render_all_hssd_states.py --split train --jobs 3
python render_all_hssd_states.py --split val --jobs 3

# 4. (Optional) one tar per scene, as uploaded to Hugging Face
python tar_hssd_cd.py --splits train test --verify
```

All parameters are in `configs/hssd_cd_default.yaml` and the scripts' defaults, which are the
values used for the release; a partial YAML passed with `--config` overrides individual keys.
We checked that sampling and trajectory generation reproduce the released files exactly. One
training scene (`108736611_177263226`) failed to render in our run, so the release has 142
training scenes.

Intermediate files go to `data/scene_datasets/hssd-hab/`: generated states in `scenes-cd/`, and
per-scene metadata (object lists, coverage plans, trajectories, frame matches) in
`scenes-cd-meta/<scene_id>/`. Each output scene folder looks like:

```
data/HSSD_CD/train/<scene_id>/
    scene{0,1,2}.mp4, scene{0,1,2}_frames/scene{i}_%04d.jpg      RGB, 512x512, 30 fps
    change_mask_scene{i}_to_scene{j}.mp4 (+ _frames/)             mask aligned to state j
    change_mask_scene{i}_to_scene{j}_overlay.mp4                  for viewing only
    manifest.json
```

In the Argos repository (and the Hugging Face release), `data/HSSD_CD/{train,test}/` becomes
`Data/Argos_CD/hssd/{train,test}/`, and the frame matches in
`data/scene_datasets/hssd-hab/scenes-cd-meta/` become `Data/Argos_CD/hssd/scenes-cd-meta/`.

`notebook_coverage_plan.py` and `notebook_view_matching.py` walk through the planning and the
frame matching step by step; `render_trajectory.py` renders one
state along any trajectory, and `capture_trajectory_interactive.py` records one by hand. Unit
tests: `python -m pytest scripts/change_detection/tests`.

## License

The Argos-CD-HSSD generation code (`scripts/change_detection/`) is released under the
[MIT License](LICENSE). The rest of the repository is the upstream HSSD code and keeps its
original terms, and the HSSD scenes are subject to the
[HSSD dataset terms](https://huggingface.co/datasets/hssd/hssd-hab).

## Citation

```bibtex
@article{xu2026argos,
  title   = {Argos: Adapt Rich Geometric Priors for Generalizable Online Scene-Change-Detection},
  author  = {Xu, Ruihan and Yoon, Jiae and Zhou, Kaichen and Kim, Ue-Hwan and Carlone, Luca},
  journal = {arXiv preprint arXiv:2610.10181},
  year    = {2026}
}
```

Please also cite HSSD (below).

---

HSSD: Habitat Synthetic Scene Dataset
==================================

[![arXiv](https://img.shields.io/badge/cs.cv-arXiv%3A1912.11463-42ba94.svg)](https://arxiv.org/abs/2306.11290)


This repository serves as a guide for training and evaluating ObjectNav agents in HSSD, AI2THOR, and HM3D scene datasets using Habitat, and reproducing experiments provided in the HSSD paper.

`Habitat Synthetic Scenes Dataset (HSSD): An Analysis of 3D Scene Scale and Realism Tradeoffs for ObjectGoal Navigation`


https://github.com/3dlg-hcvc/hssd/assets/24846546/879d2a36-870f-4ea9-b7cd-f0a9002da056



## Table of contents

- [About](#about)
- [Pre-requisites](#pre-requisites)
- [Scene datasets](#scene-datasets)
    - [HSSD](#hssd)
    - [ProcTHOR-HAB](#optional-procthor-hab)
    - [HM3D-semantics](#optional-hm3d-semantics)
- [ObjectNav episode datasets](#objectnav-episode-datasets)
- [Training and evaluation setup](#training-and-evaluation-setup)
- [Training and evaluation commands](#training-and-evaluation-commands)



## About

> We contribute the Habitat Synthetic Scenes Dataset, a dataset of 211 high-quality 3D scenes, and use it to test navigation agent generalization to realistic 3D environments. Our dataset represents real interiors and contains a diverse set of 18,656 models of real-world objects. We investigate the impact of synthetic 3D scene dataset scale and realism on the task of training embodied agents to find and navigate to objects (ObjectGoal navigation).


## Pre-requisites

To load HSSD and other scene datasets in simulation and train and evlaute embodied agents in them, you will need to install:

1. [Habitat-sim](https://github.com/facebookresearch/habitat-sim/tree/v0.2.5) (`v0.2.5`)

```
conda install habitat-sim=0.2.5 -c conda-forge -c aihabitat
```

2. [Habitat-lab](https://github.com/facebookresearch/habitat-lab/tree/v0.2.5) (`v0.2.5`)

```
git clone --branch v0.2.5 https://github.com/facebookresearch/habitat-lab.git
cd habitat-lab
pip install -e habitat-lab  # install habitat_lab
pip install -e habitat-baselines  # install habitat_lab
```

<!-- - [CLIP](https://github.com/openai/CLIP) (`pip install git+https://github.com/openai/CLIP.git@40f5484c1c74edd83cb9cf687c6ab92b28d8b656`) -->

Note: Even though the HSSD scene dataset is compatible with the latest habitat-sim and habitat-lab versions, the results in the paper were reported using `v0.2.5` branch of both habitat libraries.

## Scene datasets

### HSSD:

HSSD has been hosted on HuggingFace at [huggingface.co/datasets/hssd/hssd-hab](https://huggingface.co/datasets/hssd/hssd-hab). Here, you can preview the dataset and find information about the folder structure and instructions on getting started.

For conveniently running subsequent training and evaluation experiments, you can clone the dataset to the following path in your `habitat-lab` installation:

```
cd /path/to/habitat-lab
git clone https://huggingface.co/datasets/hssd/hssd-hab data/scene_datasets/hssd-hab
```

### (Optional) ProcTHOR-HAB: 

You can find Habitat-compatible AI2THOR scene datasets (like ProcTHOR, iTHOR, and RoboTHOR), here: [huggingface.co/datasets/hssd/ai2thor-hab](https://huggingface.co/datasets/hssd/ai2thor-hab).

For conveniently running subsequent training and evaluation experiments, you can clone the dataset to the following path in your `habitat-lab` installation:

```
cd /path/to/habitat-lab
git clone https://huggingface.co/datasets/hssd/ai2thor-hab data/scene_datasets/ai2thor-hab
```

### (Optional) HM3D-semantics: 

To download the HM3D scene dataset, refer to the instructions provided [here](https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md#habitat-matterport-3d-research-dataset-hm3d).

## ObjectNav episode datasets

To download episode datasets for HSSD, ProcTHOR-HAB, and HM3D-semantics, you will need to fetch the zipped files from the provided links and extract them to the corresponding paths specified below.

| Task | Scenes | Link | Extract path | Config to use                                                                                                          | Archive size |
| --- | --- | --- | --- |------------------------------------------------------------------------------------------------------------------------| --- |
| [ObjectNav](https://arxiv.org/abs/2006.13171) | HSSD-hab | [objectnav_hssd-hab_v0.2.5.zip](https://www.dropbox.com/scl/fi/n5m00eoydfedi0de1nh34/objectnav_hssd-hab_v0.2.5.zip?rlkey=zvosfrxu99si8xkfmkd623b4s&dl=0) | `data/datasets/objectnav/hssd-hab` | [`datasets/objectnav/hssd-hab.yaml`](habitat-lab/habitat/config/habitat/dataset/objectnav/hssd-hab.yaml)                                    | 24 MB |
| [ObjectNav](https://arxiv.org/abs/2006.13171) | ProcTHOR-hab | [objectnav_procthor-hab.zip](https://www.dropbox.com/scl/fi/noizniosf3sjaolq54a6v/objectnav_procthor-hab_v0.2.5.zip?rlkey=g5q3mmpin8fqu66jqrkfqsy6l&dl=0) | `data/datasets/objectnav/procthor-hab` | [`datasets/objectnav/procthor-hab.yaml`](habitat-lab/habitat/config/habitat/dataset/objectnav/procthor-hab.yaml)                                    | 755 MB |
| [ObjectNav](https://arxiv.org/abs/2006.13171) | HM3DSem-v0.2 | [objectnav_hm3d_v2_locobot_multifloor.zip](https://dl.fbaipublicfiles.com/habitat/data/datasets/objectnav/hm3d/v2/objectnav_hm3d_v2_locobot_multifloor.zip) | `data/datasets/objectnav/hm3d/v2/` | [`datasets/objectnav/hm3d_v2.yaml`](habitat-lab/habitat/config/habitat/dataset/objectnav/hm3d_v2.yaml)                                    | 245 MB |


## Training and evaluation setup

Now that you have habitat installed, and the scene and episode datasets downloaded, you are all set to train and evaluate ObjectNav agents in simulation. 

However, to reproduce specific experiments from the HSSD paper – with the specified agent embodiment, camera sensor resolution, and a CLIP visual encoder backbone – you will need Habitat to use the task and training configuration files provided in this repository. 

For your convenience, you can run the script below to conveniently move the necessary config files to appropriate folders in your `habitat-lab` installation directory. This will make it significantly easier to invoke train and eval commands using Habitat.

```
python setup.py --hab-lab-path /path/to/habitat-lab
```

## Training and evaluation commands

Change directory to habitat-lab for successfuly running subsequent commands.

```
cd /path/to/habitat-lab
```

### Pre-train

You can pre-train an ObjectNav agent on HSSD, ProcTHOR-hab, or HM3D, using any variant of the following command:

```
python -u -m habitat_baselines.run --config-name=objectnav/hssd-200_ver_clip_{hssd-hab, procthor-hab, hm3d}.yaml
```

You can find more information about training runs through checkpoints and tensorboard logs saved here: `/path/to/habitat-lab/data/training/objectnav`.

Note: The above script will run training on 1 GPU. However, all the training experiments in the paper used 4 A40 GPUs and 16 CPU cores per GPU on a SLURM-based compute cluster. To schedule a similar training run, you can start with the sample batch script provided in the `scripts/slurm` directory of this repository – and modify it as per your requirement.

### Evaluate

You can evaluate trained models on val datasets as such:

```
python -u -m habitat_baselines.run --config-name=objectnav/hssd-200_ver_clip_{hssd-hab, procthor-hab, hm3d}.yaml habitat_baselines.evaluate=True
```

This will run evaluation using all training checkpoints. Eval performance metrics can also be visualized through tensorboard logs saved in the path mentioned above. To also save videos of episodes of trained agents, you can add modify the `video_option` flag in the --exp-config file passed above as such:

```
video_option: ["disk"]
```

### Zero-shot evaluate on HM3D-semantics

To zero-shot evaluate models pre-trained above on HM3D-sem's val datasets, update the `eval_ckpt_path_dir` variable in the config files passed in the command below:

```
python -u -m habitat_baselines.run --config-name=objectnav/hssd-200_eval_zeroshot_{hssd-hab, procthor-hab}_to_hm3d.yaml habitat_baselines.evaluate=True
```

You can download weights for an HSSD and ProcTHOR-pretrained policies [here](https://huggingface.co/datasets/hssd/hssd-checkpoints/tree/main).

### Fine-tune on HM3D-semantics

To fine-tune models pre-trained on HSSD or ProcTHOR on the HM3D-sem training dataset:

- Update config file `habitat-baselines/habitat_baselines/config/objectnav/hssd-200_hm3d_finetune_ver_clip_{hssd-hab, procthor-hab}.yaml` to specify path to pre-trained weights:

    ```
    pretrained_weights: /path/to/weights_file
    ```

- Finetune by running:

    ```
    python -u -m habitat_baselines.run --config-name=objectnav/hssd-200_hm3d_finetune_ver_clip_{hssd-hab, procthor-hab}.yaml
    ```

- Evaluate fine-tuned models by running:

    ```
    python -u -m habitat_baselines.run --config-name=objectnav/hssd-200_hm3d_finetune_ver_clip_{hssd-hab, procthor-hab}.yaml habitat_baselines.evaluate=True habitat_baselines.load_resume_state_config=False
    ```

## Citing HSSD

If you use our dataset or find our work useful, please consider citing:

```
@article{khanna2023hssd,
    author={{Khanna*}, Mukul and {Mao*}, Yongsen and Jiang, Hanxiao and Haresh, Sanjay and Shacklett, Brennan and Batra, Dhruv and Clegg, Alexander and Undersander, Eric and Chang, Angel X. and Savva, Manolis},
    title={{Habitat Synthetic Scenes Dataset (HSSD-200): An Analysis of 3D Scene Scale and Realism Tradeoffs for ObjectGoal Navigation}},
    journal={arXiv preprint},
    year={2023},
    eprint={2306.11290},
    archivePrefix={arXiv},
    primaryClass={cs.CV}
}
```
