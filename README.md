# Editable Object NeRF 🧱

> **A toy project.** It's rough, it's hacky, and I still love it.

This is a small side project from my NeRF days. It is built on top of
[Object-NeRF](https://zju3dv.github.io/object_nerf) (Yang et al., ICCV 2021), which learns an
object-compositional radiance field so that individual objects in a scene can be moved, rotated
or duplicated at render time.

We wanted to push that one step further: **take an object out of one scene and drop it into a
completely different one.** For example, the little grass block from the ToyDesk scene ends up
sitting on a chair in a ScanNet room.

<div align=center>
<img src="assets/0.gif" width="23%"/>
&nbsp;&nbsp;
<img src="assets/1.gif" width="23%"/>
&nbsp;&nbsp;
<img src="assets/2.gif" width="23%"/>
&nbsp;&nbsp;
<img src="assets/3.gif" width="23%"/>
</div>

## What we added

Object-NeRF already supports editing objects *within* the scene they were trained on. On top of
that, this repo adds:

- **Cross-scene object compositing.** Two separately trained Object-NeRF models (a background
  scene and an object source) are rendered along the same camera rays. Their samples are merged
  and sorted along each ray, then volume-rendered together, so the inserted object is correctly
  occluded by, and occludes, the new scene.
  See the compositing loop in [`test/New_demo_editable_render.py`](test/New_demo_editable_render.py)
  and `render_rays_multi2` in [`render_tools/multi_rendering.py`](render_tools/multi_rendering.py).
- **Placement controls for the inserted object.** `render_edit2` in
  [`render_tools/editable_renderer.py`](render_tools/editable_renderer.py) adds a scale factor and
  x / y / z offsets (roughly in image-plane units) so the object can be resized and moved into
  place.
- **A demo script** that ties it together:
  [`test/New_demo_editable_render.py`](test/New_demo_editable_render.py).

That's it. No paper, no benchmark, just a fun experiment in making 3D scenes feel interactive.

## Installation

Tested with PyTorch 1.8.1; newer versions should also work.

```bash
conda create -n object_nerf python=3.8
conda activate object_nerf
conda install pytorch==1.8.1 torchvision cudatoolkit=11.1 -c pytorch -c conda-forge
pip install -r requirements.txt
```

## Data and training

Data preparation follows Object-NeRF; see [`data_preparation/`](data_preparation/).

```bash
# train on ScanNet 0113
python train.py dataset_config=config/scannet_base_0113_multi.yml "img_wh=[640,480]" exp_name=my_expr_scannet_0113

# train on ToyDesk 2
python train.py dataset_config=config/toy_desk_2.yml "img_wh=[640,480]" exp_name=my_expr_toydesk_2
```

Pre-trained models for these two scenes are released by the Object-NeRF authors
([download link](https://zjueducn-my.sharepoint.com/:u:/g/personal/ybbbbt_zju_edu_cn/EXHxpYHvEKNGgvCmMqT3Gk8BN80uEFSyqwq0R84d_cnH1Q?e=oipDsn)).

## Moving an object into another scene

1. Put the two checkpoints somewhere, e.g. `./ckptLs/scannet_0113/scannet0113.ckpt` and
   `./ckptLs/toydesk2/toydesk2.ckpt`.
2. In [`test/New_demo_editable_render.py`](test/New_demo_editable_render.py), set:
   - `back_config` / `back_ckpt_path`: the scene you want to place the object **into**;
   - `obj_config` / `obj_ckpt_path`: the scene the object comes **from**
     (pick the object with `obj_id_list` in its yaml under `test/config/`);
   - `objScale`, `xMove`, `yMove`, `zMove`: size and placement of the inserted object.
3. Run:

```bash
python test/New_demo_editable_render.py
```

Frames are written to `debug/rendered_view/render__<scene>_<object>/`, and
`debug/rendered_view/img2gif.py` turns them into a GIF.

The original single-scene editing demos from Object-NeRF still work, e.g.:

```bash
python test/demo_editable_render.py \
    config=test/config/edit_toy_desk_2.yaml \
    ckpt_path=../object_nerf_edit_demo_models/toydesk_2/last.ckpt \
    prefix=toy_desk2_rotating
```

## Credits

All the heavy lifting comes from **Object-NeRF**. If you use this code, please cite their work:

```bibtex
@inproceedings{yang2021objectnerf,
    title={Learning Object-Compositional Neural Radiance Field for Editable Scene Rendering},
    author={Yang, Bangbang and Zhang, Yinda and Xu, Yinghao and Li, Yijin and Zhou, Han and Bao, Hujun and Zhang, Guofeng and Cui, Zhaopeng},
    booktitle={International Conference on Computer Vision ({ICCV})},
    year={2021}
}
```

Object-NeRF in turn uses parts of [nerf_pl](https://github.com/kwea123/nerf_pl/),
[nerf-pytorch](https://github.com/yenchenlin/nerf-pytorch) and
[ScanNet](https://github.com/ScanNet/ScanNet). Thanks to all of them for open-sourcing their work.
