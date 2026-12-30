# Software and models by others

Checked at each source on 26 December 2026. Nothing below is copied into this repository.

## Network weights: downloaded by you, under their own terms

| Model | Used for | Terms |
|---|---|---|
| [SAM 3](https://huggingface.co/facebook/sam3), Meta | people masks | [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE). Meta must grant you access first |
| [MoGe-2, vits-normal](https://huggingface.co/microsoft/moge-2-vits-normal) | depth | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): **no commercial use** |

The MIT licence of this repository covers its own code only. As long as these weights are used, their terms apply to what you do.

## Libraries, installed by the package manager

| Library | Licence |
|---|---|
| PyTorch, torchvision, NumPy, SciPy, PyAV, protobuf, threadpoolctl | BSD |
| gsplat 1.5.3, OpenCV, Transformers, huggingface_hub, ninja | Apache 2.0 |
| MoGe (code; its DINOv2 part is Apache 2.0) with utils3d-moge, pipeline and FlexGEMM; setuptools | MIT |

PyAV brings FFmpeg libraries, which have their own licences (LGPL or GPL, depending on the build).

## Spherical SIFT

Our own code: `x5splat/spherical_sift/`, under the MIT licence of this repository. `core.py` also holds a slow reference that would need ducc0 (GPL); this program never calls it and does not install it. It contains no code of CudaSift, SiftGPU or any other SIFT program. It is built on your computer with your CUDA compiler. The method is SIFT (D. Lowe, 2004); its patent, US 6,711,293, ended in 2020.

## NVIDIA

`x5splat setup` fetches two header files of the [NVIDIA Optical Flow SDK](https://github.com/NVIDIA/NVIDIAOpticalFlowSDK) (BSD). The CUDA toolkit and the driver are installed by you, under NVIDIA's terms.
