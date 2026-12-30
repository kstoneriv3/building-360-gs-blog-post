# x5splat

From a 360-degree video of an Insta360 X5, or several walks of one place, to camera poses and a Gaussian splat, with one command.

![A photo of a street in the Chicago Loop above two views of the splat](docs/chicago-loop.jpg)

*Top: a photo that the training never saw. Middle: the splat from the same place. Bottom: the splat from one step to the side. The Chicago Loop, from a walk of 22 minutes. Stone, windows and awnings are in place; small writing and fine detail are soft.*

- **Camera poses** from pictures, gyro, accelerometer and optical flow together, solved on the sphere, with each lens at its own place.
- **A splat** of one million Gaussians, trained on whole panoramas within the memory of an 8 GB card. People are hidden from it.
- **An honest verdict.** Each run ends with pass, warning or fail, and the reasons. The path is tested with data that it was not made from: a tenth of the gyro data, and some pairs of photos that show the same spot at two times of the walk ("kept-back pairs").

## Which file do you have?

| | Original `.insv` | Stitched 360-degree video (MP4), twice as wide as high |
|---|---|---|
| Command | `x5splat run VIDEO.insv out` | `x5splat run VIDEO.mp4 out` |
| Uses | both lenses, gyro, accelerometer | the pictures only |
| Checked | path, turns, up direction, size in metres | path; **not** turns, up direction or size. The result says so |
| Lens centres | two, 32 mm apart | one |
| Fast turns, blur | the gyro holds the path | breaks sooner |
| Advice | **use this one if you can** | see [Stitched video](#stitched-video-mp4) |

## What you need

| | |
|---|---|
| System | Linux, x86-64 |
| Graphics card | NVIDIA, RTX 20 or newer, 8 GB. Tested on **one** card, an RTX 5090, with its memory limited to 7.4 GiB; the most used was 6.0 GiB. No real 8 GB card has been tried. Close other programs that use the card |
| Main memory | 16 GB for walks of a few minutes, 32 GB for 10 minutes or more. The most measured was 18.3 GB |
| Disk | 11 GB for the packages and network weights, then about 1 GB per minute of video |
| Software | NVIDIA driver, [CUDA toolkit 12.x](https://developer.nvidia.com/cuda-12-8-0-download-archive) (`nvcc`; the driver alone does not have it), `g++`, `git`, [uv](https://docs.astral.sh/uv/). Or [Docker](docker/README.md) |
| Time | 23.5 minutes for a walk of 1.9 minutes, 10 of them on the card: RTX 5090 with the 7.4 GiB limit, AMD Ryzen Threadripper 7970X, while other work used the computer. Walks of 25 minutes take hours |

## Install

```bash
git clone https://github.com/kstoneriv3/building-360-gs-blog-post x5splat && cd x5splat
uv venv --python 3.12 && uv pip install -e .
source .venv/bin/activate
x5splat setup
```

`setup` builds small parts for your computer. Then it lists two sets of network weights with their terms. **MoGe-2 may not be used commercially.** For SAM 3, Meta must grant you access on its page; then `hf auth login`. If you agree with both:

```bash
x5splat setup --accept-model-terms
x5splat doctor                      # checks this computer and says what to repair
```

**Working with an AI agent?** Point it to [skills/x5splat/SKILL.md](skills/x5splat/SKILL.md).

## Example

```bash
x5splat look VIDEO.insv look        # small pictures, one every 10 seconds, to judge the scene. People are not hidden in them
x5splat run VIDEO.insv my-place
```

It prints one line per stage and then the verdict. This is a walk of 1.9 minutes, on a fresh install, with the card limited to 7.4 GiB:

```
  1.9 minutes, 24 frames per second
  pictures from the video ... 526 s
  movement between pictures ... 29 s
  people masks ... 42 s
  depth from single pictures ... 25 s
  gyro against pictures ... 15 s
  check of the people masks ... 3 s
  masks and depth for all pictures ... 4 s
  motion between pictures ... 13 s
  choice of pictures and spherical SIFT ... 91 s
  places seen twice ... 62 s
  camera pose estimation ... 122 s
  check of the path ... 36 s
  path: pass
  depth fitted to the path ... 17 s
  surfaces matched between photos ... 129 s
  first splats ... 23 s
  training of the splats ... 267 s
  splat file and score ... 7 s

PASS
Details: my-place/result.html
```

The first line has become shorter since this run: 122 s for the same pictures. That stage was measured by itself.

The splat has 1,000,000 Gaussians in a file of 248 MB, and scores 21.2 dB on photos it never saw.

| Result | |
|---|---|
| `my-place/result.html` | verdict, reasons, pictures, times. Start here |
| `my-place/splat/splat.ply` | the splat, z up, for the usual viewers |
| `my-place/splat/sky.png` | its sky, a panorama |
| `my-place/splat/look/` | photo, splat, and splat from up to one step aside. Farther from your path, expect smears |
| `my-place/splat/score.json` | how close the splat is to photos it never saw |
| `my-place/path/images.bin` | camera poses in COLMAP form: where the camera was and which way it pointed for each photo |
| `my-place/splat/place.json` | how the splat is placed relative to the camera poses |
| `my-place/places/` | if the path is broken: photos of the place, people painted grey |
| `my-place/logs/` | the full output of every stage |

- **Stopped?** Run the same command again. It goes on from there.
- **Only the camera poses?** Add `--until path`.
- **Other settings?** `x5splat switches` lists them. For example `--set splats=2000000`. Only the stages that depend on a switch run again.
- **Before you share:** people are hidden from the splat, not from the photos in `work`, `places`, `look` and `result.html`.

### When it fails

An indoor walk of 25 minutes, half of its photos blurred, ended like this. The path was solved, but one photo in a fast turn was turned about 1.2 degrees wrongly, so no splat was made:

```
FAIL
The camera positions are wrong at 15:08 to 15:09.
  - walk: broken at 1 place: 15:08 to 15:09
  - no splat was made, because it would show the same fault. To make it anyway: --splat-anyway
15:08 to 15:09: Neighbouring photos show the same details (267 matches), but only 13 of them fit the path. It does not hold the photos before and after firmly together.
```

`result.html` then shows photos of the place. `--splat-anyway` makes a splat all the same; it shows the fault.

The first line after `FAIL` tells two cases apart:

| It says | Meaning |
|---|---|
| **The camera positions are wrong at ...** | The path jumps, breaks or turns over there. A splat would show the fault |
| **The program could not confirm the camera positions.** They may be right: in places where many parts look alike, photos of different spots are easily mixed up. To see for yourself, make the splat with `--splat-anyway` and look for doubled walls. | No jump and no break was found, but too few pairs of photos that show the same spot at two times agree with the path. The program cannot tell whether the pairs or the path are wrong. The pictures to look at are in `splat/look/`. The result still says fail |

The usual causes are fast turns in the dark, blur, and a person who fills the view. Walk slowly there, and come back to places you have seen: that is how drift is found.

## How it works

1. **Pictures.** Both lenses are joined into panoramas with the calibration in the file, corrected for the rolling shutter with the gyro.
2. **Helpers.** Optical flow, people masks (SAM 3) and depth (MoGe-2).
3. **Points.** Our own **spherical SIFT** on the graphics card: in panoramas of 1600 x 800, at five sizes from 2 to 5 pixels; where two sizes find one spot, one point is kept. The main setting of our technical report on spherical SIFT is a different one, with a single size. If the card cannot run it, the program says so and finds the same points on the processor. Ordinary OpenCV SIFT in twelve round views is still there as a switch (`descriptor=views_cpu`).
4. **Path.** Neighbours, then places seen again, then a joint solve with gyro, gravity, flow and a smooth walking speed. The last solve sets the two lenses 32 mm apart.
5. **Check** against data that the solve never used.
6. **Splat.** Start points from the path, from depth and from surfaces matched between photos. Training on whole panoramas. The state with the best score on kept-out photos is used, and other kept-out photos give the final score.

What was tested, with numbers: [docs/TESTS.md](docs/TESTS.md).

## Several walks of one place

```bash
x5splat run WALK_1.insv WALK_2.insv my-place
```

The program estimates the camera poses of each walk, joins the walks into one model, and trains **one** splat of all of them. Give two or more original `.insv` files, then the folder. The walks need a stretch that both saw from nearly the same spots: go along the same path for a while.

| Result | Meaning |
|---|---|
| **pass** | Every limit of the join was kept |
| **warning** | Joined, but something is doubtful, in one walk or in the join. The reason is named |
| **fail** | A walk failed its own check, the walks share too few places, or the join broke a limit. No splat is made |

**The limits.** A fifth of the places that two walks share is kept back, and at least 90% of those picture pairs must fit. The join may bend a walk by at most one step (the way walked in a second), and by 0.3 steps at the median. Two walks may lean against each other by at most 1 degree. No walk may jump or break.

**"The join of walk N is hardly tested"** is a warning: fewer than 10 of those kept-back pairs tie this walk to the others. The walks fit together as far as the program can see, but little is left to prove it. The splat is made. Look at the places where the walks meet before you trust it: a wall or a sign that stands there twice means that the join is wrong.

- **Your walks one by one:** `my-place/walk1/`, `walk2/` ... in the order you gave them. After a failed join they are still there.
- **Which photo is from which walk:** `my-place/path/photos.csv`. In `images.bin` the names start with `walk1-`, `walk2-` ...
- **One lens centre.** Joined walks do not use the distance between the two lenses. Near things may be a little less sharp.
- **A small error can stay unseen.** In an open place, where most of what the photos see is far away, a pass does not rule out that one walk is shifted by up to four steps (a step is the way walked in one second), turned by one or two degrees, or a tenth too large or too small. Look at the splat where the walks meet: a wall or a sign that stands there twice shows it. A similar error can stay unseen inside one long walk: see [Known limits](#known-limits).
- **With three or more videos, one can hide behind the others.** The check counts the shared places of all videos together. So one video that shares few places with the others can be put in a wrong spot without a warning. In one test we moved such a walk by ten steps, and once turned it right round: neither was noticed. Look at the splat where the videos meet.
- **Look-alike places can deceive it.** Between equal parts of a long front, such as repeated columns and windows, or between two equal halls, a wrong join can pass. In our tests, with links between look-alike places only, the first step put 23 of 144 together, and each time the lean gave it away. A look-alike that stands exactly level would pass, mostly with the warning above. Look at the pictures.
- **Tested** on few places: see [docs/TESTS.md](docs/TESTS.md#several-walks-of-one-place).
- **Main memory** grows with the square of the photos used for the poses. 30 minutes of walks together needed 12 GB for 2,650 photos. For 6,100 photos, more than an hour, it is about 52 GB. The program works out the need before it looks for shared places, and again before the joint solve. If too little is free it uses fewer threads, which takes longer but needs less: about 20 GB for the 6,100 photos with one thread. If that does not fit either, it stops at once and names both numbers.

## Known limits

**Not solved:**

- **Haze and weak splats.** Pale, thin splats can hang in the air. The training never removes a weak splat to use it elsewhere.
- **Moving cars** leave smears on roads. Only people are hidden.
- **Mirrors and glass** are built as if there were a room behind them.
- **Shadows of people** can stay on the ground, and in some places the mask hides shadowed ground where nobody stands.
- **Things near the camera**, such as plants, paving and bars, are soft or missing.
- **In buildings with many equal parts, a correct path can be refused.** To test a path, the program sets aside pairs of photos that seem to show the same spot at two different times of the walk. It does not use them to solve the path. Afterwards it asks how many of them fit; it needs 90%. In long halls, between rows of equal columns or on equal wall panels, two *different* spots can look the same. Such a pair can never fit, however good the path is. It happened in 2 of our walks: in an art museum only 47% fitted, in a temple 26%, although both paths were within 0.7 steps of a path that we had accepted before (a step is the way walked in one second). What to do: see [When it fails](#when-it-fails).
- **A small error in a long walk can stay unseen.** A single walk can get a **pass** although one half of it is shifted by about one step (the way walked in one second), or is about a tenth too large. We shifted or enlarged one half of right paths on purpose: 4 of 105 such paths passed, all from walks of 13 to 30 minutes. In this test, all larger errors were refused. See [the table](docs/TESTS.md#one-walk-broken-on-purpose). Look at the splat where you came back to a place: a wall that stands there twice means that the path is wrong.
- **Long walks** get no more splats than short ones by default, so they are softer. They take hours, and one bad second can fail the whole walk.

**Not tested:** a real 8 GB card, any card but an RTX 5090, WSL, frame rates other than 24, another person's X5, other cameras except as a stitched video.

**Other limits**

- A walk that never returns to a place it has seen gets a warning: its drift cannot be checked.
- **Several walks of one place:** only original `.insv` files, one lens centre, and much main memory. See [Several walks of one place](#several-walks-of-one-place).
- A recording that the camera split into several files is treated as separate walks. They join only where they saw the same places.

## Stitched video (MP4)

Any equirectangular video works: exactly twice as wide as high, 8 frames per second or more, best 3840 wide or more. The path rests on the pictures alone.

| Setting in Insta360 Studio | Choose | How sure |
|---|---|---|
| Format | 360-degree video, full resolution | tested with 7680 x 3840 and 3840 x 1920, 24 frames per second |
| Stabilisation, horizon and direction lock | **off** | two walks, both passed |
| The same, on | should work and gives the right up direction | not tested |

- **Up** is taken from the video if it was levelled at the export. If not, from the walk, as if the ground were flat.
- **Torn or doubled objects** 90 degrees left and right of the front: add `--set stitch_mask_deg=5`, only if stabilisation was off.
- An export can begin some seconds later than the `.insv`. Times in the result count from the start of the video.

## Variables

| Variable | |
|---|---|
| `X5SPLAT_GPU_GIB` | use at most this much memory of the card |
| `X5SPLAT_WORKERS` | processes to use at once |
| `X5SPLAT_CACHE` | place of the parts built for this computer |
| `X5SPLAT_SAM3`, `X5SPLAT_MOGE` | folders with weights you already have |
| `CUDA_HOME`, `NVCC_CCBIN` | folder of the CUDA toolkit; another `g++` for `nvcc` |
| `X5SPLAT_GPU_PREFIX`, `X5SPLAT_CPU_PREFIX` | command put before every stage that uses the card, or does not, for a job scheduler. `{stage}` is replaced |

## Thanks

This program stands on [MoGe-2](https://github.com/microsoft/MoGe) (Microsoft) for depth, [SAM 3](https://github.com/facebookresearch/sam3) (Meta) for people masks, [gsplat](https://github.com/nerfstudio-project/gsplat) for drawing splats, [COLMAP](https://colmap.github.io/) for the file format of camera poses and much of what is known about building them, [OpenCV](https://opencv.org/), [PyTorch](https://pytorch.org/) and the [NVIDIA Optical Flow SDK](https://developer.nvidia.com/optical-flow-sdk). The methods: SIFT (Lowe 2004), 3D Gaussian Splatting (Kerbl et al. 2023), SSIM (Wang et al. 2004), a colour code per photo as in NeRF in the Wild (Martin-Brualla et al. 2021).

## Licence

MIT for this code. Models and libraries have their own terms: [THIRD_PARTY.md](THIRD_PARTY.md). Insta360 is a trademark of its owner; this project is not connected with the company.
