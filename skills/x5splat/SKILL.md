---
name: x5splat
description: Turn an Insta360 X5 .insv video, or a stitched 360-degree MP4, into camera poses and a Gaussian splat with x5splat. Use to install it, judge the scene, choose switches, run it, read pass, warning or fail, and repair a failure.
---

# x5splat, step by step

Do the steps in order. Run every command in the repository folder. **Measured** means that we saw it on our videos. **Untested** means that nobody has tried it here; say so to the user.

## Rules

- Ask the user before you accept model terms, log in anywhere, or delete anything. **MoGe-2 may not be used commercially.**
- The pictures of a video show people and homes. If you run in the cloud, opening a picture sends it to your provider. **Ask the user first.** If they say no, ask them the questions of step 3.
- Never edit the `.insv` file. Never upload it or the results.
- Report the verdict as it is printed. A splat after `--splat-anyway` is still a **fail**.
- Change one switch at a time. The first run always uses the defaults.

## 0. Which file?

- **Ask for the original `.insv`.** It has a gyro and an accelerometer.
- **Only an MP4?** It works if the picture is exactly twice as wide as high. All steps are the same. Tell the user what the lines under `Not checked` say. In fast turns the program takes twelve pictures per second by itself. The result names the moments that stay uncertain.
- **Torn or doubled edges in the MP4**, 90 degrees left and right of the front: `--set stitch_mask_deg=5`, only if the video was exported with stabilisation, horizon and direction lock **off**. Ask the user. If they don't know, leave it off.

## 1. Install and check

**If you are an AI agent,** leave out the line with `source`, and write `.venv/bin/x5splat` instead of `x5splat` everywhere. First make sure with `pwd` that you are in the repository folder: some tools keep the folder between commands, others do not. One command at a time is safest.

```bash
uv venv --python 3.12 && uv pip install -e .
source .venv/bin/activate        # again in every new terminal
x5splat setup                    # shows the model terms; a person must agree
x5splat setup --accept-model-terms
x5splat doctor
```

No CUDA toolkit, and the user has Docker? Then [docker/README.md](../../docker/README.md) replaces this step. Write `x5 x5splat` instead of `x5splat` everywhere, and leave out `-it` if you have no terminal.

Go on when `doctor` says `Ready`. Otherwise do what each `FIX` line says and run it again.

| `doctor` or `setup` says | Do |
|---|---|
| no `nvcc`, `nvcc` is too old for this card, CUDA toolkit 13, or `cuda.h` was not found | Install [CUDA toolkit 12.8](https://developer.nvidia.com/cuda-12-8-0-download-archive) or a newer 12.x. RTX 50 cards need it, the package of Ubuntu is older, and 13 does not work. The user must do this, it needs `sudo`. If it is installed, set `CUDA_HOME` to its folder, for example `/usr/local/cuda-12.8` |
| fewer than 6.5 GiB of the card are free | Close other programs that use the card: browsers, games, other AI programs |
| `nvcc` refuses the compiler | `sudo apt install g++-13`, then `export NVCC_CCBIN=/usr/bin/g++-13` |
| SAM 3 cannot be downloaded | The user asks for access on its page, waits for the answer, then `hf auth login` |
| PyTorch cannot use the card | Update the NVIDIA driver |
| card older than RTX 20 | It cannot be used: it lacks the optical flow unit |

Untested: WSL, every card except an RTX 5090, a real 8 GB card (with a 7.4 GiB limit, the peak was 6.0 GiB).

## 2. Look at the video

```bash
x5splat look VIDEO.insv look
```

It takes seconds and makes `look/look-01.jpg` and so on: one upright panorama every 10 seconds, with its time. People are **not** hidden, so keep this folder out of the result folder that the user may share.

## 3. Judge the scene

Open the sheets. Answer in one line each, with times:

1. Indoors, outdoors, or both?
2. Bright or dark? `look` prints the brightness.
3. How long, and does the walk come back to places it saw before?
4. Crowds, or people close to the camera? One person who is in nearly every picture is carrying the camera. Say so; they do not count as a crowd.
5. Statues, paintings of people, posters?
6. Mirrors, large windows, water, screens? A building front of glass counts.
7. Fast turns or blur? Judge by far edges, such as roofs and windows. The ground at the lower edge is always stretched in these panoramas; that is not blur. One picture every 10 seconds cannot show most turns, so say "not seen", not "none".

Then use this table. **If nothing fits, change nothing.**

| You see | Do | Why, and how sure |
|---|---|---|
| Bright place, outdoors or indoors | Defaults | Measured |
| Dark place | Defaults first. If the **path** fails, `--set features_per_picture=6000` | Measured in our research code: about twice as many correct matches on dark walls, twice the time. The path hardly moved |
| Longer than 15 minutes | Expect hours. Defaults | Measured: 25 minutes needed 15 GB of main memory, a place with much fine detail 18 GB, and about an hour for the path alone. If many places seen twice do not fit, the path is solved a second time by itself: `first solve judged` in `out/logs/path.log`. Then allow up to twice that time; do not stop it |
| Never comes back to a place | Defaults. Tell the user: drift cannot be checked, so the result is at best a **warning** | Measured |
| Crowds | Defaults. People are hidden from the splat | Seen: where people stay all the time, dark smears remain and the ground is blurred |
| Statues, portraits, posters of people | Defaults. Warn the user: they may be taken for people and stay blurred | Measured. No switch yet |
| Fast turns, blur | Defaults. Warn the user | Breaks we have seen were often at such a moment |
| Mirrors, glass, water, changing screens | Defaults. Warn the user: reflections smear, water becomes smooth, a changing screen shows all its pictures mixed | Seen in our research code. No switch |
| Repeated parts: equal columns, windows, two alike sides | Defaults. Warn the user: the check may refuse a right path there. Look at the result there | Measured: matches can land one part too far. Two right paths were refused, see step 6 |
| Indoors, no sky in sight | Defaults | A sky picture is still learned. It cannot be switched off |
| Traffic | Defaults. Tell the user: moving cars leave smears | Measured: only people are hidden |

## 4. Run

```bash
x5splat run VIDEO.insv out
```

- It can take from half an hour to many hours. Run it so that it survives a closed terminal, for example in `tmux`.
- **If you are an AI agent:** start it in the background with its output in a file, `x5splat run VIDEO.insv out > run.log 2>&1`, and look at `run.log` every few minutes. Do not start a second run in the same folder. If your command was cut off, start the same command again.
- **Several walks of one place?** `x5splat run WALK_1.insv WALK_2.insv out` makes one splat of all. Only original `.insv` files. If you are not sure that the walks saw the same spots, ask the user. Each walk gets its own folder, `out/walk1`, `out/walk2`; the joined model is in `out/path`.
- **Stopped, or the computer restarted?** Run the same command again. It goes on.
- To judge the path before the splat, add `--until path`. Later run again without it.
- `x5splat switches` lists every switch. Add changes after `--set`, for example `--set features_per_picture=6000`. Only the stages that depend on a switch run again.
- Another try in the same folder replaces the old result. Copy `result.json`, `result.html`, `places`, `path` and `splat` first.

## 5. Read the verdict

Read the last lines, or `out/result.json`: `result`, `reasons`, `path`, `splat`. In `path`, `held_returns` are **pairs of pictures** of the same spot, kept back for the check: `pairs` how many, `good` the share that fits. They are not numbers of places.

| Result | Tell the user |
|---|---|
| **pass** | Where `out/splat/splat.ply` is. Then open **every** picture in `out/splat/look/`. Each has two rows, one per direction, and three columns: left the photo, middle the splat, right the splat from a free place up to one step beside or above (`views` in `out/splat/score.json` says where) |
| **warning** | The same, and **every reason in plain words** |
| **fail**, "The camera positions are wrong at ..." | A fault was seen there: a jump, a break or a turn. Every reason, the time and `out/places/`. Then step 6 |
| **fail**, "The program could not confirm the camera positions. They may be right: in places where many parts look alike, photos of different spots are easily mixed up. To see for yourself, make the splat with --splat-anyway and look for doubled walls." | The same words. Do not say that the path is right, and do not say that it is wrong. Ask whether the user wants the splat. Then step 6 |
| **fail** without such a line | Every reason. Then step 6 |

`psnr` in `out/splat/score.json` tells how close the splat is to photos it never saw. Bright outdoor and dusk walks reached 21 to 22. It does not notice blur close to the camera, so always look at the pictures. Tell the user what is blurred in the **middle** column too, not only in the right one.

## 6. Repair

Find the line that was printed. Try the remedies from left to right, one at a time.

### The path

| It says | Usual cause | Do |
|---|---|---|
| `broken at N places` with a time | Fast turn, darkness, blur, or a person filling the view | Look at `out/places/`. Dark: `features_per_picture=6000`. Still broken: tell the user the time. Cutting the video is not supported |
| `weak place at` a time | Blur or little to see for a second or two; the visits before and after it hold the path | A warning. Look at `out/places/` and at that place in the splat. Doubled walls there: do not use it |
| `only N% of ... kept-back picture pairs ... fit` (pairs of photos of the same spot, taken at two times, that the solve did not use) | A part of the walk is bent or has another size. **Or** the building has many equal parts (columns, panels, windows): two different spots look alike, and the program took their photos for a pair of the same spot | Another reason beside it, such as `jumps` or `broken at`: same as above, no splat. **This reason alone** (a line about `return links` may stand beside it), in a place with equal parts: the path may be right, and the program cannot tell. Say so. If the user agrees, `--splat-anyway`, then look in `out/splat/look/` for walls that stand twice. The result stays a **fail**. Measured: two right paths were refused like this, with 26% and 62% |
| `kept-back picture pairs fit the path. But of the ... that other pairs around them confirm` | Many equal parts, for example a ceiling of equal cells. The pairs that support each other fit the path | A warning. Tell the user, and look for walls that stand twice in `out/splat/look/`. If the message names times of the walk, tell the user those too: there an error could stay unseen |
| `return links contradict the path, none dropped` | Photos of the same place do not agree with the path, or look-alike places were linked | Read the line after `FAIL`: "are wrong" or "could not confirm". Then as above. Do **not** set `link_guard_percent=0`: it hides the fault |
| `path turned over`, or photos `off gravity` | A wrong turn in a blurred swing | Report it. Do not use the path |
| `the walking direction disagrees ... at N moments` | Standing still, narrow rooms, or few distant things in view | A warning. If the kept-back pairs fit, go on |
| `the walk hardly returns to places seen before` | The walk is a line | A warning. Next time walk a loop |
| `could not be placed` | Blur or a covered lens | A warning. They are left out |
| `several people masks failed the mask check` | A mask covers nearly the whole picture | A warning. Look at those times in `out/work/people` |
| `TOO FAR OFF: again with the gyro everywhere` in `out/logs/path.log` | A wrong match where the gyro was kept back for checking | Nothing. The program repairs it by itself. The path takes up to twice as long |
| `The gyro does not fit the pictures in time` | Damaged or edited file, or a dark room or a view full of near things | Use the original `.insv`. If it is the original, look at the pictures (`x5splat look`): record again with more light and more distance |

### The join of several walks

| It says | Usual cause | Do |
|---|---|---|
| `walk N: ...` and `the walks were not joined` | Walk N fails alone | Repair that walk as above, or leave it out. If its only fault is `broken at ...`, tell the user about `--join-doubtful`; use it only if they agree. The result is a warning at best |
| `walk N failed its own check, only by its share of fitting picture pairs` | Often look-alike places. The join went on and passed its own check | A warning. Look at the splat at the time it names, and where the walks meet. If anything stands there twice, leave walk N out |
| `walk N could not be placed in the others` | The walks share too few places, or a place looks like another one | Leave the walk out. Next time walk a stretch of the same path |
| `kept-back picture pairs from different walks fit`, `the join bends walk N`, `lean against each other` | The walks were put together wrongly, or one of them is bent | Report it. Do not use `--splat-anyway`. Run the walks one by one |
| `the join of walk N is hardly tested` | The walks share only a few places | A warning. Look at the pictures from both walks where they meet. If anything stands there twice, the join is wrong. Tell the user that the join is hardly tested |
| `needs about N GB of main memory` | Too many photos for the memory that is free | Close other programs and run the same command again. If the computer has less than that in all, join fewer or shorter walks |

A join that passes can still be wrong between places that look exactly alike. Look at the pictures from both walks there.

**Is the path held firmly?** For an important walk, solve it again in another folder with `--set path_seed=1 --until path`. If both pass, trust it more. If they differ, say so. Measured: one hard walk moved by several steps and failed in another place. A second start never repairs a path, so never pick the seed that happens to pass.

### Everything else

| It says | Do |
|---|---|
| `cannot be used` | Is it the original `.insv` of an X5? Other cameras work only as a stitched 360-degree video |
| `the graphics card ran out of memory` | Close other programs on the card and run again |
| `the computer ran out of memory` | `export X5SPLAT_WORKERS=2` and run again |
| `Only N photos can be used` | The video is too short, or most masks were refused |
| `N% of the depth maps could not be fitted` | A warning: fewer start points. Look at the pictures |
| `almost nothing could be matched between photos` | Very dark or plain walls. Look at the pictures |
| `loss is not a number` | Run again. If it stays, report the log |
| `NOTE: the distance between the two lenses was left out` or `was taken back` | Nothing. The path is the one with a single centre, as good as before. Tell the user that near things may be less sharp |
| `spherical SIFT could not run on the graphics card` | Nothing: the same points were found on the processor, which takes longer. The path is judged as usual. To repair it, do what the line names, for example free card memory, and run in a new folder |
| anything else | Read the end of the log it names in `out/logs/`. Give the user the last 20 lines |

### The splat does not look good

| You see | Do | How sure |
|---|---|---|
| Ground or things near the camera are blurred | `draws_per_photo=130`: twice the training time | Measured: helped in one place, not in another |
| Gravel, lawn, leaves or fine texture are smooth, and `splats` in `out/splat/score.json` is **under about 3 million** | More splats, if the card has memory: `--set splats=2000000`, then 3000000. If the card runs out of memory, go back | Likely, not measured as a pair. On 11 places with 1 million, 43 to 79% of the picture area had too few splats; it was their main fault. In training, one million needed up to 5.4 GiB and 3 million 12.3 GiB |
| The same, with **3 million or more** | Not more splats | Measured in one place: 3 to 6 million gained 0.04 dB and looked slightly closer to the photos (LPIPS 0.571 to 0.557) |
| Thin bars or fences are missing | Nothing yet | Measured fault |
| Colours differ between areas | Keep `colour_per_photo` on. Colours cut off by the sun stay lost | Measured: +0.6 dB in one place |
| Double walls | The path is wrong there. Go to "The path" | Seen |
| Pale haze or thin discs in the air | Nothing yet | Known fault, not solved |
| Grey patches only in your viewer | Try another viewer. Some round after every layer | Measured |

## 7. Do not touch

`gyro`, `gravity`, `flow`, `return_links`, `sky_free_links`, `split_tracks`, `turned_check`, `mask_check`, `size_block_s`, `gyro_check_deg`, `gyro_everywhere`, `gyro_far_deg`, `lens_distance_mm`. Each repairs a fault we have seen. Switching one off may turn a fail into a pass without a better path.

## 8. Before the user shares anything

People are painted out of the splat, not out of `out/work`, `out/places`, `out/splat/look` and `result.html`. Share only `splat.ply` and `sky.png`, and look at them first.
