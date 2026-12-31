# What was tested

December 2026. One computer with an RTX 5090 (32 GB). The programs were told to use at most 7.4 GiB of the card. **No real 8 GB card has been tried.**

Words: a **step** is the distance walked in one second. **Kept-back pairs** are pictures of the same spot from different visits that the solve never used; the number says how many fit the finished path. **dB** (PSNR) and **LPIPS** compare the splat with photos that were not trained on; higher dB and lower LPIPS are better.

## Spherical SIFT against ordinary SIFT

The default points since 30 December are spherical SIFT on the graphics card (`descriptor=sphere_cuda`). Before, they were OpenCV SIFT in twelve views (`descriptor=views_cpu`). Same videos, same seed:

| | twelve views | spherical SIFT |
|---|---|---|
| 1.9 min walk, `.insv`: verdict, kept-back pairs | pass, 222 of 225 | pass, 204 of 204 |
| the same: splat on 14 kept-out photos | 21.33 dB, LPIPS .532 | 21.29 dB, LPIPS .535 |
| the same walk as stitched MP4 | pass, 184 of 187 | pass, 175 of 175 |
| 6.6 min hard walk | **fail**, 240 of 248 | **fail** at the same place, 279 of 292 |
| Memory of the card for the points | none | 3.1 GiB |

**One limit was missed.** We had allowed one percentage point fewer kept-back pairs. On the hard walk it is 1.3 (96.8% and 95.5%). Each kind of points chooses its own pairs, so the two numbers are not from one test. On the same pairs, the two paths fail exactly the same ones: 240 of 248 fit with either path, and 279 of 292 with either path. We therefore kept the new default.

## Paths, from `.insv`

Solved with the OpenCV points in twelve views, unless the table says otherwise (`descriptor=views_cpu`), which were the default until 30 December.

| Walk | Verdict | Kept-back pairs that fit |
|---|---|---|
| 2.3 min, bright day | pass | 114 of 114 |
| 1.9 min, outdoors | pass | 222 of 225 |
| 4.0 min, dusk, some blur | warning: a weak place, one photo not placed, some masks refused | 23 of 25; with today's points 179 of 186 |
| 23.4 min * | warning; the first solve went wrong and was repeated by itself | 198 of 198 |
| 24.6 min, stairs, many people | warning: doubtful walking direction at 7 moments, some photos not placed | 619 of 619 |
| 24.9 min indoors, half of the photos blurred | warning with the present version: two strong pairs of neighbours lost hold, doubtful walking direction at 20 moments. An earlier version failed it: one photo turned 1.2 degrees wrongly | 2,287 of 2,306 with today's points; earlier 96% of 1,811 |
| 6.6 min hard walk with a weak place of two seconds | warning: a weak place (a fail before the rule below) | 240 of 248; with today's points 195 of 198 |

\* Solved before the two lens centres and the gyro check below were added.

**New walks on 30 December.** The program had not seen these walks. Each ran from the `.insv` file up to the path with today's defaults, and was compared with the path that our research code had made before, which we had accepted.

| Walk | Verdict | Kept-back pairs that fit | Distance to the accepted path, in steps: middle, most |
|---|---|---|---|
| 7.3 min, city square | pass | 519 of 527 | .05, .13 |
| 3.2 min, temple | warning: two weak links, doubtful walking direction at 5 moments | 79 of 79 | .003, .02 |
| 6.3 min, narrow old street | pass | 179 of 179 | .04, .09 |
| 8.2 min, art museum | warning: look-alike places (a fail before the two rules below) | 204 of 422 | .04, .17 |
| another walk through the same museum | **fail, though the path is right** | 479 of 776 | .04, .14 |

In the museum many parts look the same, the ceiling above all, so matches slip from one part to the next. Kept-back pairs with 120 matches or more fit in 101 of 103 cases, those with 40 to 50 only in 18 of 121 (counted on a second solve of this walk, .04 steps from the accepted path): most of these weak pairs were matched wrongly. A walk through a temple, where the same columns and panels repeat, was refused in the same way, with 641 of 2,430 pairs and a path within .2 steps of the accepted one. The two rules below now let the museum walk pass with a warning. The temple walk is still refused: we know no test yet that tells its right path from a wrong one.

- **Gyro check.** A tenth of the gyro is kept back and compared with the path. If a step is more than 3 degrees off, the path is solved again with the gyro everywhere. That happened in two walks and repaired both: in one, 159 pairs fitted before and 240 after.
- **Drift of the size.** Along a chain of neighbours the size of the path drifts. On the 4.0-minute walk at dusk, with spherical SIFT, the largest part was 1.33 times the smallest, and 132 of 1,059 links between places seen twice (12%) went against the first solve. Of two starts, one ended with a jump and failed. Now the drift is taken out of the chain before that solve (`drift_free_start`): 57 of 1,059 go against it. In this step the links between neighbours keep their full weight. A version without that let false links between look-alike places tear the path: the museum walk below came out with 4 jumps. Six solves, from three starts with two sets of kept-back pairs, had no jump and lay within .16 steps of each other at most. All six keep a warning, for one or two weak links and refused people masks. The 1.9-minute walk, the same as MP4 and the hard walk stayed the same, within .011 steps.
- **A weak place is not always a break.** The hard walk was refused for one place, at 4:47, where neighbouring photos lose hold of each other. But its path was right, within .05 steps of an accepted one. Such a place is now a warning if **all** of this holds: it is the only one and the camera does not jump; no pair of neighbours that lost hold there had 100 matches; at least three kept-back pairs start or end within 10 seconds on each side of it, and 90% of each side fit; the turn across it agrees with the gyro to 1 degree; and 90% of all kept-back pairs fit. We wrote the rule down before we tried it on wrong paths.
- **A second solve where a weak place has too few kept-back pairs.** A 15.1-minute walk was refused for one second, at 12:40, although its path was right: .01 steps from an accepted one at the median, .81 at most, at one other photo. Only one kept-back pair lay before that second, and the rule asks for three. If the number of pairs is all that is missing, the program now solves the walk again with **all** pairs around the place kept back and asks those. 139 of 140 before it and 174 of 178 after it fit, and the turn agrees with the gyro to .47 degrees: a warning. Run by hand on the hard walk above, the same test gives 45 of 47 and 48 of 53, just over the 90%. We then broke both walks on purpose at that place, 13 ways each: all 26 were refused. The closest was a turn of 1 degree: its pairs still fitted, and only the gyro refused it, so a smaller wrong turn there can stay unseen. The second solve took half an hour and 5.2 GB, and it runs only in this case.

  | Path | Places | Strongest pair that lost hold | Result |
  |---|---|---|---|
  | The hard walk, right | 1 | 48 matches | warning |
  | The hard walk, broken there on purpose in eight ways, from 1 step to 25% larger | 1 | 48 | fail, all eight |
  | Two solves of it, each broken in twenty ways, ten in the middle of the walk and ten there | 1 | 48 | fail, all forty |
  | Three wrong paths of other walks, refused before the rule too | 5, 5 and 14 | 290 to 1,467 | fail |
  | The 24.9-minute walk, solved by an earlier version, where one photo is turned wrongly | 1 | 105 and 115, in two solves | fail |

  The last one is the closest. In the two solves the turn there is 1.1 and 1.2 degrees off the gyro, and 6 of the 7 kept-back pairs after it fit. Each of three conditions refuses it, but none by much.
- **Links under a repeating ceiling.** In the museum walk 27 of 1,345 links between places seen twice went against the finished path, just over the limit of 2%, so the walk was refused. We drew 8 of them. In at least 6 both photos show the same room, but the turn of the link was off by 1 to 4 degrees. The likely cause is the ceiling: its cells are all alike, and matches can slip from one to the next. Such links now stay out before the solve (`leave_out_slipped_links`), with the test that the kept-back pairs already had: off by more than 3 degrees from what the links within 6 seconds say. The path is not asked, so a wrong path cannot be made to look clean. If more than a fifth would go, none goes. In the museum 48 links stay out, none goes against the path at the end, and it lies .04 steps from the accepted one (most .17), where it was .13 (.69).
- **A second look at the kept-back pairs.** If fewer than 90% fit and nothing else speaks against the path, the program asks only the pairs that others confirm: at least three within 6 seconds, and at least half of them, give the same turn to 1 degree. If at least 10 are confirmed, 90% of them fit, and 90% also among those that span any one moment, the result is a warning instead of a fail. It never acts where the path jumps or breaks. **The museum walk is the only one so far that it lets through:** 48% of all pairs fit, but 99% of the 86 confirmed ones. The temple walk stays refused: 88% of its confirmed pairs fit on the right path, 82% on a wrong one. The other walk through the museum stays refused too, although its path is right: 99% of its 314 confirmed pairs fit, but at the worst moment only 80%, where 7 to 9 pairs are too few to allow one wrong one.
  **Known limit: it cannot see a stretch where no pair is confirmed.** We moved a part of the finished museum path four steps aside, at every 15 seconds along the walk. The second look let 29 of 112 such paths through: parts of 30 to 120 seconds, all in two stretches with few or no confirmed pairs. This was the second look alone, not the whole check. So the warning now names the longest stretches, up to three of more than 30 seconds, in which no confirmed pair starts or ends. In this walk they are 0:00 to 2:42, 4:18 to 6:34 and 7:10 to 7:52, and all 29 parts lie wholly inside them. They cover 69% of this walk, so they say where an error could hide, not that there is one. No verdict changes.
- **Kept-back pairs that are not fit for a test.** The same dusk walk passes a colonnade with equal columns and windows. 186 of 206 kept-back pairs fit (90.3%; below 90% a walk fails), and with one lens centre and points from an earlier version 182, a fail. We drew the 20 that miss. In 13, matches had slipped to the next, equal window. In 7 the matches lie mostly in one patch of trees, which cannot fix a turn. So these pairs were wrong, not the path.
  Now a pair is left out if its own turn differs by more than 3 degrees from what the pairs within 6 seconds say. The path is not asked. If more than a fifth would go, none goes. The 90% stays.

  | Walk | Kept back: pairs, matches | Left out: pairs, matches | Fit before | Fit now |
  |---|---|---|---|---|
  | 4.0 min, dusk | 206, 31,917 | 20, 1,488 | 90.3% | 96.2% |
  | the same, twelve views | 147, 15,693 | 4, 208 | 95.9% | 97.2% |
  | 6.6 min, hard | 216, 29,946 | 21, 1,475 | 92.6% | 98.5% |
  | 1.9 min; the same as MP4; 2.3 min; 24.6 min | 204; 175; 170; 509 pairs | none | 100% | 100% |

  What must fail still fails: the hard walk, by its break (at that time; see the weak place above); the dusk path with a jump, by its jump (the kept-back pairs alone do not catch these two, with or without the rule); and each of seven solved paths that we broke on purpose, in the middle, by a turn of 10 or 2 degrees, by 3 steps or 1 step to the side, or by making the rest 1.3 times larger. On long walks, a shift of 1 step can pass: see [the table below](#one-walk-broken-on-purpose). The limit of 3 degrees was chosen on the dusk walk.
- **Two lens centres.** The last solve sets the lenses 32 mm apart. In the five walks tested with it, the size of the path stayed within 1.1%. If it changes by more than 2%, or the path gets worse, the program goes back to one centre and says so.
- **Less main memory in the solver.** All threads now add into one matrix instead of a copy each. The path must stay the same. Four single walks, old against new: at most 2.5e-10 steps apart on three of up to 12 minutes, .004 on one of 26 minutes, after a common shift, turn and size. On that one the solve needed 5.4 GB instead of 8.7. There, two solves with the old solver differ by .006. Every verdict stayed the same.
- **How firm is a path?** The blurred indoor walk came out several steps different from another random start (`path_seed`). A second start is the way to find out: see the guide for agents.

### One walk, broken on purpose

We took 16 solved paths of 14 walks that the program accepts and changed the second half of each in seven ways, without solving again. Then the whole check ran: kept-back pairs, jumps, and links against the path. A step is the way walked in one second.

| Second half of the walk | Tried | Refused | Let through |
|---|---|---|---|
| turned by 10 degrees | 16 | 16 | 0 |
| turned by 2 degrees | 16 | 16 | 0 |
| 5 steps aside | 16 | 16 | 0 |
| 3 steps aside | 16 | 16 | 0 |
| **1 step aside** | 16 | 12 | **4**: temple walks of 13, 23 (two solves) and 30 minutes |
| **10% larger** | 16 | 15 | **1**: the temple walk of 30 minutes |
| 30% larger | 16 | 16 | 0 |
| **All** | **112** | **107** | **5** |

All five got a pass, not a warning. They pass without the second look and without leaving out slipped links too. On the walk of 23 minutes, 98% of 3,439 kept-back pairs fit before the shift and after it, and only 16 of 10,427 links went against the shifted path (0.2%; the limit is 2%). So a pass does not prove a long walk to within one step. The closest one that was refused is the city square, moved by 1 step: 2.5% of its links went against it. Paths that were refused before we broke them are not counted: they would show nothing.

## Several walks of one place

Both pairs with spherical SIFT.

| | Two walks by a river, 4.9 and 6.5 min | Two walks at one building front, 26 and 4 min |
|---|---|---|
| What was run | The whole program, from the `.insv` files to one splat. It was stopped and started again several times | The poses of each walk and the join, from pictures, masks and points made before. No splat |
| Join | **pass** | **pass** |
| Links that agree with one placement; with the strongest other one | 102 of 105; 0 | 419 of 419; 0 |
| Kept-back pairs that fit (at least 90%) | 37 of 37 | 158 of 175, **just above the limit** |
| Most that a walk was bent (at most 1 step) | .32 steps | .12 steps |
| Lean between the walks (at most 1 degree) | .69 | .56 |
| Against a join of the same walks with ordinary SIFT | within .13 steps | within .21 steps |

In both, one of the walks had a warning of its own, so the verdict of the whole is a warning.

**Refused, as it should be:** two walks of different places, with the whole program. That run was before the rule below; since then the search was repeated with spherical SIFT on 7 pairs of walks of different places, and found no link in any (5 are needed). A walk that we tilted by 3 degrees was measured at 3.15 degrees; the limit is 1.

**The rule that places one walk in another.** A single walk cannot tell well how far away distant things are. So each point may miss by 6% of its distance and by what its own walk leaves open. Before this rule, the river pair was refused with spherical SIFT. Tested on saved cases, nearly all with ordinary SIFT, the flat 6% against this rule:

| Cases | Flat 6% | This rule |
|---|---|---|
| Two walks that belong together, 30 pairs | 27 placed rightly, 3 refused | 28 placed rightly, 2 refused |
| One minute of a walk against one minute of another, 586 | 464 right, 7 wrong | 471 right, 9 wrong |
| Only false links between places that look alike, 144 | 24 placed, all wrongly | 23 placed, all wrongly |

**What stops the wrong ones.** All 23 look-alike cases that this rule still put together lean by 1.4 to 4.2 degrees, so the check of the join refuses them. Pairs that belong together lean by .7 degrees at most. But the 23 overlap and come from the walks of one temple, and a look-alike that stands level would not be caught by this.

**What the check cannot see.** We moved one walk of a finished join along its main direction, without solving again, and scored the kept-back pairs. With a shift of 1 step, the way walked in a second, all pairs of three joins still fit: in open places, most of what the photos see is far away and hardly moves. With 5 steps, only 20 to 46% of the pairs of these three joins fit. In a fourth join, of two walks in an open square with 921 kept-back pairs, we tried more, with each walk in turn:

| One walk of the join | Pairs that still fit | Result |
|---|---|---|
| moved 1 or 2 steps, along or aside | 98 to 100% | not seen |
| moved 3 steps aside | 100% | not seen |
| moved 3 steps along | 84 and 87% | refused |
| moved 5 steps, along or aside | 53 to 77% | refused |
| 10% larger | 99 to 100% | not seen |
| 10% smaller | 99% | not seen |
| turned by 1 degree | 91 and 96% | not seen |
| moved 4 steps, in eight directions | 91 to 97% in the directions not seen | not seen in some, refused in the others |

So in an open place a pass does not prove a join to within four steps, one degree, or a tenth of its size. The reason is the limit: a pair fits if its error is below .5 degrees, and a shift of one step raised the median error there only from .04 to about .11.

Each walk is judged by its own kept-back pairs, and only by those that other pairs around them confirm: at least 3 found pairs within 6 seconds at both ends, and at least half of them, give the same turn between the walks to 1 degree. Two spots that look alike rarely agree so well. We fixed these limits before we looked at the confirmed pairs of the join of six walks.

| Right join | All pairs that fit | Result |
|---|---|---|
| museum, 2 walks | 80% of 337 | warning: many look-alikes; of the 172 confirmed pairs 99% fit |
| temple, 6 walks | 95% of 3,707 | pass |
| temple, 3 walks | 99.8% of 405 | pass |
| university, 4 walks | 97% of 1,591 | pass |
| house and its surroundings, 4 walks | 99% of 220 | warning: two weak places, and the fourth walk is hardly tested |
| a city hall and the streets around it, 5 walks | 88% of 5,848 | warning: many look-alikes; of the 4,920 confirmed pairs 99% fit |
| temple grounds, 4 walks | 230 of 230 | warning: the first walk is hardly tested |
| bridge, 2 walks | 37 of 37 | pass |
| campus, 2 walks | 95% of 114 | pass |
| large open place, 2 walks | 921 of 921 | pass |

The museum was then joined by one command from its two videos, with the program as it is now, up to the start of the splat; no splat was trained from it. The first walk alone fails, only by its share (56% of 779 pairs fit). The program named it and went on. 80% of 405 pairs between the walks fit, and all 211 confirmed ones: a warning. The path is right: at most .31 steps from the join we had checked before. 3.8 GB of main memory.

The city hall and the streets around it are the largest join so far: three walks of 30 minutes and two of about 2, 7,340 photos, 25.8 GB of main memory. Each walk passes alone. In the join all are within .13 steps of an older join at the median and .19 at most. The first walk alone was up to 1 step off in its last minutes, where it sees few places again; the join took that away. We ran the stages one by one from finished pictures and points, not the whole program from the videos, and trained no splat.

Then we moved one walk of each join on purpose, 86 ways per walk: by 1 to 10 steps in eight directions, turned by 1 to 180 degrees, a tenth larger or smaller. In the join of three walks the third has only 32 of the 405 pairs; counted over all walks together, none of its 86 moves was noticed, now all are. In the join of six, 453 of 516 moves are refused (323 before); the others are at most 3 steps, 2 degrees or a tenth in size. In the museum 171 of 172 are refused. In the join of four, 317 of 344 are refused (261 before); the others are at most 2 steps or 1 degree. In the join around the house all 258 moves of the first three walks are refused, and none of the fourth (see below). In the join of the city hall 392 of 430 are refused. Of the other 38, 9 are one of the first four walks moved by 1 step or turned by 1 degree; 29 are the short fifth walk, moved by up to 4 steps or made a tenth larger or smaller. On the bridge and the campus all are refused. In the large open place 92 of 172 are refused; a shift of up to 4 steps can stay unseen there.

**Known limit: a warning where a refusal would be right.** In the museum, the second walk turned by 1 degree on purpose gives only the warning about look-alikes: 91% of its 172 confirmed pairs still fit, just over the limit. Counted over all pairs (72% fit) it would be refused, but so would the right join (80%). In the join of four walks, the second one moved by 2 steps along its direction gives the same warning: 91% of its 1,339 confirmed pairs fit, and 89% of all pairs, so it was refused before. We did not move the 90% to catch these two. So after this warning, look at the splat where the walks meet.

**Known limit: a walk that is hardly tested.** In the join around the house, only 2 kept-back pairs tie the fourth walk to the others, and no other pairs confirm them. The join is right: all four walks lie within .02 steps of a join that we had accepted before, at the median, and .63 at most. But the check cannot show it for the fourth walk. Whatever we did to that walk on purpose, even a turn by 180 degrees, the result stayed the same warning, "hardly tested". So take this warning seriously and look where the walks meet.

In the join of the temple grounds the first walk had no confirmed pairs either, so we tested it by hand. It meets the second walk at one stretch and the fourth at another. We matched 359 pairs of photos there again, about a third of them not used in the solve: all fit, with a median error of .1 degrees. Placed by the pairs with only one of the two walks, the first walk moved by .2 or .3 steps at the median, .7 at most. The pictures show the same gate, steps and trees. This join too was made stage by stage from finished pictures and points, not by the whole program from the videos.

**`--join-doubtful`** goes on past a walk that failed only by a break. The join around the house, tried this way with the first walk as refused, gives a warning that names the walk and the second. A join of six walks with one wrong path in it is refused with the option too. In the join around the house the check was run on the finished join; the whole program was not run from the videos.

## Splats

| Walk | Splats | Photos not trained on | How it looks |
|---|---|---|---|
| 1.9 min, outdoors | 1,000,000 | 21.3 dB | buildings clear, near plants soft |
| 2.3 min, bright day | 1,000,000 | 21.7 dB | |
| 4.0 min, dusk | 1,000,000 | 21.3 dB | |
| 24.6 min, stairs, people | 1,000,000 | 18.0 dB | shapes right, people gone; leaves and near stone blurred |

Two lens centres gave .23 dB more than one on the 1.9-minute walk, and made a training step 18% slower.

**Structure loss, off by default.** The training can also compare structure (SSIM), not only colours. On the 1.9-minute walk that improved LPIPS from .531 to .504, on all 14 kept-out photos, with the same dB and 4.9 GiB of card memory. But training took 41% longer. A faster version of the loss saves about 15% of the time of each call, which was measured alone and not in a whole training. We had allowed 30% more time, so the loss stays a switch.

## Memory, limit 7.4 GiB

| Stage | 2 min | 25 min |
|---|---:|---:|
| People masks | 5.85 GiB | 5.89 GiB |
| Depth | 3.14 GiB | 3.14 GiB |
| Spherical SIFT | 3.14 GiB | 3.14 GiB |
| Surfaces matched between photos | 4.0 GiB | 5.0 GiB |
| First splats | 3.1 GiB | 5.1 GiB |
| Training, 1 million splats | 5.3 GiB | about 6 GiB |

Counted by the driver. What decides is how much detail the photos share, not the length. In a city place with much detail, 22 minutes long, the first splats needed 18.3 GB of main memory.

## Stitched video (MP4)

Compared with the path from the `.insv` of the same walk:

| | 1.8 min, 7680 wide | 5.2 min, 3840 wide |
|---|---:|---:|
| Verdict | pass | pass |
| Distance, median / most, in steps | .009 / .022 | .011 / .036 |
| Up, against the accelerometer | 4.6 degrees off; the result says it is not known | .4 degrees off |

Without a gyro, pictures are taken twelve times a second in fast turns. On a walk with turns of 250 to 450 degrees per second this left no break; without them there were 14.

## Behaviour

- **Stopped and started again:** a training killed at step 1,000 went on from there and ended with the same score.
- **An AI model followed the guide.** Claude Haiku 5.5, with this folder, one video and one request, reached a splat by itself in 35 minutes and reported the verdict rightly. One run.
- `python -m pytest tests` runs without a card. With one, it also compares the gradients of drawing photos one by one and together.

## Installed from nothing

30 and 31 December, 1.9-minute walk, 7.4 GiB limit. A fresh clone in an empty folder, installed by the README, with the network weights already on the computer:

| | Path | Kept-back pairs | Splat |
|---|---|---|---|
| `.insv`, without Docker | pass | 204 of 204 | 1,000,000, 21.2 dB on 7 photos |
| `.insv`, in Docker | pass | 204 of 204 | 1,000,000, 21.2 dB on 7 photos |
| stitched MP4 of the same walk, without Docker and **without the memory limit** | pass; up, turns and size not checked | 183 of 183 | 3,000,000, 22.4 dB on 7 photos |

CUDA toolkit on an RTX 5090: `setup`, `doctor` and the 7 card tests pass with 12.8. 12.0, the package of Ubuntu, does not know the card, and 13.5 does not build; for both, `doctor` says what to install.

The number of splats follows the memory of the card, so the MP4 run made three times as many. It needed 12.3 GiB of the card and 16 minutes. The scores of the two kinds of video come from different photos and are not a comparison of the videos. The Docker run was the last one: image built from nothing (6 minutes) with commit `0a5174f` of our working copy, then 19 minutes from `.insv` to splat. Since then these parts have changed: the check of the CUDA toolkit in `setup` and `doctor`, the second solve for a weak place, and `--join-doubtful`. With them, two walks of 4.9 and 6.5 minutes were solved, joined and checked in another fresh image, from finished pictures, points, masks and depth: the join passes, 37 of 37 pairs fit. No splat was trained in it. The run without Docker was made earlier the same day; its path, solved again with that commit, is the same as the one from Docker (0.000 steps apart).

## Tried and left out

- **A second look where many links between places seen twice go against the path.** The second look at the pairs that others confirm works where kept-back pairs miss. Used for such links too, it let a path pass that was one step off. Slipped links are taken out before the solve instead (`leave_out_slipped_links`).
- **Pairs that the gyro rules out, in the second look.** A walk of 16 minutes in a hall with three equal gallery levels is refused, though its path looks right: 63% of its 1,846 kept-back pairs fit. In 23 of its 471 confirmed pairs the two photos show opposite sides of the hall, half a turn off the gyro. Without those 23 all confirmed pairs fit, and the walk would get a warning. All 63 paths that we broke at chosen places stayed refused. But then we moved a part of the path to the next level at every 15 seconds of the walk, and 43 of 726 such paths came through with a warning: parts of 30 to 90 seconds with few or no confirmed pairs. So the idea is left out and the walk stays refused.
- **Asking only the well seen turns when the gyro does not fit.** An indoor walk of 14 minutes is stopped because its turns in the pictures are 1.04 degrees off the gyro; .6 are allowed. Its clock is right: 22 of the 46 turns rest on at least 60 agreeing points, and those are only .19 degrees off. We let the program go on with them. The path then broke at three places and failed, so the walk is out of reach either way, and the check stays as it is.
- **Joining past every failed walk on request.** Too wide: a walk with jumps, or with a break and missing pairs, would have come through too. Now a walk that fails only by its share of fitting pairs is joined by itself, and `--join-doubtful` allows only a break.
- **No correction of the drift of the size.** Its first version let false links tear a path, so we were ready to turn it off. With the full weight on the links between neighbours it holds, and it stays on. `--set drift_free_start=off` turns it off.

## Not tested

A real 8 GB card and every card but the RTX 5090. WSL. Frame rates other than 24. Another person's X5. Levelled exports of stitched videos. A splat with `stitch_mask_deg`. A set of known hard places (dark rooms, crowds, stairs) with the points that are now the default, except those named above.
