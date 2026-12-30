# x5splat in Docker

Tested on 30 December 2026 with a walk of 1.9 minutes and the 7.4 GiB limit: from the `.insv` file to the splat, with the same path verdict and the same score as without Docker. The newest changes to the path were tested in the image up to the path only. On our computer the driver's libraries were passed in by hand, **not** through the NVIDIA Container Toolkit, so the line with `--gpus all` below is untested.

Needs: an NVIDIA card (RTX 20 or newer), its driver, Docker, and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). The image takes 8.4 GB of disk, and the weights 3.5 GB more. The first build takes about 10 minutes; after a change of the program, less than a minute.

```bash
docker build -f docker/Dockerfile -t x5splat .        # in the repository folder
mkdir -p ~/x5splat-cache
x5() { docker run --rm -it --gpus all --user "$(id -u):$(id -g)" -v ~/x5splat-cache:/cache -v "$PWD":/data x5splat "$@"; }
```

Then, in the folder with your video:

```bash
x5 x5splat setup                       # builds the parts for your card, shows the model terms
x5 hf auth login                       # SAM 3: only after Meta has given you access
x5 x5splat setup --accept-model-terms
x5 x5splat doctor
x5 x5splat run VIDEO.insv out
```

- `VIDEO.insv` and `out` must be in the folder where you call `x5`, or below it: the container sees no other. A link to a file elsewhere does not work.
- Without a terminal, for example from a script or an AI agent, leave out `-it`. The function `x5` lasts as long as the terminal; type it again in a new one.
- The network weights, your login and the parts built for your card stay in `~/x5splat-cache`, never in the image.
- **Do not upload the image.** It contains NVIDIA's CUDA compiler, which its terms do not let you pass on. Share the Dockerfile.
