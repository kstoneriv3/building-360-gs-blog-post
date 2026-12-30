"""Builds the kernels for the graphics card once, at installation. Ends with an error only if something is missing that has no substitute."""

from ..splat import render
from . import card


def run():
    card.start()
    for kernel in (("project", "angular"), ("color", "batch_color"), ("seams", "seam_bounds")):
        render.kernel(*kernel, [])
    from gsplat.cuda import _wrapper

    _wrapper._make_lazy_cuda_obj("CameraModelType")  # gsplat builds its own part at the first use
    print(f"{card.memory():.1f} GiB on the card")
    try:
        from .sphere_sift import SphereSift

        SphereSift()
        print("Spherical SIFT for the card: ready")
    except (Exception, SystemExit) as e:
        print(
            f"WARNING: spherical SIFT cannot run on this card. The same points will be found on the processor, which is slower: {e or type(e).__name__}"
        )


if __name__ == "__main__":
    run()
