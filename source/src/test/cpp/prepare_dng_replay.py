"""Export an existing fixed-ISO DNG pair to the native test's RAW16 replay format."""

import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
import rawpy
import tifffile


def rationals(tag):
    pair = tag.value
    return [Fraction(n, d) for n, d in zip(pair[::2], pair[1::2])]


def read(path):
    with tifffile.TiffFile(path) as dng, rawpy.imread(str(path)) as raw:
        pages = [dng.pages[0], *(dng.pages[0].pages or [])]
        page = next(p for p in pages if 33422 in p.tags)
        if tuple(page.tags[33421].value) != (2, 2):
            raise ValueError(f"Expected a 2×2 Bayer pattern in {path}")
        cfa = tuple(page.tags[50710].value[i] for i in page.tags[33422].value)
        pixels = np.array(raw.raw_image, dtype="<u2", order="C", copy=True)
        if pixels.shape != page.shape:
            raise ValueError(f"RAW and CFA tag geometry disagree in {path}")
        black = list(map(float, rationals(page.tags[50714])))
        if len(black) == 1:
            black *= 4
        if len(black) != 4:
            raise ValueError(f"Expected one or four black levels in {path}")
        time = round(rationals(dng.pages[0].tags[33434])[0] * 1_000_000_000)
        iso = dng.pages[0].tags[34855].value
        white = page.tags[50717].value
        neutral = page.tags.get(50728)
        gains = [1.0 / float(n) for n in rationals(neutral)] if neutral else [1.0] * 3
        noise = page.tags.get(51041)
        if noise and len(noise.value) == 6:
            noise = [noise.value[c * 2 + term] for c in cfa for term in range(2)]
        else:
            noise = [-1.0, 0.0] * 4
        height, width = pixels.shape
        return pixels, (width, height, 0, 0, *cfa), [width * 2, 2, white, time, iso, *black, *gains, *noise]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("long", type=Path)
    parser.add_argument("short", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frames = [read(args.long), read(args.short)]
    if frames[0][1] != frames[1][1] or frames[0][2][4] != frames[1][2][4]:
        raise ValueError("The two files need identical Bayer geometry and ISO")
    if frames[0][2][3] <= frames[1][2][3]:
        raise ValueError("Supply the long exposure first")
    args.output.mkdir(parents=True, exist_ok=True)
    for i, (pixels, _, _) in enumerate(frames):
        pixels.tofile(args.output / f"{i}.raw16")
    lines = [frames[0][1], *(frame[2] for frame in frames)]
    (args.output / "pair.txt").write_text("\n".join(" ".join(map(str, line)) for line in lines) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
