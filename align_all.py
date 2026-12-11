"""Align the coordinate folders' TIFFs to the first Die and export them."""

from pathlib import Path
from shutil import copyfile

import cv2
import numpy as np

from golden_stack import estimate_shift, find_die_paths, read_die, write_tiff


def align_all(root: Path) -> None:
    paths = sorted(find_die_paths(root), key=lambda path: (
        tuple(map(int, path.parent.name.split('_'))), path.name
    ))
    if not paths:
        raise FileNotFoundError(f'No TIFF images found in coordinate folders under {root}')

    reference_path = paths[0]
    reference = read_die(reference_path)
    height, width = reference.shape
    output = root / 'img_all'
    output.mkdir(exist_ok=True)
    copyfile(reference_path, output / f'{reference_path.parent.name}_{reference_path.name}')
    print(f'Reference: {reference_path.relative_to(root)}', flush=True)

    for index, path in enumerate(paths[1:], start=2):
        moving = read_die(path)
        if moving.shape != reference.shape:
            raise ValueError(f'Expected image size {width}x{height}: {path}')

        dx, dy, response = estimate_shift(reference, moving)
        # Phase correlation gives reference-to-moving offsets for inverse sampling.
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        aligned = cv2.warpAffine(moving, matrix, (width, height),
                                 flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_REPLICATE)
        write_tiff(output / f'{path.parent.name}_{path.name}', aligned)
        print(f'[{index}/{len(paths)}] {path.parent.name} '
              f'dx={dx:+.3f} dy={dy:+.3f} response={response:.4f}', flush=True)


if __name__ == '__main__':
    align_all(Path(__file__).resolve().parent)
