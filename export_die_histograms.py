"""Export a full grayscale histogram at every coordinate of the corrected stack."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from golden_bias_corrected import correct_die
from golden_stack import read_die


BLOCK = 16384
HEADER = ('row,col,' + ','.join(map(str, range(256))) + '\n').encode('ascii')


def encode_block(stack, start, stop, width, coordinates, count_tokens):
    size = stop - start
    keys = stack[:, start:stop].astype(np.int32)
    keys += (256 * np.arange(size, dtype=np.int32))[None, :]
    counts = np.bincount(keys.ravel(), minlength=size * 256).reshape(size, 256)
    if np.any(counts.sum(axis=1) != len(stack)):
        raise RuntimeError(f'Histogram count mismatch at block starting at {start}')

    indices = np.arange(start, stop)
    digits = coordinates.shape[1]
    records = np.empty((size, 2 * digits + 770), np.uint8)
    records[:, :digits] = coordinates[indices // width]
    records[:, digits] = ord(',')
    records[:, digits + 1:2 * digits + 1] = coordinates[indices % width]
    records[:, 2 * digits + 1:-1] = count_tokens[counts].reshape(size, 768)
    records[:, -1] = ord('\n')
    return records.tobytes().replace(b' ', b'')


def export_csv(images, output, workers):
    dies, height, width = images.shape
    pixels = height * width
    digits = len(str(max(height, width) - 1))
    coordinates = np.frombuffer(''.join(f'{i:{digits}d}' for i in range(max(height, width)))
                                .encode('ascii'), np.uint8).reshape(-1, digits)
    count_tokens = np.frombuffer(''.join(f',{i:2d}' for i in range(dies + 1))
                                 .encode('ascii'), np.uint8).reshape(-1, 3)
    stack = images.reshape(dies, pixels)
    starts = range(0, pixels, BLOCK)
    offsets = []
    partial = output.with_suffix(output.suffix + '.part')
    if output.exists():
        raise FileExistsError(output)

    def calculate(start):
        return encode_block(stack, start, min(start + BLOCK, pixels), width, coordinates, count_tokens)

    with partial.open('xb') as stream, ThreadPoolExecutor(max_workers=workers) as pool:
        stream.write(HEADER)
        for start, block in zip(starts, pool.map(calculate, starts, buffersize=workers * 2)):
            offsets.append(stream.tell())
            stream.write(block)
            if len(offsets) % 128 == 0 or len(offsets) == len(starts):
                print(f'Wrote {min(start + BLOCK, pixels):,}/{pixels:,} rows', flush=True)

    with partial.open('rb') as stream:
        assert stream.readline() == HEADER
        for index in sorted({0, min(pixels - 1, 10 * width + 10), pixels // 2, pixels - 1}):
            block, skip = divmod(index, BLOCK)
            stream.seek(offsets[block])
            for _ in range(skip):
                stream.readline()
            line = stream.readline()
            fields = list(map(int, line.split(b',')))
            assert tuple(fields[:2]) == divmod(index, width)
            np.testing.assert_array_equal(fields[2:], np.bincount(stack[:, index], minlength=256))
            if index == pixels - 1:
                assert stream.read(1) == b''
    partial.rename(output)
    print(f'Verified {pixels:,} rows and 258 columns. {output.stat().st_size:,} bytes.', flush=True)


def run(input_dir, output, workers):
    paths = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in ('.tif', '.tiff'))
    if len(paths) != 46:
        raise ValueError(f'Expected 46 aligned Die, found {len(paths)}')
    cv2.setNumThreads(3)
    images = np.stack([read_die(path) for path in paths])
    _, height, width = images.shape
    ref = np.empty((height, width), np.float32)
    for y in range(0, height, 128):
        rows = slice(y, y + 128)
        ref[rows] = np.median(images[:, rows], axis=0)
    for frame in images:
        frame[:] = np.clip(np.floor(correct_die(frame, ref) + 0.5), 0, 255)
    print(f'Prepared {len(images)} corrected byte Die; using {workers} histogram threads', flush=True)
    export_csv(images, output, workers)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path(__file__).resolve().parent / 'img_all')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    run(args.input, args.output, args.workers)
