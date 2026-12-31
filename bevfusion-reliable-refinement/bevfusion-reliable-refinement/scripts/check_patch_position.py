#!/usr/bin/env python3
"""Check that the refinement head reads the BEV map at the right place.

The test map holds its own address: every cell contains its row and its column.
Reading this map at a position must return exactly the position. The test needs
only PyTorch: no data, no checkpoint and no MMDetection3D installation.

Usage: python scripts/check_patch_position.py [path/to/transfusion_head.py]
"""

import ast
import sys
import textwrap
import warnings
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

LIMIT = 1e-6  # largest allowed error

# The upstream ``create_2D_grid`` calls ``torch.meshgrid`` without ``indexing``.
warnings.filterwarnings('ignore', message='torch.meshgrid')


def load_methods(path, names):
    """Take single methods out of the file without importing MMDetection3D."""
    source = Path(path).read_text(encoding='utf-8')
    methods = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name in names:
            code = ast.get_source_segment(source, node, padded=True)
            scope = {'torch': torch}
            exec(textwrap.dedent(code), scope)
            methods[node.name] = scope[node.name]
    missing = set(names) - set(methods)
    if missing:
        raise SystemExit(f'Not found in {path}: {sorted(missing)}')
    return methods


def read_patches(build_grid, bev_map, centers, radius):
    """Read the patches as ``forward_single`` does. Returns [B, C, N, K2]."""
    height, width = bev_map.shape[2:]
    head = SimpleNamespace(patch_radius=radius)
    return F.grid_sample(
        bev_map,
        build_grid(head, centers, height, width),
        mode='bilinear',
        padding_mode='zeros',
        align_corners=True,
    )


def main():
    default = Path(__file__).resolve().parents[1] / 'src/transfusion_head.py'
    path = sys.argv[1] if len(sys.argv) > 1 else default
    methods = load_methods(path, ['create_2D_grid', '_build_patch_grid'])
    build_grid = methods['_build_patch_grid']
    torch.manual_seed(0)
    worst = 0.0

    for height, width in [(180, 180), (120, 180)]:
        cells = methods['create_2D_grid'](None, height, width)
        cells = cells.permute(0, 2, 1).double()  # [1, 2, H * W]

        # 1. A proposal in the middle of a cell reads the features of this cell.
        features = torch.rand(1, 8, height, width, dtype=torch.float64)
        value = read_patches(build_grid, features, cells, radius=0)[..., 0]
        worst = max(worst, (value - features.flatten(2)).abs().max().item())

        # 2. At any place, the patch holds the addresses around the proposal.
        address = cells.reshape(1, 2, height, width)
        size = torch.tensor([height, width], dtype=torch.float64)[None, :, None]
        for radius in range(4):
            border = radius + 0.5
            centers = border + torch.rand(1, 2, 1000).double() * (size - 2 * border)
            steps = torch.arange(-radius, radius + 1, dtype=torch.float64)
            offsets = torch.cartesian_prod(steps, steps).T  # rows, columns
            expected = centers[..., None] + offsets[None, :, None, :]
            patch = read_patches(build_grid, address, centers, radius)
            worst = max(worst, (patch - expected).abs().max().item())

        example = torch.tensor([[[30.5], [120.5]]], dtype=torch.float64)
        row, col = read_patches(build_grid, address, example, 2).mean(-1).flatten()
        print(f'Map {height} x {width}: proposal at row 30.5, column 120.5; '
              f'patch read around row {row:.1f}, column {col:.1f}')

    if worst > LIMIT:
        raise SystemExit(f'FAIL: largest error {worst:.3g}')
    print(f'PASS: largest error {worst:.1e}')


if __name__ == '__main__':
    main()
