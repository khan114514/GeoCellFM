#!/usr/bin/env python
import argparse
from pathlib import Path

import anndata
import numpy as np
from scipy import sparse


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="datasets/scrna-norman/NormanWeissman2019_filtered.h5ad",
    )
    parser.add_argument(
        "--output",
        default="datasets/scrna-norman/log1p-hvg-top1k.h5ad",
    )
    parser.add_argument("--target_sum", type=float, default=1.0e4)
    parser.add_argument("--n_hvg", type=int, default=1000)
    return parser.parse_args()


def normalize_log1p(matrix, target_sum):
    if sparse.issparse(matrix):
        matrix = matrix.tocsr(copy=True).astype(np.float32)
        library = np.asarray(matrix.sum(axis=1)).ravel()
        scale = target_sum / np.clip(library, 1.0, None)
        matrix = sparse.diags(scale) @ matrix
        matrix.data = np.log1p(matrix.data)
        return matrix.tocsc()

    matrix = np.asarray(matrix, dtype=np.float32)
    library = matrix.sum(axis=1, keepdims=True)
    matrix = matrix * (target_sum / np.clip(library, 1.0, None))
    return np.log1p(matrix)


def compute_variance(matrix):
    if sparse.issparse(matrix):
        mean = np.asarray(matrix.mean(axis=0)).ravel()
        sq = matrix.copy()
        sq.data **= 2
        second = np.asarray(sq.mean(axis=0)).ravel()
        var = second - mean ** 2
        var[var < 0] = 0
        return var

    return np.asarray(matrix.var(axis=0)).ravel()


def main():
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(exist_ok=True, parents=True)

    adata = anndata.read_h5ad(input_path)
    matrix = normalize_log1p(adata.X, target_sum=args.target_sum)
    variances = compute_variance(matrix)
    keep = np.argsort(variances)[-args.n_hvg :]
    keep.sort()

    processed = anndata.AnnData(
        X=matrix[:, keep],
        obs=adata.obs.copy(),
        var=adata.var.iloc[keep].copy(),
        uns=adata.uns.copy(),
    )
    processed.uns["preprocessing"] = {
        "transform": "normalize_total_log1p",
        "target_sum": args.target_sum,
        "n_hvg": args.n_hvg,
    }
    processed.write_h5ad(output_path)
    print(f"Wrote {output_path} with shape {processed.shape}")


if __name__ == "__main__":
    main()
