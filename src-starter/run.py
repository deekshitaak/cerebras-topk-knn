#!/usr/bin/env cs_python

import argparse
import json
import numpy as np

from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder
from reference import ALL_CASES, topk_reference


def get_case(case_arg):
    name_map = {
        "baseline": "baseline",
        "k_eq_1": "k=1",
        "k_large": "k=256",
        "uneven": "uneven",
        "all_equal": "all-equal",
        "duplicates": "duplicates",
    }
    target = name_map[case_arg]
    for maker in ALL_CASES:
        c = maker()
        if c["name"] == target:
            return c
    raise ValueError(f"Unknown case: {case_arg}")


def shard_D(D, P, rows_per_pe, d):
    total_pes = P * P
    padded_rows = total_pes * rows_per_pe
    padded = np.full((padded_rows, d), 1e10, dtype=np.float32)
    padded[: D.shape[0]] = D

    chunks = []
    for py in range(P):
        for px in range(P):
            pe_id = py * P + px
            start = pe_id * rows_per_pe
            end = start + rows_per_pe
            chunks.append(padded[start:end].ravel())

    return np.concatenate(chunks).astype(np.float32)


def host_merge(local_dist, local_idx, P, K, N):
    candidates = []
    for pe_id in range(P * P):
        for k in range(K):
            idx = int(local_idx[pe_id * K + k])
            if idx < N:
                candidates.append((float(local_dist[pe_id * K + k]), idx))

    candidates.sort(key=lambda x: (x[0], x[1]))
    top = candidates[:K]

    idx = np.array([x[1] for x in top], dtype=np.int32)
    dist = np.array([x[0] for x in top], dtype=np.float32)
    return idx, dist


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--cmaddr", default=None)
    args = parser.parse_args()

    case = get_case(args.case)

    D = case["D"].astype(np.float32)
    q = case["q"].astype(np.float32)
    K = int(case["K"])
    P = int(case["P"])
    N, d = D.shape

    with open(f"{args.name}/out.json", encoding="utf-8") as f:
        compile_data = json.load(f)

    rows_per_pe = int(compile_data["params"]["rows_per_pe"])

    runner = SdkRuntime(args.name, cmaddr=args.cmaddr)

    memcpy_dtype = MemcpyDataType.MEMCPY_32BIT
    memcpy_order = MemcpyOrder.ROW_MAJOR

    symbol_D = runner.get_id("D")
    symbol_q = runner.get_id("q")

    use_global = K <= 64

    if use_global:
        symbol_global_dist = runner.get_id("global_dist")
        symbol_global_idx = runner.get_id("global_idx")
    else:
        symbol_out_dist = runner.get_id("out_dist")
        symbol_out_idx = runner.get_id("out_idx")

    runner.load()
    runner.run()

    D_flat = shard_D(D, P, rows_per_pe, d)

    runner.memcpy_h2d(
        symbol_D, D_flat,
        0, 0, P, P,
        rows_per_pe * d,
        streaming=False,
        data_type=memcpy_dtype,
        nonblock=False,
        order=memcpy_order,
    )

    q_all = np.tile(q, P * P).astype(np.float32)

    runner.memcpy_h2d(
        symbol_q, q_all,
        0, 0, P, P,
        d,
        streaming=False,
        data_type=memcpy_dtype,
        nonblock=False,
        order=memcpy_order,
    )

    runner.launch("main", nonblock=False)

    if use_global:
        idx = np.zeros(K, dtype=np.int32)
        dist = np.zeros(K, dtype=np.float32)

        runner.memcpy_d2h(
            dist, symbol_global_dist,
            0, 0, 1, 1, K,
            streaming=False,
            data_type=memcpy_dtype,
            nonblock=False,
            order=memcpy_order,
        )

        runner.memcpy_d2h(
            idx, symbol_global_idx,
            0, 0, 1, 1, K,
            streaming=False,
            data_type=memcpy_dtype,
            nonblock=False,
            order=memcpy_order,
        )
    else:
        local_dist = np.zeros(P * P * K, dtype=np.float32)
        local_idx = np.zeros(P * P * K, dtype=np.int32)

        runner.memcpy_d2h(
            local_dist, symbol_out_dist,
            0, 0, P, P, K,
            streaming=False,
            data_type=memcpy_dtype,
            nonblock=False,
            order=memcpy_order,
        )

        runner.memcpy_d2h(
            local_idx, symbol_out_idx,
            0, 0, P, P, K,
            streaming=False,
            data_type=memcpy_dtype,
            nonblock=False,
            order=memcpy_order,
        )

        idx, dist = host_merge(local_dist, local_idx, P, K, N)

    runner.stop()

    ref_idx, ref_dist = topk_reference(D, q, K)

    np.testing.assert_array_equal(idx, ref_idx)
    np.testing.assert_allclose(dist, ref_dist, atol=1e-3, rtol=1e-3)

    print("indices:", idx.tolist())
    print("distances:", dist.tolist())
    print(f"PASS: {args.case}")


if __name__ == "__main__":
    main()