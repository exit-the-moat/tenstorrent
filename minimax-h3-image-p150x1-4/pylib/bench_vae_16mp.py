#!/usr/bin/env python3
"""Warm & cold 16 MP (4096x4096 = 441 tiles) 2D ViT Image VAE Decoder sweep on 1/2/4 Blackhole cards."""
import argparse, json, multiprocessing as mp, os, sys, time
import torch

sys.path.insert(0, "/work/pylib")
import ttnn
from h3img_vae_tt import ImgVitDecoderTT


def _worker(args):
    card_id, ntiles, batch_size, cache_dir, fidelity = args
    os.environ["TT_VISIBLE_DEVICES"] = str(card_id)
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), l1_small_size=32768)
    try:
        t0 = time.time()
        dec = ImgVitDecoderTT(dev, cache_dir, fast=True, fidelity=fidelity, batch_size=batch_size)
        t_load = time.time() - t0
        tiles = [torch.randn((24, 16, 16), dtype=torch.float32) for _ in range(ntiles)]
        # Warmup one batch (compiles kernels for this batch size)
        w_n = min(batch_size, ntiles)
        _ = dec.decode_tiles_batch(tiles[:w_n])
        if ntiles % batch_size != 0:
            _ = dec.decode_tiles_batch(tiles[: (ntiles % batch_size)])
        ttnn.synchronize_device(dev)
        # Timed warm full-image decode
        t1 = time.time()
        for s0 in range(0, ntiles, batch_size):
            _ = dec.decode_tiles_batch(tiles[s0 : s0 + batch_size])
        ttnn.synchronize_device(dev)
        t_warm = time.time() - t1
        return card_id, ntiles, round(t_load, 2), round(t_warm, 3)
    finally:
        ttnn.close_mesh_device(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="0")
    ap.add_argument("--tiles", type=int, default=441)
    ap.add_argument("--batches", default="4,8,16,32")
    ap.add_argument("--cache", default="/mnt/nvme/h3img/cache/vae_bf8")
    ap.add_argument("--fidelity", default="lofi")
    a = ap.parse_args()
    cards = [c.strip() for c in a.cards.split(",")]
    for B in [int(x) for x in a.batches.split(",")]:
        if len(cards) == 1:
            t0 = time.time()
            r = [_worker((cards[0], a.tiles, B, a.cache, a.fidelity))]
            wall = time.time() - t0
        else:
            shards = [len(range(i, a.tiles, len(cards))) for i in range(len(cards))]
            ctx = mp.get_context("spawn")
            t0 = time.time()
            with ctx.Pool(len(cards)) as pool:
                r = pool.map(_worker, [(cards[i], shards[i], B, a.cache, a.fidelity) for i in range(len(cards))])
            wall = time.time() - t0
        max_warm = max(x[3] for x in r)
        max_load = max(x[2] for x in r)
        print("VAE_16MP_SWEEP", json.dumps(dict(
            cards=cards, ncards=len(cards), tiles=a.tiles, batch=B,
            warm_s=round(max_warm, 3), load_s=round(max_load, 2),
            ms_per_tile=round(max_warm * 1000 / a.tiles, 2),
            per_card=r,
        )), flush=True)


if __name__ == "__main__":
    main()
