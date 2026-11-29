"""Stage 5, furniture: every piece's own SAM 3D model placed at its measured box and turned to its photos by
silhouette, recoloured from the photos, checked; linear objects built from measured lines.

    python -m dulleobang_ai.objects COMMAND [args]
"""
import argparse
import json
import sys

import cv2
import numpy as np

from .util import write_glb_multi


def main_lines_build():
    ap = argparse.ArgumentParser(); ap.add_argument('seg'); ap.add_argument('out'); ap.add_argument('out_json')
    ap.add_argument('--z0', type=float, default=0.9); ap.add_argument('--z1', type=float, default=1.95); ap.add_argument('--maxlen', type=float, default=6.0)
    ap.add_argument('--views', type=int, default=12); ap.add_argument('--drop', default=''); a = ap.parse_args()
    L = []
    for s in json.load(open(a.seg)):
        p, q = np.array(s['a']), np.array(s['b']); d = q - p; n = np.linalg.norm(d)
        if n > a.maxlen or n < 0.3 or s['views'] < a.views: continue
        if not (a.z0 < p[2] < a.z1 and a.z0 < q[2] < a.z1): continue
        if abs(d[2]) / n > 0.12: continue                                       # level runs only (risers are left to the scan)
        L.append(dict(p=p, q=q, d=d / n, r=s.get('r', 0.02), rgb=np.array(s.get('rgb', [90, 95, 100]), float), w=s['views'],
                      track=sum(1 for w in s['words'] if 'track' in w) > 0 and s['words'].count('lighting track') >= 1))
    L.sort(key=lambda s: -s['w']); out = []
    for s in L:
        dup = None
        for o in out:
            if abs(s['d'] @ o['d']) < np.cos(np.radians(5)): continue
            mid = (s['p'] + s['q']) / 2; off = mid - o['p']; perp = np.linalg.norm(off - (off @ o['d']) * o['d'])
            if perp > 1.5 * max(s['r'], o['r']) + 0.02: continue
            t = sorted([(s['p'] - o['p']) @ o['d'], (s['q'] - o['p']) @ o['d']]); T = sorted([0, (o['q'] - o['p']) @ o['d']])
            if t[1] < T[0] - 0.2 or t[0] > T[1] + 0.2: continue
            dup = o; break
        if dup is None:
            out.append(dict(s)); continue
        o = dup; ts = [0, (o['q'] - o['p']) @ o['d'], (s['p'] - o['p']) @ o['d'], (s['q'] - o['p']) @ o['d']]   # extend to the union
        t0, t1 = min(ts), max(ts); P0 = o['p']; o['p'], o['q'] = P0 + o['d'] * t0, P0 + o['d'] * t1
        wt = o['w'] + s['w']; o['r'] = (o['r'] * o['w'] + s['r'] * s['w']) / wt; o['rgb'] = (o['rgb'] * o['w'] + s['rgb'] * s['w']) / wt
        o['w'] = wt; o['track'] = o['track'] or s['track']
    print(f'{len(L)} plausible segments -> {len(out)} after merging duplicates')
    drop_ = {int(x) for x in a.drop.split(',') if x}
    out = [s_ for i_, s_ in enumerate(out) if i_ not in drop_]
    parts = []
    def prism(p, q, r, nseg):
        V, F = [], []; ax = q - p; ax /= np.linalg.norm(ax)
        u = np.cross(ax, [0, 0, 1.0]); u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-3 else np.array([1.0, 0, 0]); w = np.cross(ax, u)
        off = np.pi / 4 if nseg == 4 else 0
        for e in (p, q):
            for k in range(nseg):
                th = off + 2 * np.pi * k / nseg; V.append(e + r * (np.cos(th) * u + np.sin(th) * w))
        for k in range(nseg):
            a0, a1 = k, (k + 1) % nseg; F += [[a0, a0 + nseg, a1 + nseg], [a0, a1 + nseg, a1]]
        c = len(V); V += [p, q]
        for k in range(nseg):
            F += [[c, (k + 1) % nseg, k], [c + 1, nseg + k, nseg + (k + 1) % nseg]]
        return np.array(V, np.float32), np.array(F, np.int64)
    for s in out:
        r = float(np.clip(s['r'], 0.008, 0.09)); v, f = prism(s['p'], s['q'], r * (0.75 if s['track'] else 1.0), 4 if s['track'] else 16)
        im = np.zeros((8, 8, 3), np.uint8); im[:] = np.clip(s['rgb'], 0, 255)[::-1]; ok, buf = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        parts.append((v, f, np.full((len(v), 2), 0.5, np.float32), buf.tobytes()))
        print(f"  {'rail' if s['track'] else 'pipe'} {np.round(s['p'], 2)} -> {np.round(s['q'], 2)}  {np.linalg.norm(s['q'] - s['p']):.2f} m  r {r * 100:.1f} cm  rgb {np.round(s['rgb']).astype(int)}  {s['w']} photos")
    write_glb_multi(a.out, parts, mime='image/jpeg')
    json.dump([dict(a=s['p'].round(4).tolist(), b=s['q'].round(4).tolist(), r=round(float(s['r']), 4), rail=bool(s['track']), photos=int(s['w'])) for s in out], open(a.out_json, 'w'), indent=1)
    print('->', a.out)


COMMANDS = {'lines_build': main_lines_build}


def main():
    """python -m dulleobang_ai.objects COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
