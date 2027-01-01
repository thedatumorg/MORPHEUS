#!/usr/bin/env python3
"""The points of the scalability experiments. Every point is its own synthetic dataset (generate_scalability_data.py).

  CLUSTERING (FASA vs MORPHEUS)   number sweep: L = 1,024, N = 10^3 ... 10^6 series;   length sweep: N = 1,000 series, L = 2^11, 2^13, 2^15, 2^17, 2^19
  DISTANCE   (SBD vs PM, 1-NN)    number sweep: L = 1,024, C = 10^3 ... 10^9 comparisons (q queries x n candidates);   length sweep: C = 100,000 (250 x 400), same five lengths

    python3 scalability_points.py clustering --list   # one line per point: name, n, L, q
    python3 scalability_points.py distance --list
"""
import argparse

BASE = "UWaveGestureLibraryZ"
LENGTH = 1024                                   # L of the number sweeps
N_VALUES = [10 ** e for e in range(3, 7)]       # clustering number sweep
LENGTHS = [2 ** k for k in range(11, 20, 2)]    # length sweeps: odd exponents (2L-1 = 2^(k+1)-1 is never prime)
N_FOR_LENGTH = 1000                             # clustering length sweep
COMPARISONS = [10 ** e for e in range(3, 10)]   # distance number sweep
C_FOR_LENGTH = 100000                           # distance length sweep
SMALL = 4000000                                 # --small: points with (n + q) * L at most this (a smoke test)


def point_name(base, n, L, queries=0):
    return "SYN_%s_n%d_L%d%s" % (base, n, L, "_q%d" % queries if queries else "")


def balanced_pair(C):
    """(q, n) with q * n = C, q <= n, and n / q as small as the divisors of C allow: 1e4 -> (100, 100), 1e3 -> (25, 40), 1e9 -> (31250, 32000)"""
    q = max(d for d in range(1, int(C ** 0.5) + 1) if C % d == 0)
    return q, C // q


def clustering_points():
    """[(n, L, 0)] number sweep then length sweep"""
    return [(n, LENGTH, 0) for n in N_VALUES] + [(N_FOR_LENGTH, L, 0) for L in LENGTHS]


def distance_points():
    """[(n candidates, L, q queries)] number sweep then length sweep"""
    out = [(n, LENGTH, q) for q, n in (balanced_pair(C) for C in COMPARISONS)]
    q, n = balanced_pair(C_FOR_LENGTH)
    return out + [(n, L, q) for L in LENGTHS]


def select(kind, small=False):
    pts = {"clustering": clustering_points, "distance": distance_points}
    rows = pts[kind]() if kind in pts else clustering_points() + distance_points()
    return [p for p in rows if not small or (p[0] + p[2]) * p[1] <= SMALL]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("clustering", "distance", "all"))
    ap.add_argument("--small", action="store_true", help="only the points with (n + q) * L <= %d (smoke test)" % SMALL)
    ap.add_argument("--list", action="store_true", help="one line per point instead of the comma-separated names")
    ap.add_argument("--base", default=BASE)
    args = ap.parse_args()
    rows = select(args.kind, args.small)
    if args.list:
        for n, L, q in rows:
            print("%-48s n=%-9d L=%-8d q=%d" % (point_name(args.base, n, L, q), n, L, q))
    else:
        print(",".join(point_name(args.base, n, L, q) for n, L, q in rows))


if __name__ == "__main__":
    main()
