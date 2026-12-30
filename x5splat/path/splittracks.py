"""Tracks that hit a frame twice, cut at their weakest matches so that no track has two points of one frame. Used by stages.tracks when the switch split_tracks is on."""

import ctypes

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..build import load
from .solver import P, Tracks

D2 = np.radians
LIB = load("split")
INFO = {}


def own_error(r, e):
    """Error of every match against its link's own two-frame geometry, over the link's median: free of the path."""
    d = r.E[e]
    m = d["m"]
    a, b = r.ray[r.F(e[0])][m[:, 0]], r.ray[r.F(e[1])][m[:, 1]] @ d["R"].T
    t = d["t"] / (np.linalg.norm(d["t"]) + 1e-12)
    n = np.cross(a, b)
    v = abs(n @ t) / (np.sqrt((np.cross(t, a) ** 2).sum(1) + (np.cross(t, b) ** 2).sum(1)) + 1e-6)
    return v / (np.median(v) + 1e-9)


def tracks(r, edges, minlen=3, how="s"):
    A, B, V = [], [], []
    for e in edges:
        m = r.E[e]["m"]
        A.append(r.off[e[0]] + m[:, 0])
        B.append(r.off[e[1]] + m[:, 1])
        V.append(own_error(r, e))
    A, B, V = map(np.concatenate, (A, B, V))
    N = r.off[-1]
    lab = connected_components(coo_matrix((np.ones(len(A), np.int8), (A, B)), (N, N)), False)[1].astype(np.int64)
    f = np.unique(np.r_[A, B])
    im = np.searchsorted(r.off, f, side="right") - 1
    l = lab[f]
    o = np.lexsort((im, l))
    same = (l[o][1:] == l[o][:-1]) & (im[o][1:] == im[o][:-1])
    bad = np.unique(l[o][1:][same])
    c = np.isin(l, bad)
    back = np.zeros(len(f), bool)
    back[c] = True
    keep = np.ones(len(f), bool)
    if c.any():
        g = f[c]
        w = np.isin(lab[A], bad)
        a, b = np.searchsorted(g, A[w]), np.searchsorted(g, B[w])
        if how == "s":
            out, sup = np.zeros(len(g), np.int64), np.zeros(len(a), np.int32)
            a, b, v = (np.ascontiguousarray(x) for x in (a.astype(np.int64), b.astype(np.int64), V[w].astype(float)))
            im_ = np.ascontiguousarray(im[c], np.int32)
            LIB.split_tracks(ctypes.c_int64(len(g)), ctypes.c_int64(len(a)), P(a), P(b), P(v), P(im_), P(out), P(sup))
            l[c] = N + out
        else:
            n = np.bincount(np.r_[a, b], minlength=len(g))
            q = np.lexsort((-n, im[c], l[c]))
            first = np.r_[True, (l[c][q][1:] != l[c][q][:-1]) | (im[c][q][1:] != im[c][q][:-1])]
            k = np.zeros(len(g), bool)
            k[q[first]] = True
            keep[np.flatnonzero(c)[~k]] = False
    f, im, l, back = f[keep], im[keep], l[keep], back[keep]
    o = np.lexsort((im, l))
    f, im, l, back = f[o], im[o], l[o], back[o]
    c = np.unique(l, return_inverse=True, return_counts=True)
    k = c[2][c[1]] >= minlen
    f, im, l, back = f[k], im[k], l[k], back[k]
    n = np.unique(l, return_counts=True)[1]
    assert not ((l[1:] == l[:-1]) & (im[1:] == im[:-1])).any()
    T = Tracks(np.r_[0, np.cumsum(n)], im, r.ray[f], np.full(len(f), D2(0.05 if r.on.fine_correction else 0.06)), f)
    INFO.update(back=back, feat=f, lab=l)
    return T, len(bad)
