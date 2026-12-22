"""NeuroSpike companion experiment. Run with Python 3.10+."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import csv
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

T = 24
ROOT = Path(__file__).resolve().parent

def encode(x, seed, noise=0):
    rng = np.random.default_rng(seed)
    p = x * (1-noise) + noise * .5
    return (rng.random((T, *x.shape)) < p).astype(float)

def reservoir(events, weights, adaptive):
    v = a = total = 0.
    features, counts = [], []
    for frame in events:
        v = .8*v + frame @ weights
        threshold = 1 + a
        spikes = (v >= threshold).astype(float)
        v -= threshold * spikes
        if adaptive:
            a = .85*a + .35*spikes
        total = total + spikes
        features.append(total)
        counts.append(total.sum(axis=1))
    return np.stack(features)/np.arange(1,T+1)[:,None,None], np.stack(counts)

def ridge(x, y):
    return np.linalg.solve(x.T@x + np.eye(x.shape[1]), x.T@np.eye(10)[y])

def decide(scores, margin):
    best = scores.argmax(2)
    top = np.partition(scores, -2, axis=2)
    ok = top[:,:,-1]-top[:,:,-2] >= margin
    stable = ok[1:] & ok[:-1] & (best[1:] == best[:-1])
    stable[:2] = False
    stable[-1] = True
    stop = stable.argmax(0)+1
    return best[stop,np.arange(len(stop))], stop

def calibrate(scores, y):
    floor = (scores[-1].argmax(1)==y).mean()-.01
    candidates = []
    for m in [0,.1,.2,.3,.4,.5,.6,.8,1.,np.inf]:
        pred, idx = decide(scores,m)
        if (pred==y).mean() >= floor:
            candidates.append((idx.mean(),m))
    return min(candidates)[1]

def run():
    x,y = load_digits(return_X_y=True)
    x /= 16
    train,test = train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=2026)
    train,val = train_test_split(train,test_size=.2,stratify=y[train],random_state=2027)
    np.savez(ROOT/'splits.npz',train=train,val=val,test=test)
    rows = []
    with (ROOT/'predictions.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow('seed noise model policy sample truth prediction steps hidden_spikes'.split())
        for seed in range(42,47):
            w = np.random.default_rng(seed).normal(0,.28,(64,192))
            tr,va = encode(x[train],seed+100),encode(x[val],seed+200)
            for adaptive in (False,True):
                name = 'ALIF' if adaptive else 'LIF'
                h,_ = reservoir(tr,w,adaptive)
                readout = ridge(h[[5,11,17,23]].reshape(-1,192),np.tile(y[train],4))
                margin = calibrate(reservoir(va,w,adaptive)[0]@readout,y[val])
                for noise in (0,.1,.25):
                    ev = encode(x[test],seed+300,noise)
                    ht,counts = reservoir(ev,w,adaptive)
                    scores = ht@readout
                    for policy,m in [('full',np.inf),('early',margin)]:
                        pred,idx = decide(scores,m)
                        spikes = counts[idx,np.arange(len(test))]
                        rows.append([seed,noise,name,policy,m,(pred==y[test]).mean(),idx.mean()+1,spikes.mean()])
                        writer.writerows((seed,noise,name,policy,*r) for r in zip(test,y[test],pred,idx+1,spikes.astype(int)))
    with (ROOT/'results.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow('seed noise model policy margin accuracy steps hidden_spikes'.split())
        writer.writerows(rows)
    from report import render
    render()

if __name__ == '__main__':
    run()
