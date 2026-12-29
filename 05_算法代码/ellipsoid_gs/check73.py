"""验收后独立逐像元复算。只核验已封存的 E073 左视图，不产生候选。"""
import csv
from pathlib import Path
import sys
import cv2
import numpy as np
from archive73 import HOME, TABLE, HERE, CHALLENGE, sha, load, need
sys.path[:0] = [str(CHALLENGE), str(HERE.parent/'terrain_splat/src')]
import score333 as source
from terrain_splat.dual import stereo


def check(polar, run):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    lock = load(HOME/'predictions.json')
    need(sha(run/'predictions.json') == sha(HOME/'predictions.json'), 'seal')
    for path, digest in lock['files'].items():
        need(sha(run/path) == digest, path)
    raw = source.fields(polar/'run/inputs/A_30.npz', source.INPUT,
                        ('left','right','valid_left','valid_right'))
    crop = np.s_[408:793,326:1607]
    d0 = stereo(*[raw[k] for k in ('left','right','valid_left','valid_right')])[crop].astype(float)
    truth = source.fields(polar/'eval/A.npz', source.REFERENCE, ('q','depth_m','disparity_px'))
    t = truth['depth_m'][crop].astype(float)
    use = truth['q'][crop] & source.terrain()[crop] & np.isfinite(d0) & (d0 > 0)
    fine = use & (abs(625.3173359402946/d0-t) <= 1) & (abs(d0-truth['disparity_px'][crop]) <= 1)
    y,x = np.ogrid[408:793,326:1607]
    with (HOME/'trials.csv').open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    need(len(rows) == 57, 'table')
    for row in rows:
        method = row['method']
        if method == 'SGBM':
            z = 625.3173359402946/d0
            ok = np.isfinite(z)
        else:
            case,stage = TABLE[method]
            with np.load(run/case/(stage+'_view.npz'), allow_pickle=False) as data:
                z,a = data['z'].astype(float),data['alpha']
            ok = (a > 0) & (a <= 1) & np.isfinite(z) & (z > 0)
            if row['support'] == 'half':
                ok &= a >= .5
        main = use & (x >= 800) & (x < 1575)
        tops = (480,672) if row['band'] == 'rowpooled' else (int(row['band'][3:]),)
        main &= np.logical_or.reduce([(y >= start) & (y < start+64) for start in tops])
        both = main & fine
        edges = both[:,4:] & both[:,:-4]
        residual = z-t
        for key,mask,valid,e in [('main',main,ok,abs(residual)), ('fine',both,ok,abs(residual)),
                                ('x4f',edges,ok[:,4:] & ok[:,:-4],abs(residual[:,4:]-residual[:,:-4]))]:
            n = mask.sum()
            answered = e[mask & valid]
            missing = n-len(answered)
            bad = (answered > 1).sum()
            for k,v in dict(n=n,answered=len(answered),missing=missing,fail=bad+missing).items():
                need(int(row[key+'_'+k]) == v, (method,key,k))
            capped = 1000*(np.minimum(answered,1).sum()+missing)/n
            need(abs(capped-float(row[key+'_capped_mm'])) < 1.e-8, key)
            complete = row[key+'_complete_mae_mm']
            need((missing and not complete) or
                 (not missing and abs(1000*answered.mean()-float(complete)) < 1.e-8), key)
    print('57 rows checked: counts, complete and capped errors for main, fine and x4f')


if __name__ == '__main__':
    check(*map(Path,sys.argv[1:]))
