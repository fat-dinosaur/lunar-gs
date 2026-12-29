"""Intersect three frozen photo poses with the two light tests. No refitting."""
from audit import (HERE, REC, ROOT, argparse, arrays, calibrate, checked, count, json,
                   largest, load, np, Path, reference, require)
from layers import cross_station, in_light


def run(polar, init):
    scores = load(REC/'E042/scores.json')['B']
    frozen = checked(polar/'eval/B.npz', scores['reference_sha256'])
    scans = checked(polar/'scans/B.xyz', scores['scan_sha256'])
    lock = load(REC/'E042/predictions.json')['views']['B_30']
    cam = checked(polar/'run/inputs/B_30.npz', lock['input_sha256'])
    vl, vr = arrays(cam, 'valid_left', 'valid_right')
    files = load(ROOT/'04_月球数据/polar/slice.json')
    digest = next(a['sha256'] for a in files if a['name'] == 'stereo.calibration')
    rig = calibrate(checked(polar/'raw/stereo.calibration', digest))
    _, q, z, flags, ranges = reference(scans, frozen, rig, vl, vr, scores)
    d = arrays(frozen, 'disparity_px')[0][q]
    views = {key: in_light(polar, init, key, q, z, d) for key in ('B_30', 'B_270')}
    a, b = views.values()
    both = np.isfinite(a[0]) & np.isfinite(b[0])
    same = both & (abs(a[2] - b[2]) <= 1.5)
    near = same & (a[0] < z - 1) & (b[0] < z - 1)
    strong = near & a[4][1] & b[4][1]
    require(count(strong) == load(HERE/'layers.json')['strong_both'], 'strong count')
    poses = ('30', '270', 'pooled')
    buffers = [cross_station(polar, rig[0], pose, unpooled=True) for pose in poses]
    cross, central = (np.stack([item[i][q] for item in buffers]) for i in (0, 1))
    del buffers
    support = (cross < z - 1) & (abs(cross - a[0]) <= .1) & (abs(cross - b[0]) <= .1)
    out = {'strong': count(strong), 'by_pose': {}}
    for pose, mask, layer in zip(poses, support, cross):
        out['by_pose'][pose] = dict(available=count(np.isfinite(layer)),
                                    nearer=count(layer < z - 1),
                                    near_support=count(mask & near),
                                    strong_support=count(mask & strong))
    agreement = support.all(axis=0) & strong
    low, _ = ranges[12]
    checks = dict(remain_both=(a[3] == 3) & (b[3] == 3),
                  sgbm_both_below_lower=(a[0] < low) & (b[0] < low),
                  sgbm_both_over1_below_lower=(a[0] < low - 1) & (b[0] < low - 1),
                  A_all_below_lower=(cross < low).all(axis=0), **flags)
    out['joint'] = dict(n=count(agreement), largest=largest(agreement, q),
                        **{k: count(agreement & test) for k, test in checks.items()})
    for key, (orig, updated, _, code, _, _) in views.items():
        new = (code == 1) & np.isfinite(orig)
        agree = abs(cross - orig) <= .1
        updated_agree = abs(cross - updated) <= .1
        repeated = same & agree.all(axis=0)
        repeated &= (abs(cross - a[0]) <= .1).all(axis=0) & (abs(cross - b[0]) <= .1).all(axis=0)
        tests = dict(joint=both, repeated_disparity=same, A_all_valid=np.isfinite(cross).all(axis=0),
                     A_all_sgbm=agree.all(axis=0), A_all_photo=updated_agree.all(axis=0),
                     both_sgbm_none_photo=repeated & ~updated_agree.any(axis=0))
        out[key] = dict(new=count(new), **{k: count(new & test) for k, test in tests.items()})
    out['pressure'] = pressure(agreement, central, frozen, q, z, a[0], b[0])
    return out


def pressure(agreement, central, frozen, q, z, a, b):
    """Look for a measured near point, not just membership in a wide z interval."""
    ok = (central < z - 1) & (abs(central - a) <= .1) & (abs(central - b) <= .1)
    same_pixel = agreement & ok.all(axis=0)
    report = dict(A_all_center=count(same_pixel), A_all_center_largest=largest(same_pixel, q))
    zleft = arrays(frozen, 'depth_m')[0]
    y, x = (v[agreement] for v in np.nonzero(q))
    for r in (1, 4, 12):
        dy, dx = np.mgrid[-r:r+1, -r:r+1]
        near = zleft[y[:, None] + dy.ravel(), x[:, None] + dx.ravel()]
        candidate = near < z[agreement, None] - 1
        for source in (a, b):
            candidate &= abs(near - source[agreement, None]) <= .1
        match = candidate.any(axis=1)
        joint = same_pixel.copy()
        joint[agreement] &= match
        report[str(r)] = dict(B_near=count(match), joint=count(joint), largest=largest(joint, q))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('polar', type=Path)
    parser.add_argument('init', type=Path)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    result = run(args.polar, args.init)
    dest = HERE/'intersection.json'
    if args.write:
        with dest.open('x', encoding='utf8', newline='\n') as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write('\n')
    else:
        require(result == load(dest), 'aggregate replay mismatch')
        print('Reproduced all intersections')
