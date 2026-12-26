"""Descriptive follow-up. No optimization, shifted images or alternative weights."""
from collections import Counter, defaultdict
from itertools import product
from math import fsum, sqrt
from verify import compare, export, read_all, require

METHODS = ['plane','stereo','prior','gs','inverse','joint','traditional','p_direct','p_gs','p_inverse']
TESTS = [('gs','prior'), ('p_gs','traditional'), ('p_gs','gs'), ('traditional','gs'),
         ('traditional','stereo'), ('prior','stereo'), ('p_gs','prior')]


def rows(data, kind='same', read='disc'):
    cfg, spots, edges, windows, _ = data
    require(METHODS == cfg['methods'], 'method order')
    for edge in edges:
        if edge['kind'] != kind:
            continue
        a, b = [spots[edge[k]] for k in ('a','b')]
        window = windows[edge['window']]
        z = dict(w=1/edge['d'], d=edge['d'], o=edge['o'], site=edge['window'], frame=edge['frame'],
                 beam=(a['spot'], b['spot']), angle=int(edge['bin15']), span=float(edge['distance_m']),
                 north=window['north'], east=window['east'], status=window['status'],
                 key_a=edge['a'], key_b=edge['b'])
        z['ok'] = all(s['common'][read+'_full'] and s['mm'] is not None for s in (a,b))
        require(all(s['common'][read+'_full'] == s['common6'][read+'_full'] for s in (a,b)),
                'domain identity specific to this release')
        if z['ok']:
            av, bv = [s['common'][read+'_m'] for s in (a,b)]
            z.update({name: y-x for name,x,y in zip(METHODS,av,bv,strict=True)})
            z.update(truth=(b['mm']-a['mm'])/1000,
                     clear=min(s['common']['clearance_m'] for s in (a,b)),
                     bias=window['chosen']['bias_px'], peak=window['chosen']['score'])
            for radius in ('3','6'):
                z['box'+radius] = all(s['pressure'][radius]['box_full'] for s in (a,b))
        yield z


def weighted(pool, fn=lambda z:1):
    return fsum(z['w'] * fn(z) for z in pool)


def saving(z, x, y, cap=5, change=0.):
    reference = z['truth']+change
    return min(cap, abs(z[y]-reference))-min(cap, abs(z[x]-reference))


def stats(pop, x, y, cap=5):
    cover = weighted(pop)
    gain = weighted(pop,lambda z:saving(z,x,y,cap))
    return dict(n=len(pop), mass=cover, gain_mm=1000*gain, per_mass_mm=1000*gain/cover if cover else None)


def scalar_diagnostics(data):
    out = []
    for kind, read in [('same','disc'),('same','point'),('cross','disc')]:
        pop = [z for z in rows(data,kind,read) if z['ok']]
        w = weighted(pop)
        for m in METHODS:
            bias = weighted(pop, lambda z:z[m]-z['truth'])/w
            mae = weighted(pop, lambda z:abs(z[m]-z['truth']))/w
            rmse = sqrt(weighted(pop, lambda z:(z[m]-z['truth'])**2)/w)
            for c in [1,5,20]:
                loss = weighted(pop,lambda z:min(c,abs(z[m]-z['truth'])))
                out.append(dict(kind=kind, read=read, method=m, cap=c, n=len(pop), coverage=w,
                                bias_m=bias, mae_m=mae, rmse_m=rmse, service_m=loss+c*(1-w),
                                known_m=loss, missing_budget_m=c*(1-w)))
    export('methods.csv',out)


def audit(data):
    raw = list(rows(data))
    pop = [z for z in raw if z['ok']]
    # Frozen weights include every original edge. No contribution on abstentions.
    nf = Counter(z['frame'] for z in raw)
    nsite = Counter(z['site'] for z in raw)
    no = Counter(z['o'] for z in raw)
    wtot = weighted(pop)
    degree = Counter(z[k] for z in pop for k in ('key_a','key_b'))
    frame = defaultdict(list)
    for z in pop:
        frame[z['frame']].append(z)

    def group(label, func, base):
        bags = defaultdict(list)
        for z in base:
            bags[func(z)].append(z)
        for key, bag in sorted(bags.items()):
            valid = [z for z in bag if z['ok']]
            yield dict(axis=label, level=key, original_n=len(bag), original_mass=weighted(bag),
                       sites=len({z['site'] for z in valid}), orbits=len({z['o'] for z in valid}),
                       **stats(valid,'gs','prior'),
                       trad_vs_prior_mm=1000*weighted(valid,lambda z:saving(z,'traditional','prior')),
                       trad_vs_stereo_mm=1000*weighted(valid,lambda z:saving(z,'traditional','stereo')),
                       trad_vs_gs_mm=1000*weighted(valid,lambda z:saving(z,'traditional','gs')),
                       pg_vs_trad_mm=1000*weighted(valid,lambda z:saving(z,'p_gs','traditional')),
                       pg_vs_gs_mm=1000*weighted(valid,lambda z:saving(z,'p_gs','gs')))

    parts = []
    for label, func in [
        ('beam', lambda z: '%d%d'%z['beam']),
        ('length_m', lambda z:'<40' if z['span']<40 else ('40..70' if z['span']<70 else '>=70')),
        ('bin15', lambda z:z['angle']),
        ('north_m', lambda z:10000*int(z['north']//10000)),
        ('east_m', lambda z:5000*int(z['east']//5000)),
        ('weight_denominator',lambda z:z['d']),
        ('orbit_size',lambda z:'<100' if no[z['o']]<100 else '>=100'),
        ('full_frame_edges',lambda z:nf[z['frame']]),
        ('full_window_edges',lambda z:nsite[z['site']]),
        ('status',lambda z:z['status']),
    ]:
        parts.extend(group(label,func,raw))
    for label, func in [
        ('true_abs_m',lambda z:'<1' if abs(z['truth'])<1 else '>=1'),
        ('true_rise_per_run',lambda z:'<0.1' if abs(z['truth'])<.1*z['span'] else '>=0.1'),
        ('clearance_m',lambda z:'<10' if z['clear']<10 else '>=10'),
        ('box3',lambda z:z['box3']), ('box6',lambda z:z['box6']),
        ('abs_chosen_bias_px',lambda z:'<2' if abs(z['bias'])<2 else '>=2'),
        ('chosen_peak',lambda z:'<0.7' if z['peak']<.7 else '>=0.7'),
        ('prior_abs_res_m',lambda z:'<1' if abs(z['prior']-z['truth'])<1 else
         ('1..5' if abs(z['prior']-z['truth'])<5 else '>=5')),
        ('cap_status_prior_gs',lambda z:''.join('H' if abs(z[m]-z['truth'])>=5 else 'L'
                                                for m in ('prior','gs'))),
        ('traditional_abs_vs_prior',lambda z:'larger' if abs(z['traditional'])>abs(z['prior']) else 'not_larger'),
        ('traditional_abs_vs_stereo',lambda z:'larger' if abs(z['traditional'])>abs(z['stereo']) else 'not_larger'),
        ('traditional_prior_alignment', lambda z:direction(z,'traditional','prior','prior','stereo')),
        ('traditional_res_stereo',lambda z:'<1' if abs(z['stereo']-z['truth'])<1 else
         ('1..5' if abs(z['stereo']-z['truth'])<5 else '>=5')),
        ('p_gs_changes_prior',lambda z:z['p_gs']!=z['prior']),
        ('gs_update',lambda z:'larger_abs' if abs(z['gs'])>abs(z['prior']) else 'not_larger'),
        ('gs_step_vs_prior_step',lambda z:direction(z,'gs','prior','prior','stereo')),
    ]:
        parts.extend(group(label,func,pop))
    export('strata_check.csv',parts)

    # Compare fixed contrasts by sign and size of updates. These are observations,
    # not regression coefficients, changes to measurements or new fitted weights.
    motions = []
    for x,b,y,c in [
        ('traditional','stereo','prior','stereo'),
        ('gs','prior','traditional','prior'),
        ('p_gs','prior','traditional','prior'),
        ('p_gs','prior','gs','prior'),
        ('gs','prior','prior','stereo'),
        ('p_gs','prior','p_direct','prior'),
        ('p_gs','prior','p_inverse','prior'),
        ('traditional','stereo','gs','stereo'),
        ('traditional','prior','prior','stereo')]:
        def dx(z):
            return z[x]-z[b]
        def dy(z):
            return z[y]-z[c]
        length = sqrt(weighted(pop,lambda z:dx(z)**2)*weighted(pop,lambda z:dy(z)**2))
        motions.append(dict(first=x+'-'+b,second=y+'-'+c,
                            first_mean_abs_mm=1e3*weighted(pop,lambda z:abs(dx(z)))/wtot,
                            second_mean_abs_mm=1e3*weighted(pop,lambda z:abs(dy(z)))/wtot,
                            first_exact_zero=weighted(pop,lambda z:dx(z)==0)/wtot,
                            same_sign=weighted(pop,lambda z:dx(z)*dy(z)>0)/wtot,
                            opposite=weighted(pop,lambda z:dx(z)*dy(z)<0)/wtot,
                            first_shrinks_abs=weighted(pop,lambda z:abs(z[x])<abs(z[b]))/wtot,
                            equal_step=weighted(pop,lambda z:dx(z)==dy(z))/wtot,
                            cosine=weighted(pop,lambda z:dx(z)*dy(z))/length if length else None))
    export('moves.csv',motions)
    children = defaultdict(set)
    bucket = Counter()
    for z in raw:
        key=()
        for field in ('o','site','frame','angle'):
            children[key].add(z[field])
            key += (z[field],)
        bucket[key] += 1
    for z in raw:
        key=()
        predicted=1
        for field in ('o','site','frame','angle'):
            predicted *= len(children[key])
            key += (z[field],)
        require(predicted*bucket[key] == z['d'], 'hierarchy disagrees')
    rank = incomplete = disconnected = 0
    for bag in frame.values():
        adj = defaultdict(set)
        for z in bag:
            u,v=z['key_a'],z['key_b']
            adj[u].add(v)
            adj[v].add(u)
        unseen=set(adj)
        n=len(unseen)
        parts=0
        while unseen:
            stack=[unseen.pop()]
            parts+=1
            while stack:
                for nxt in adj[stack.pop()] & unseen:
                    unseen.remove(nxt)
                    stack.append(nxt)
        rank += n-parts
        incomplete += n*(n-1)//2 != len(bag)
        disconnected += parts>1
    report = dict(evaluable_frames=len(frame),evaluable_windows=len({z['site'] for z in pop}),
                  distinct_used_spots=len(degree),max_degree=max(degree.values()),frame_graph_rank=rank,
                  incomplete_frames=incomplete,disconnected_frames=disconnected,
                  hierarchical_weights_checked=len(raw))
    points = [z for z in rows(data,'same','point') if z['ok']]
    disc_keys = {(z['key_a'],z['key_b']) for z in pop}
    overlap = [z for z in points if (z['key_a'],z['key_b']) in disc_keys]
    require(len(overlap) == len(pop), 'point vs disc')
    report['point_on_disc']={x+'-'+y:stats(overlap,x,y) for x,y in TESTS}
    report['edge_leverage']=[]
    for z in sorted(pop,key=lambda t:abs(t['w']*saving(t,'gs','prior')),reverse=True)[:10]:
        report['edge_leverage'].append(dict(frame=z['frame'],site=z['site'],
            pair=z['beam'],d=z['d'],span=z['span'], box3=z['box3'], box6=z['box6'],
            term_mm=1000*z['w']*saving(z,'gs','prior'),trad_vs_gs_mm=1000*z['w']*saving(z,'traditional','gs'),
            before_m=abs(z['truth']-z['prior']),after_m=abs(z['truth']-z['gs'])))
    pairs = {}
    pressure = []
    frame_out = []
    for x,y in TESTS:
        ident = x+'-'+y
        g = weighted(pop,lambda z:saving(z,x,y))
        ors = defaultdict(list)
        for f,bag in frame.items():
            val = weighted(bag,lambda z:saving(z,x,y))
            bound = weighted(bag,lambda z:min(5,abs(z[x]-z[y])))
            ors[bag[0]['o']].append((val,bound))
            frame_out.append(dict(pair=ident,frame=f,site=bag[0]['site'],n=len(bag),
                                  weight=weighted(bag), contribution_mm=val*1000))
        losses = [v for t in ors.values() for v,_ in t]
        # Whole-frame service withdrawal: keep denominator, both methods pay 5 m.
        one_low = g-sum(max([0]+[v for v,_ in vals]) for vals in ors.values())
        one_high = g-sum(min([0]+[v for v,_ in vals]) for vals in ors.values())
        # Arbitrary reference corruption on at most one frame in each orbit.
        lower = g-sum(max([0]+[v+b for v,b in vals]) for vals in ors.values())
        upper = g+sum(max([0]+[b-v for v,b in vals]) for vals in ors.values())
        pairs[ident]=dict(net_mm=g*1e3,uncapped_gain_mm=1e3*weighted(pop,lambda z:saving(z,x,y,float('inf'))),
                         gross_abs_mm=weighted(pop,lambda z:abs(saving(z,x,y)))*1000,
                         single_frame_withdraw_low_mm=1e3*(g-max([0]+losses)),
                         single_frame_withdraw_high_mm=1e3*(g-min([0]+losses)),
                         per_orbit_frame_withdraw_mm=[1e3*one_low,1e3*one_high],
                         per_orbit_frame_outer_mm=[1e3*lower,1e3*upper])
        for h in (.5,1.):
            # Every fixed vertex of the five-channel box. Full sweep retained.
            # No offset is chosen to modify the official estimates.
            for signs in product((-1,1),repeat=5):
                vals = [z['w']*saving(z,x,y,change=h*(signs[z['beam'][1]-1]-signs[z['beam'][0]-1]))
                        for z in pop]
                pressure.append(dict(pair=ident,h_m=h,pattern=''.join('p' if i>0 else 'n' for i in signs),
                                     gain_mm=1e3*fsum(vals)))
    export('channel_vertices.csv',pressure)
    # Record only largest positive and negative contributions. Never recompute a best model.
    report.update(pairs=pairs, frame_extremes={})
    for ident in pairs:
        t=sorted((z for z in frame_out if z['pair']==ident),key=lambda z:z['contribution_mm'])
        report['frame_extremes'][ident]=t[:2]+t[-2:]
    export('diagnostics.json',report)


def direction(z,x,y,q,r):
    value = (z[x]-z[y])*(z[q]-z[r])
    return 'same' if value>0 else 'opposite' if value<0 else 'zero'


if __name__ == '__main__':
    bundle = read_all()
    compare(bundle)
    scalar_diagnostics(bundle)
    audit(bundle)
