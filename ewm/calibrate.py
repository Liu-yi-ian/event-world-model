"""Thresholds of the on-demand V call, each fixed by what it means.

  mismatch    eps > 1: the F forecast of the present is no better than assuming nothing changed
              (eps is the forecast error relative to that copy baseline; set in PlanConfig)
  interaction b > 0.5: contact within the horizon is more likely than not (set in PlanConfig)
  advantage   a > e and near-tie gap < e, where e is F's typical scoring error for the difference
              between two candidates, taking V as the reference:
                e = median over candidate pairs (i, j) in a V-rescored shortlist of
                    |(J_F_i - J_F_j) - (J_V_i - J_V_j)|
              a > e: F claims an improvement over the current plan larger than its own error;
              gap < e: F cannot tell its top two candidates apart.
  review      at least one V call every 0.768 s (max_review in PlanConfig)

How often V is called is an outcome, not a target. e is measured on a validation run with
`--visual always`; that run's logged signals also give the call rate the rule would produce on
validation, which sets the period of the fixed-period comparison at the same rate.

  python -m ewm.calibrate VAL_RUN_DIR [MORE_SHARD_DIRS] --out thresholds.json
"""
import argparse, json
from pathlib import Path
import numpy as np
from .agent import PlanConfig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', type=Path, nargs='+', help='validation run directories (shards of one run)')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    p = PlanConfig()
    scenes = [json.loads(f.read_text())['decisions'] for r in a.runs for f in sorted(r.glob('seed_*.json'))]
    err = []
    for dec in scenes:
        for d in dec:
            if d.get('shortlist'):
                jf, jv = np.array(d['shortlist']['J_F']), np.array(d['shortlist']['J_V'])
                i, j = np.triu_indices(len(jf), 1)
                err.append(np.abs((jf[i] - jf[j]) - (jv[i] - jv[j])))
    err = np.concatenate(err)
    e = float(np.median(err))
    calls = total = 0
    for dec in scenes:   # the rule of Agent._should_refine replayed on the logged signals
        last = -1.
        for d in dec:
            total += 1
            s, now = d['trigger_values'], d['t']
            if s is None or now - last >= p.max_review - 1e-9 or s['eps'] > p.eps_threshold or s['adv'] > e \
                    or (s['interact'] > p.interact_threshold and s['gap'] < e):
                calls, last = calls + 1, now
    rate = calls / total
    every = max(1, int(round(1 / rate)))
    out = dict(source=[str(r.resolve()) for r in a.runs], scenes=len(scenes), decisions=total, candidate_pairs=len(err),
               F_scoring_error=round(e, 5), F_scoring_error_quartiles=np.round(np.percentile(err, [25, 75]), 5).tolist(),
               eps_threshold=p.eps_threshold, interact_threshold=p.interact_threshold, max_review=p.max_review,
               adv_threshold=round(e, 5), gap_threshold=round(e, 5),
               val_call_rate=round(rate, 4), periodic_every_decisions=every,
               periodic_period=round(every * p.replan, 4))
    print(json.dumps(out, indent=1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
