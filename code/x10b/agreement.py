#!/usr/bin/env python3
"""Agreement and disagreement between pairs of frontier models (Supplementary Table S10).

For each pair of frontier models, from the second-run records:
  1. how often the two models give the same answer, and how often that shared answer is correct;
  2. when they disagree, how often each model is the one in error, and how often both are.
Reported for all case-steps and for the final step alone (the full case), each with a 95% interval
from the case bootstrap used throughout the paper (cases resampled with replacement, seed 20261102).

No model calls. Reads the cases and the second-run frontier records; uses the registered scorer
(code/s3/analyze2.py) only to load records and take each model's top option.

  PYTHONPATH=code/s3 python3 code/x10b/agreement.py --cases data/cases_s2.jsonl \
      --frontier data/frontier_openrouter_g2g.jsonl --out-dir check_x10b

Writes agreement_value.json and agreement_value.csv to --out-dir.
"""
import argparse
import itertools
import json
import os
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import analyze2 as A

FR = ['fable', 'astra', 'argon']
NAME = {'fable': 'Fable', 'astra': 'Astra', 'argon': 'Argon'}
SEED = 20261102


def load(cases_path, frontier_path):
    cases, order = A.load_cases(cases_path)
    ok, _ = A.latest_ok(frontier_path)
    rows = []
    for cid in order:
        c = cases[cid]
        for s in c['steps']:
            if s == '0' or s not in c['texts']:
                continue
            r = {'case': cid, 'step': s}
            for m in FR:
                rec = ok[(m, cid, s)]
                top = A.score(rec['probs'], c)['top'] if rec.get('probs') else rec['top_key']
                r[m] = top
                r[m + '_ok'] = top == c['correct']
            rows.append(r)
    return pd.DataFrame(rows), order


def stats(d, a, b):
    agree = (d[a] == d[b]).to_numpy()
    aok, bok = d[a + '_ok'].to_numpy(), d[b + '_ok'].to_numpy()
    dis = ~agree
    return {'n': len(d), 'agree_rate': agree.mean(),
            'shared_correct_if_agree': (aok & agree).sum() / max(agree.sum(), 1),
            'first_wrong_if_disagree': (~aok & dis).sum() / max(dis.sum(), 1),
            'second_wrong_if_disagree': (~bok & dis).sum() / max(dis.sum(), 1),
            'both_wrong_if_disagree': (~aok & ~bok & dis).sum() / max(dis.sum(), 1),
            'first_accuracy': aok.mean(), 'second_accuracy': bok.mean()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--cases', required=True)
    ap.add_argument('--frontier', required=True, help='second-run frontier records (frontier_openrouter_g2g.jsonl)')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--B', type=int, default=2000, help='case-bootstrap resamples (default 2000)')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    D, order = load(args.cases, args.frontier)
    print('case-steps', len(D), '| cases', D['case'].nunique(), '| final-step rows', int((D['step'] == 'final').sum()))
    rng = np.random.default_rng(SEED)
    case_ids = np.array(order)
    draws = [rng.choice(case_ids, size=len(case_ids), replace=True) for _ in range(args.B)]
    out = []
    for scope, d0 in (('all case-steps', D), ('final step', D[D['step'] == 'final'])):
        groups = {k: g for k, g in d0.groupby('case')}
        for a, b in itertools.combinations(FR, 2):
            est = stats(d0, a, b)
            boot = {k: [] for k in est}
            for dr in draws:
                db = pd.concat([groups[c] for c in dr if c in groups], ignore_index=True)
                for k, v in stats(db, a, b).items():
                    boot[k].append(v)
            rec = {'scope': scope, 'first': NAME[a], 'second': NAME[b]}
            for k, v in est.items():
                rec[k] = float(v)
                if k != 'n':
                    lo, hi = np.percentile(boot[k], [2.5, 97.5])
                    rec[k + '_lo'], rec[k + '_hi'] = float(lo), float(hi)
            out.append(rec)
    R = pd.DataFrame(out)

    def pct(r, k):
        return f"{100 * r[k]:.1f} ({100 * r[k + '_lo']:.1f} to {100 * r[k + '_hi']:.1f})"
    for scope in ('all case-steps', 'final step'):
        print('==', scope)
        for _, r in R[R['scope'] == scope].iterrows():
            print(f"  {r['first']}-{r['second']} (n={int(r['n'])}): agree {pct(r, 'agree_rate')} | shared answer correct if agree "
                  f"{pct(r, 'shared_correct_if_agree')} | if disagree: {r['first']} wrong {pct(r, 'first_wrong_if_disagree')}, "
                  f"{r['second']} wrong {pct(r, 'second_wrong_if_disagree')}, both wrong {pct(r, 'both_wrong_if_disagree')}")
    R.to_csv(os.path.join(args.out_dir, 'agreement_value.csv'), index=False)
    with open(os.path.join(args.out_dir, 'agreement_value.json'), 'w') as f:
        json.dump({'bootstrap': args.B, 'seed': SEED, 'rows': out}, f, indent=1)
    print(os.path.join(args.out_dir, 'agreement_value.csv'))


if __name__ == '__main__':
    main()
