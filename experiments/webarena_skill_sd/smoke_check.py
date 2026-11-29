"""Smoke-test diagnostics for the Δs design (run with --dump_obs).

For each trial: reaction kinds, records, skills by type, and for info_lookup tasks whether
each reference answer string appeared (a) on any page the agent saw, (b) in any Δs detail
the writer read, (c) in any skill sentence. (b)/(a) is the coverage of the Δs detail.
Reference answers are used here for analysis only; no role ever sees them.

  WebArena/.venv/bin/python experiments/webarena_skill_sd/smoke_check.py --runs experiments/webarena_skill_sd/runs/smoke
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'WebArena/config_files_generation/test_webarena_lite.raw.json'


def norm(t):
    return ' '.join(re.sub(r'[^\w$.%/-]+', ' ', (t or '').lower()).split())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--show', type=int, default=4, help='sample records / skills printed per trial')
    args = p.parse_args()
    confs = {c['task_id']: c for c in json.loads(RAW.read_text())}
    cov = Counter()
    for f in sorted(args.runs.glob('*/*/results/*.json')):
        d = json.loads(f.read_text())
        kinds = Counter(b['kind'] for b in d.get('evidence_buffer', []))
        print(f"\n== {d['site']} task {d['task_id']} trial {d['trial']} ({d['task_type']}) success={d['success']} "
              f"end={d['end_reason']} steps={d['n_steps']} t={d.get('elapsed_seconds')}s")
        print(f"   reactions {dict(kinds)}  E_k={d['n_new_records']}  f_k={len(d['skills'])} {d['n_skills_by_type']} "
              f"dropped={d['n_dropped']} writer_calls={len(d['writer']['prompts'])} parse_fail={d['writer']['parse_failures']}")
        print(f"   counters {d['counters']}")
        for r in d['new_records'][:args.show]:
            print(f"   #{r['id']} [{r['key'][:60]}] {r['action'][:80]} -> {r['delta'][:300]}")
        for s in d['skills'][:args.show]:
            print(f"   skill {s['type']}: {s['text'][:200]}")
        if d['task_type'] != 'info_lookup':
            continue
        ra = confs[d['task_id']]['eval'].get('reference_answers') or {}
        answers = [str(x) for v in ra.values() for x in (v if isinstance(v, list) else [v])]
        answers = [a for a in answers if len(norm(a)) >= 2 and norm(a) != 'n/a']
        dump = f.parents[1] / 'obs_dump' / f"task_{d['task_id']:03d}_trial_{d['trial']}.json"
        pages = norm(' '.join(' '.join(pg) for pg in json.loads(dump.read_text())['pages'])) if dump.exists() else ''
        details = norm(' '.join(b['detail'] for b in d.get('evidence_buffer', [])))
        skills = norm(' '.join(s['text'] for s in d['skills']))
        for a in answers:
            na = norm(a)
            seen, inD, inS = na in pages, na in details, na in skills
            cov['answers'] += 1
            cov['on_pages'] += seen
            cov['in_detail_if_seen'] += seen and inD
            cov['in_skill_if_seen'] += seen and inS
            print(f"   answer {a!r}: on pages={seen} in Δs detail={inD} in skills={inS}")
    if cov['answers']:
        print(f"\nANSWER COVERAGE: {cov['on_pages']}/{cov['answers']} answers appeared on a page the agent saw; "
              f"of those, {cov['in_detail_if_seen']} reached a Δs detail and {cov['in_skill_if_seen']} a skill.")


if __name__ == '__main__':
    main()
