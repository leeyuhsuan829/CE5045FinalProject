"""Run balanced pairs on one device and summarize finished runs."""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from measure import DEFAULT_DIR, write_csv

SCRIPTS = {'llm':'pure_llm.py','miat':'miat.py'}
METRICS = ('fps','process_ms_mean','process_ms_p50','process_ms_p95','process_ms_p99',
           'cycle_ms_mean','cycle_ms_p95','wait_ms_mean','cpu_pct','cpu_capacity_pct',
           'rss_mib_mean','rss_mib_max','temp_c_mean','temp_c_max','invalid_reads',
           'id_gaps','nonincreasing_ids','hands_mean','tracks_mean','calibrated_mean',
           'hmm_calls','object_calls','down','up')


def summarize(folder):
    runs = []
    signature = None
    for f in sorted(folder.glob('*/run.json')):
        r = json.loads(f.read_text(encoding='utf8'))
        if r['status']!='complete' or r['valid_frames']!=r['target']:
            print('Excluded unfinished run',f.parent.name)
            continue
        if r['control_keys']:
            print('Excluded run with interactive controls',f.parent.name)
            continue
        sig = [r[k] for k in ('host','python','scenario','discard','target','settings')]
        if signature is None:
            signature = sig
        if signature!=sig:
            raise ValueError('Different device, settings or scenario: '+str(f))
        runs.append(dict(run=f.parent.name,**{k:v for k,v in r.items() if k!='settings'}))
    groups = {v:[r for r in runs if r['version']==v] for v in SCRIPTS}
    if not all(groups.values()):
        raise ValueError('Need at least one complete, unmodified run of each version')
    write_csv(folder/'runs.csv',runs)
    warnings = []
    if len(groups['miat'])!=len(groups['llm']):
        warnings.append('Unequal number of complete runs')
    for r in runs:
        if r['nonincreasing_ids']:
            warnings.append(r['run']+': camera frame sequence reset or repeated')
    for key,tol in [('hands_mean',.2),('tracks_mean',.2),('calibrated_mean',.05),
                    ('object_calls',0),('hmm_calls',max(1,.01*runs[0]['target'])),
                    ('temp_c_mean',5)]:
        vals = [r[key] for r in runs if r[key] is not None]
        if vals and max(vals)-min(vals)>tol:
            warnings.append('Review variation in '+key)
    if all(not r['hands_mean'] for r in runs):
        warnings.append('No visible hands: not a gesture workload')
    if all(not r['calibrated_mean'] for r in runs):
        warnings.append('No calibrated frames: not a touch workload')
    rows = []
    for metric in METRICS:
        row = dict(metric=metric)
        for v,items in groups.items():
            vals = [r[metric] for r in items if r[metric] is not None]
            row[v+'_n'] = len(vals)
            row[v+'_mean'] = mean(vals) if vals else None
            row[v+'_sd'] = stdev(vals) if len(vals)>1 else None
        a,b = row['llm_mean'],row['miat_mean']
        row['miat_minus_llm'] = b-a if None not in (a,b) else None
        row['change_pct'] = 100*(b-a)/a if a and b is not None else None
        rows.append(row)
    write_csv(folder/'comparison.csv',rows)
    fmt = lambda x: '—' if x is None else f'{x:.3f}'
    text = ['# Raspberry Pi 量測比較','',f"情境 {runs[0]['scenario']}，每輪 {runs[0]['target']} 個有效幀。",
            f"LLM 共 {len(groups['llm'])} 輪，MIAT 共 {len(groups['miat'])} 輪。變化率以 LLM 為基準。",'',
            *['- '+msg for msg in warnings],'',
            '| 指標 | LLM 平均 | MIAT 平均 | 變化率 (%) |','|---|---:|---:|---:|']
    text += ['| '+r['metric']+' | '+' | '.join(fmt(r[k]) for k in ('llm_mean','miat_mean','change_pct'))+' |' for r in rows]
    (folder/'comparison.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    print('\n'.join(text[:14]))
    print('Reports:',folder.resolve())
    return rows


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--pairs',type=int,default=2)
    parser.add_argument('--frames',type=int,default=600)
    parser.add_argument('--discard',type=int,default=60)
    parser.add_argument('--pause',type=float,default=5)
    parser.add_argument('--scenario',default='desk')
    parser.add_argument('--out',type=Path,default=DEFAULT_DIR)
    parser.add_argument('--summarize',type=Path)
    parser.add_argument('--hand-backend',default='hailo',choices=['hailo','mediapipe','auto'])
    opt,rest = parser.parse_known_args()
    if opt.summarize:
        summarize(opt.summarize)
        return
    if opt.pairs<1 or opt.frames<1 or opt.discard<0 or opt.pause<0:
        parser.error('Invalid run lengths')
    if any(t.split('=')[0] in ('--record-output','--http','--trace','--simulate','--async-inference') for t in rest):
        parser.error('Use matching synchronous runs with no video output or tracing')
    folder = opt.out/('batch_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(parents=True)
    print('Batch:',folder.resolve(),flush=True)
    for i in range(opt.pairs):
        order = ['llm','miat'] if i%2==0 else ['miat','llm']
        for v in order:
            print(f'Pair {i+1}/{opt.pairs}  {v}',flush=True)
            cmd = [sys.executable,str(Path(__file__).with_name(SCRIPTS[v])),
                   '--bench','--frames',str(opt.frames),'--discard',str(opt.discard),
                   '--out',str(folder),'--scenario',opt.scenario,'--hand-backend',opt.hand_backend,*rest]
            before = set(folder.glob('*/run.json'))
            subprocess.run(cmd,check=True)
            new = set(folder.glob('*/run.json'))-before
            if len(new)!=1 or json.loads(new.pop().read_text(encoding='utf8'))['status']!='complete':
                raise SystemExit('Batch stopped before the required frame count')
            if opt.pause and not (i==opt.pairs-1 and v==order[-1]):
                time.sleep(opt.pause)
    summarize(folder)


if __name__=='__main__':
    main()

