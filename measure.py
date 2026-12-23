"""Shared, opt-in Linux benchmark. No hardware dependencies in this module."""
import argparse
import csv
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / 'results'


def rss():
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                return int(line.split()[1])/1024
    except OSError:
        pass
    return None


def temperature():
    try:
        return float(Path('/sys/class/thermal/thermal_zone0/temp').read_text())/1000
    except (OSError, ValueError):
        return None


def percentile(values, p):
    v = sorted(values)
    rank = (len(v)-1)*p
    lo = int(rank)
    return v[lo]+(rank-lo)*(v[min(lo+1,len(v)-1)]-v[lo])


def write_csv(path, rows):
    if rows:
        with path.open('w',encoding='utf-8-sig',newline='') as f:
            w = csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)


class Meter:
    def __init__(self, folder, version, scenario, target, discard, settings):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True,exist_ok=False)
        self.target = target
        self.discard = discard
        self.seen = self.invalid = self.skipped = self.resets = 0
        self.rows = []
        self.samples = []
        self.prev = self.begin = None
        self.meta = dict(version=version,scenario=scenario,target=target,discard=discard,
                         settings=settings,host=platform.node(),platform=platform.platform(),
                         python=platform.python_version(),cores=os.cpu_count() or 1,
                         started=datetime.now().astimezone().isoformat())
        self.save('in_progress')

    def save(self,status):
        self.meta['status'] = status
        (self.folder/'run.json').write_text(json.dumps(self.meta,indent=2,ensure_ascii=False),
                                            encoding='utf8')

    def sample(self,t):
        self.samples.append(dict(elapsed_s=round((t-self.begin)/1e9,6),
                                 rss_mib=rss(),temp_c=temperature()))

    def before(self):
        if self.seen>=self.discard and self.begin is None:
            self.cpu = time.process_time_ns()
            self.begin = time.perf_counter_ns()
            self.sample(self.begin)
        return time.perf_counter_ns()

    def after(self, dp, start, end, valid):
        if self.seen < self.discard:
            self.seen += int(valid)
            return
        if not valid:
            self.invalid += 1
            return
        number = int(dp.color.get_frame_number())
        gap = 0
        if self.prev is not None:
            gap = max(0,number-self.prev-1)
            self.resets += int(number<=self.prev)
        self.prev = number
        self.skipped += gap
        changes = [e['event'] for r,_,_,_,tr,_ in dp.outputs for e in tr]
        self.rows.append(dict(frame=len(self.rows)+1,color_id=number,id_gap=gap,
            elapsed_s=(end-self.begin)/1e9,cycle_ms=(end-start)/1e6,
            wait_ms=(dp.capture_ns-start)/1e6,process_ms=(end-dp.capture_ns)/1e6,
            hands=len(dp.assign),tracks=len(dp.outputs),calibrated=int(dp.projection is not None),
            hmm_calls=dp.hmm_calls,object_calls=dp.object_calls,down=changes.count('down'),
            up=changes.count('up'),key=dp.key,labels='|'.join(
                str(r.track_id)+'='+r.interaction_label for r,_,_,_,_,_ in dp.outputs)))
        if self.rows[-1]['elapsed_s']-self.samples[-1]['elapsed_s']>=1:
            self.sample(end)

    def finish(self,status):
        end = time.perf_counter_ns()
        cpu = time.process_time_ns()
        n = len(self.rows)
        self.meta.update(valid_frames=n,invalid_reads=self.invalid,id_gaps=self.skipped,
                         nonincreasing_ids=self.resets)
        if n:
            self.sample(end)
            seconds = (end-self.begin)/1e9
            cpu_pct = 100*(cpu-self.cpu)/(end-self.begin)
            self.meta.update(seconds=seconds,fps=n/seconds,cpu_pct=cpu_pct,
                             cpu_capacity_pct=cpu_pct/self.meta['cores'])
            for k in ('cycle_ms','wait_ms','process_ms','hands','tracks','calibrated'):
                values = [r[k] for r in self.rows]
                self.meta[k+'_mean'] = mean(values)
                if k.endswith('_ms'):
                    for p in (50,95,99):
                        self.meta[k+'_p'+str(p)] = percentile(values,p/100)
            for k in ('rss_mib','temp_c'):
                values = [r[k] for r in self.samples if r[k] is not None]
                self.meta[k+'_max'] = max(values,default=None)
                self.meta[k+'_mean'] = mean(values) if values else None
            for k in ('hmm_calls','object_calls','down','up'):
                self.meta[k] = sum(r[k] for r in self.rows)
            self.meta['control_keys'] = sum(r['key'] in map(ord,'pmrq') for r in self.rows)
            print(f"{self.meta['version']}  n={n}  FPS={n/seconds:.2f}  "
                  f"processing p95={self.meta['process_ms_p95']:.2f} ms  CPU={cpu_pct:.1f}%")
        write_csv(self.folder/'frames.csv',self.rows)
        write_csv(self.folder/'resources.csv',self.samples)
        self.save(status)
        write_csv(self.folder/'summary.csv',[{k:v for k,v in self.meta.items() if k!='settings'}])
        print('Results:',self.folder,flush=True)


def run(dp, cycle, meter=None, frames=0):
    status = 'interrupted'
    try:
        while dp.R['run'] and (not frames or dp.i<frames):
            if meter is None:
                cycle()
                continue
            previous = dp.i
            dp.hmm_calls = dp.object_calls = 0
            start = meter.before()
            cycle()
            end = time.perf_counter_ns()
            meter.after(dp,start,end,dp.i>previous)
            if len(meter.rows)>=meter.target:
                status = 'complete'
                break
    except Exception:
        status = 'error'
        raise
    finally:
        if meter:
            meter.finish(status)


def launch(version, factory, controller=None, trace=None):
    parser = argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    parser.add_argument('--bench',action='store_true')
    parser.add_argument('--frames',type=int,default=0)
    parser.add_argument('--discard',type=int,default=60)
    parser.add_argument('--scenario',default='desk')
    parser.add_argument('--out',type=Path,default=DEFAULT_DIR)
    options,rest = parser.parse_known_args()
    if min(options.frames,options.discard)<0:
        parser.error('Negative frame count')
    sys.argv[1:] = rest
    if version=='llm':
        import original_fast as helpers
        sys.argv.append('--no-http')
    else:
        import hmm_fast as helpers
    args = helpers.parse_args()
    if args.async_inference or getattr(args,'http',False):
        parser.error('Both variants run locally and synchronously without HTTP.')
    if options.bench and trace:
        parser.error('Do not use --trace while benchmarking.')
    dp = factory(args)
    cycle = controller(dp,trace).cycle if controller else dp.cycle
    try:
        dp.open()
        meter = None
        if options.bench:
            settings = {k:v for k,v in vars(args).items() if k not in ('no_http','http')}
            settings.update(actual_backend=dp.hand_backend)
            folder = options.out/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+version)
            meter = Meter(folder,version,options.scenario,options.frames or 600,
                          options.discard,settings)
            print(f'Warm-up {meter.discard} valid frames, measuring {meter.target}',flush=True)
        run(dp,cycle,meter,0 if meter else options.frames)
    except KeyboardInterrupt:
        print('Stopped')
    finally:
        dp.close()

