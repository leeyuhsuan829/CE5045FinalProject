"""MIAT A0 runtime. --simulate and --trace also work without hardware packages."""
import argparse
import sys
from engine import Controller


def trace(tick,k,event,x):
    print(f'{tick:05d} A{k}_{event} '+','.join(f'X{n}' for n in x))


class Simulation:
    """Scripted receptivities only; no image recognition or physical timing."""
    def __init__(self):
        self.R = dict(run=True,quit=False,valid=True,filters=True,manual=False,auto=True,
            corners=True,depth=True,point_ok=True,normal=True,area=True,detected=True,
            pair=False,enabled=True,due=True,updated=True,ruler=True,visible=True,
            window=True,change=True,threshold=True,touch=True,cover=False,preview=True,
            record=False,keys=True)
        self.frames = 0

    def action(self,s):
        r = self.R
        if s==111:
            self.corner = self.hand = self.finger = 0
        elif s==224:
            self.corner += 1
            r['more_corners'] = self.corner<4
        elif s==314:
            r['candidates'] = True
        elif s==324:
            r['candidates'] = False
        elif s==51:
            self.hand += 1
            r['hands'] = self.hand==1
        elif s==525:
            self.finger += 1
            r['fingers'] = self.finger<5
        elif s==64:
            self.frames += 1
            r['quit'] = True
        elif s==7:
            r['run'] = False


def main():
    parser = argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    parser.add_argument('--simulate',action='store_true')
    parser.add_argument('--trace',action='store_true')
    opt,rest = parser.parse_known_args()
    if opt.simulate:
        if rest:
            parser.error('Unexpected simulation arguments: '+' '.join(rest))
        dp = Simulation()
        reached = set()
        def audit(t,k,event,x):
            if event=='done':
                reached.add(k)
            if opt.trace:
                trace(t,k,event,x)
        machine = Controller(dp,audit)
        machine.cycle()
        print(f'SIMULATION: {len(reached)}/25 charts, {machine.scans} scans, '
              f'{dp.corner} corners, {dp.finger} fingers, run={dp.R["run"]}')
        return
    from datapath import Datapath
    from measure import launch
    sys.argv[1:] = rest
    launch('miat',Datapath,Controller,trace if opt.trace else None)


if __name__=='__main__':
    main()
