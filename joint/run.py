"""Serial complete-budget execution, validation-only gate, conditional confirmation."""
import json
import os
import subprocess
import sys
from pathlib import Path
from joint.runtime import ROOT,json_write
from joint.assess import assess


def run(variant,seed=42,leave=None):
    name=variant+'_s'+str(seed)+('_leave_'+leave if leave else '')
    folder=ROOT/'checkpoints'/name
    complete=folder/'complete.json'
    if not complete.exists():
        command=[sys.executable,'-u','-m','joint.train','--variant',variant,'--seed',str(seed)]
        if leave:command+=['--leave',leave]
        with (ROOT/'logs'/(name+'.log')).open('a') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    state=json.loads(complete.read_text())
    if state['step']!=60000 or state['smoke']:raise ValueError('Incomplete experiment')
    return state


def gate(candidate,control):
    a=candidate['best_metrics'];b=control['best_metrics']
    delta={key:a[key]['psnr']-b[key]['psnr'] for key in a}
    families=[delta['UIEB'],delta['LSUI'],delta['UFO'],.5*(delta['EUVP-s']+delta['EUVP-d'])]
    passed=(sum(families)/4>=.1 and sum(v>0 for v in families)>=3 and min(delta.values())>=-.05 and
            all(a[k]['ssim']-b[k]['ssim']>=-.0005 and a[k]['deltae00']<=b[k]['deltae00']*1.01 for k in a))
    return dict(passed=passed,macro_delta=sum(families)/4,dataset_delta=delta)


def main():
    import fcntl
    os.chdir(ROOT);(ROOT/'logs').mkdir(exist_ok=True)
    with (ROOT/'logs/queue.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stages={variant:run(variant) for variant in ('J0','J1','J2','J3')}
        gates={name:gate(stages[name],stages['J0' if name=='J1' else 'J1']) for name in ('J1','J2','J3')}
        for name in stages:
            subprocess.run([sys.executable,'-u','-m','joint.diagnose','--run',str(ROOT/'checkpoints'/(name+'_s42'))],check=True)
        reviews={name:assess(name,'J0' if name=='J1' else 'J1') for name in gates}
        eligible=[name for name,value in gates.items() if value['passed'] and reviews[name]['passed']]
        selected=max(eligible,key=lambda k:gates[k]['macro_delta']) if eligible else None
        # J3's specific contribution additionally requires outperforming general output consistency.
        if selected=='J3' and stages['J3']['best']<=stages['J2']['best']:
            selected='J2' if 'J2' in eligible else None
        json_write(ROOT/'results/advancement.json',dict(gates=gates,validation_reviews=reviews,selected=selected,
                    note='Validation-only screening. Stability and tail metrics remain required for a positive research claim.'))
        for name in stages:
            subprocess.run([sys.executable,'-u','-m','joint.test',str(ROOT/'checkpoints'/(name+'_s42'))],check=True)
        if selected:
            control='J0' if selected=='J1' else 'J1'
            for seed in (123,2026):
                for name in (control,selected):
                    run(name,seed)
                    subprocess.run([sys.executable,'-u','-m','joint.test',str(ROOT/'checkpoints'/(name+'_s'+str(seed)))],check=True)
            for leave in ('UIEB','LSUI','UFO','EUVP'):
                for name in (control,selected):
                    run(name,42,leave)
                    subprocess.run([sys.executable,'-u','-m','joint.test',str(ROOT/'checkpoints'/(name+'_s42_leave_'+leave))],check=True)
        json_write(ROOT/'results/queue_complete.json',dict(first_stage_complete=True,selected=selected,
                    followup='Conditional scale/task/mechanism phases require the stability and quality review.'))


if __name__=='__main__':main()
