"""Validation-only paired coverage and non-collapse review before confirmation."""
import json
from pathlib import Path
import numpy as np
from joint.runtime import ROOT


def read(path):
    return json.loads(Path(path).read_text())


def assess(candidate, control):
    def rows(name):
        run=ROOT/'checkpoints'/(name+'_s42')
        complete=read(run/'complete.json')
        return read(run/('val_%06d.json'%complete['best_step']))['per_image']
    a,b=rows(candidate),rows(control)
    paired={}
    for dataset in a:
        lookup={r['index']:r for r in b[dataset]}
        delta=np.array([r['psnr']-lookup[r['index']]['psnr'] for r in a[dataset]])
        paired[dataset]=dict(median=float(np.median(delta)),fraction_above_002=float(np.mean(delta>.02)),
                             fraction_degraded=float(np.mean(delta<0)),q10=float(np.quantile(delta,.1)),
                             worst10_mean=float(np.sort(delta)[:max(1,int(np.ceil(.1*len(delta))))].mean()))
    da=read(ROOT/'results'/('equivariance_components_'+candidate+'_s42.json'))['records']
    db=read(ROOT/'results'/('equivariance_components_'+control+'_s42.json'))['records']
    ea=read(ROOT/'results'/('correction_energy_'+candidate+'_s42.json'))['records']
    eb=read(ROOT/'results'/('correction_energy_'+control+'_s42.json'))['records']
    mean=lambda rows,key:float(np.mean([row[key] for row in rows]))
    stability={}
    for dataset in a:
        ar=[r for r in da if r['dataset']==dataset and max(r['dx'],r['dy'])<=3]
        br=[r for r in db if r['dataset']==dataset and max(r['dx'],r['dy'])<=3]
        ratios={}
        for border in (16,32):
            key='output_mae_border'+str(border)
            ratios[key]=mean(ar,key)/max(mean(br,key),1e-12)
        for key in ('color_rms','detail_rms','output_edge_energy'):
            ratios[key]=mean([r for r in ea if r['dataset']==dataset],key)/max(mean([r for r in eb if r['dataset']==dataset],key),1e-12)
        stability[dataset]=ratios
    # Conservative engineering safeguards, declared before any formal result.
    coverage_ok=all(r['fraction_degraded']<=.5 for r in paired.values())
    energy_ok=all(r['detail_rms']>=.5 and r['output_edge_energy']>=.8 for r in stability.values())
    eq_ok=candidate=='J1' or all(r['output_mae_border16']<=.8 and r['output_mae_border32']<=.8 for r in stability.values())
    return dict(passed=coverage_ok and energy_ok and eq_ok,paired=paired,stability_ratios=stability,
                coverage_ok=coverage_ok,energy_ok=energy_ok,eq_ok=eq_ok,
                scope='Validation-only automatic screening, not proof of perceptual or task benefit.')
