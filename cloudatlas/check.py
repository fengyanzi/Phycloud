"""Validate a --labels export and optionally save grid-point samples for sharing."""
from pathlib import Path
import argparse
import json
import numpy as np
from PIL import Image
from .transfer import linear,display


def check(root, sample_dir=None, step=4):
    idx=json.loads((root/'index.json').read_text(encoding='utf8'))
    with Image.open(root/'clear.png') as im:
        clear=linear(np.asarray(im.convert('RGB'))[::-1])
    if sample_dir:
        sample_dir.mkdir(exist_ok=True,parents=True)
    errors=[]
    for key in idx['keys']:
        d=root/key
        with np.load(d/'labels.npz') as labels:
            m={k:labels[k] for k in labels.files}
        for k,v in m.items():
            assert v.shape[:2]==clear.shape[:2],(key,k)
            if k in ('base_m','top_m'): continue
            assert np.isfinite(v).all() and v.min()>=0,(key,k)
        valid=np.isfinite(m['base_m'])
        assert (valid==np.isfinite(m['top_m'])).all()
        assert (m['base_m'][valid]<m['top_m'][valid]).all()
        err=0.
        for t,tau in [('t_up','tau'),('t_down','tau_sun')]:
            assert m[t].max()<=1
            err=max(err,float(np.abs(m[t]-np.exp(-m[tau].astype('d'))).max()))
        assert err<3e-7,(key,err)
        rgb=display(clear*(m['t_detail']*m['irradiance'])[:,:,None]+m['path'])[::-1]
        with Image.open(d/'nadir.png') as original:
            np.testing.assert_array_equal(rgb,np.asarray(original))
        if sample_dir:
            sel=slice(step//2,None,step)
            # Sample from the displayed north-up images. No interpolation.
            out={name:m[name][::-1][sel,sel] for name in ('tau','tau_sun','t_up','t_down')}
            np.savez_compressed(sample_dir/(key+'.npz'),**out)
        errors.append(err)
        print(f'{key:24s} Tmean={m["t_up"].mean():.4f}  tau.mean={m["tau"].mean():.4f}  e={err:.3g}')
    print(f'{len(errors)} scenes, max absolute direct path error {max(errors):.3g}, RGB exact.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--sample-dir',type=Path)
    p.add_argument('--step',type=int,default=4)
    a=p.parse_args()
    if a.step<1:p.error('step must be positive')
    check(a.root,a.sample_dir,a.step)

