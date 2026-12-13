"""Build an offline 3D volume viewer from the local CloudSim v5 package."""
from __future__ import annotations
import argparse
import base64
import gzip
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from cloudsim_v5 import Scene
from cloudsim_v5.config import PROFILES
from cloudsim_v5.weather import Weather, volume

ROOT = Path(__file__).resolve().parent
NX, NY, NZ = 768, 576, 40
DS, BASE, DEPTH = 16., 480., 640.
LX, LY, DZ = NX * DS, NY * DS, DEPTH / NZ
SPACING = 2304.
SCALE = .18


class RollWeather(Weather):
    """A kinematic boundary-layer roll forcing, superimposed on v5 thermals."""
    def drivers(self, p, x, y):
        moist, lift, rough, dx, dy = super().drivers(p, x, y)
        n = self.noise
        # Wind in +x. Long rolls meander, with slowly changing strength.
        shift = 169*n(x,y,1550,94,2.2) + 73*n(x,y,560,95,2.9) + 30*dx
        phase = 2*math.pi*(y+shift)/SPACING
        up = torch.exp(-1.78*(1. + torch.cos(phase)))
        patch = n(x,y,630,96,1.55)
        small = n(x,y,193,97,1.15,.44)
        # Broad subsiding corridors suppress most clouds between streets.
        moist = .50*moist + .24*patch + 1.27*up - .99 + .18*small
        lift = .53*lift + .33*patch + .39*small + 1.22*up - .72
        return moist,lift,rough,dx,dy


def eddies(x, y, z, wavelength, seed, device):
    """Smooth, seeded 3D value noise at a fixed world wavelength."""
    span = (LX,LY,DEPTH)
    nx,ny,nz = (int(math.ceil(d/wavelength))+4 for d in span)
    values = torch.as_tensor(np.random.default_rng(seed).standard_normal((nz,ny,nx),
                            dtype=np.float32),device=device)
    coords = torch.stack(torch.broadcast_tensors(*(
        (q/wavelength+1.)*(2./(size-1))-1. for q,size in zip((x,y,z),(nx,ny,nz)))),dim=-1)
    return F.grid_sample(values[None,None],coords[None],align_corners=True,
                         padding_mode="border")[0,0]*1.7


@torch.no_grad()
def generate(seed, device, amount, roll=True):
    cfg = Scene(seed=seed,grid_m=DS,levels=NZ,steps=10,wind_deg=0.,
                sun_zenith_deg=52.,sun_azimuth_deg=335.,gsd_m=DS,
                wind_speed=8.,shear=3.,cloud_amount=amount,scale_factor=1.85)
    weather = (RollWeather if roll else Weather)(cfg,device)
    p = replace(PROFILES["streets"],base=BASE,depth=DEPTH,cell=386.,aspect=1.22,
                lift=2.9,bias=-.32)
    raw = torch.empty((NZ,NY,NX),device=device)
    for row in range(0,NY,96):
        h = min(96,NY-row)
        vol = volume(weather,p,(0,row*DS,(NX-1)*DS,(row+h-1)*DS))
        raw[:,row:row+h] = vol.beta[:,2:2+h,2:2+NX]
    # A correlated, height-dependent displacement models the unresolved
    # interface between wet and dry air. No 2D opacity map is extruded.
    field = torch.empty_like(raw)
    # Weak isolated thermals have a smaller vertical reach. Average over
    # a ~300 m neighbourhood, so a thin fringe of a large cloud is retained.
    support = F.avg_pool2d(raw.sum(0)[None,None]*DZ,19,1,9)[0,0]
    reach = .50+.53*(1-torch.exp(-support/4.0))
    z = (torch.arange(NZ,device=device)[:,None,None]+.5)*DZ
    x = torch.arange(NX,device=device)[None,None,:]*DS
    f = z/DEPTH
    for row in range(0,NY,72):
        y = torch.arange(row,min(NY,row+72),device=device)[None,:,None]*DS
        def noise(length,i):
            return eddies(x,y,z,length,seed+500+i,device)
        q = noise(146,0)
        r = noise(78,1)
        fine = noise(33,2)
        # Downwind tilt of rising turrets plus transverse overturning.
        xx = x - 108*f + (10 + 36*f)*q + 21*r + 10*fine
        yy = (y + 65*torch.sin(2*math.pi*y/SPACING)*torch.sin(math.pi*f)
              + (15+32*f)*noise(122,3) + 18*noise(66,4)+9*noise(31,5))
        zz = (z-78.)/reach[row:row+y.shape[1]]+78. + (.19+.81*f)*(52*noise(125,6)+24*noise(61,7)+11*fine)
        coord = torch.stack([xx*(2/(LX-DS))-1, yy*(2/(LY-DS))-1, (zz-.5*DZ)*2/(DEPTH-DZ)-1],dim=-1)
        work = F.grid_sample(raw[None,None],coord[None],padding_mode="zeros",
                             align_corners=True)[0,0]
        # A soft boundary avoids displaying a cut box around the experiment.
        edge = torch.minimum(torch.minimum(x,LX-DS-x),torch.minimum(y,LY-DS-y))
        fade = ((edge-24)/325).clamp(0,1)
        taper = fade.square()*(3-2*fade)
        top = ((DEPTH-z)/80).clamp(0,1)
        base = ((z-41-10*q)/48).clamp(0,1)
        # Dilution acts most strongly on the edges of weaker thermals.
        dilution = (.0018 + .0017*q + .0026*r + .0026*fine
                    + .0015*noise(21,9)).clamp_min(0.)
        work = (work-dilution).clamp_min(0.) * taper * top * base * torch.exp(.13*r+.21*fine-.04)
        field[:,row:row+work.shape[1]] = work
    # World-space coordinates of cell centres relative to bounds are
    # (i+.5)*DS, (j+.5)*DS, BASE+(k+.5)*DZ.
    return field.cpu().numpy(),cfg,p


def describe(beta,cfg,p,roll):
    tau = beta.sum(0,dtype=np.float64)*DZ
    avg = tau.mean(1)
    period = LY/(1+int(np.argmax(abs(np.fft.rfft(avg))[1:])))
    return dict(nx=NX,ny=NY,nz=NZ,dx=DS,dz=DZ,base=BASE,depth=DEPTH,
                lx=LX,ly=LY,spacing=SPACING,scale=max(SCALE,float(beta.max())),seed=cfg.seed,
                fraction=float(np.mean(tau>.5)),tauMean=float(tau.mean()),
                pitchSpectrum=period, betaMax=float(beta.max()), roll=roll,
                cfg=asdict(cfg), profile=asdict(p))


def pack(data, meta, dest):
    # A square-root code allocates more bits to thin wisps.
    quant = np.rint(np.sqrt(np.clip(data/meta["scale"],0,1))*255).astype(np.uint8)
    meta["tauMae"] = float(np.abs((quant.astype(np.float32)**2*(meta["scale"]/65025)
                                   -data).sum(0)*DZ).mean())
    payload = base64.b64encode(gzip.compress(quant.tobytes(),compresslevel=7,mtime=0)).decode()
    template = (ROOT/"viewer.html").read_text(encoding="utf-8")
    template=template.replace("__APP__", (ROOT/"app.js").read_text(encoding="utf-8"))
    template=template.replace("__FRAG__", (ROOT/"volume.glsl").read_text(encoding="utf-8"))
    dest.write_text(template.replace("__SCENE_JSON__",json.dumps(meta))
                    .replace("__FIELD_DATA__",payload),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=2035)
    parser.add_argument("--amount",type=float,default=.50)
    parser.add_argument("--out",type=Path,default=Path("output/street3d"))
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-roll",action="store_true")
    parser.add_argument("--data-only",action="store_true")
    parser.add_argument("--from-npz",type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(min(6,torch.get_num_threads()))
    if args.from_npz:
        with np.load(args.from_npz,allow_pickle=False) as d:
            data,meta=d["beta"],json.loads(str(d["metadata"]))
    else:
        data,cfg,p=generate(args.seed,args.device,args.amount,not args.no_roll)
        meta=describe(data,cfg,p,not args.no_roll)
        np.savez_compressed(args.out/"streets.npz",beta=data,metadata=json.dumps(meta))
    if not args.data_only:
        pack(data,meta,args.out/"CloudStreets_3D.html")
    print(json.dumps(meta,indent=2))


if __name__=="__main__":
    main()
