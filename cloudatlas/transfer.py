"""Nadir integration with an approximate diffuse source and direct-path labels."""
import math
import numpy as np
from scipy import ndimage as nd
from .fields import layers, GROUND
from street3d.labels import trace_sun


def linear(x):
    x=np.asarray(x,dtype=np.float32)/255.
    return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)


def display(x):
    x=x.clip(0,1)
    y=np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)
    return np.rint(y*255).astype('uint8')


def project(air,elev,az):
    """Integrate the direct slant field per slab. Return scalar direct labels.
    The effective RGB source is kept separate from the direct transmissions.
    """
    for (_,low),(_,high) in zip(air,air[1:]):
        if low['base']+low['depth']>high['base']:
            raise ValueError("Order slabs bottom to top without overlap")
    ar,er=map(math.radians,(az,elev))
    sy,sx=math.cos(ar)/math.tan(er),math.sin(ar)/math.tan(er)
    n=air[0][0].shape[-1]
    tau=np.zeros((n,n),np.float32)
    tau_s=np.zeros_like(tau)
    sky=np.ones_like(tau)
    scatter=np.zeros((n,n,3),np.float32)
    near=np.full_like(tau,np.inf)
    far=np.full_like(tau,-np.inf)
    illumination=[]
    # Highest layer first. Propagate sunlight along its true sloped direction.
    prior=None
    incoming=np.zeros_like(tau)
    for b,m in air[::-1]:
        kind=m['kind']
        dz=m['dz']
        dx=m['dx']
        fog=kind in GROUND
        tau_s+=trace_sun(b,m,elev,az).astype('f')
        total=b.sum(axis=0)*dz
        tau+=total
        is_air=b>.0001
        valid=is_air.any(0)
        np.minimum(near,np.where(valid,m['base']+is_air.argmax(0)*dz,np.inf),out=near)
        np.maximum(far,np.where(valid,m['base']+(len(b)-is_air[::-1].argmax(0))*dz,-np.inf),out=far)
        kappa=.87 if fog else .49
        bright=np.zeros_like(tau)
        local=np.ones_like(tau)
        light=[]
        for k in reversed(range(len(b))):
            z=m['base']+(k+.5)*dz
            if prior is not None:
                step=(prior-z)/dx
                incoming=nd.shift(incoming,(-step*sy,-step*sx),order=1,mode='grid-constant',prefilter=False)
            prior=z
            density=b[k]*dz
            half=density*(.5/math.sin(er))
            direct=np.exp(-.48*(incoming+half))
            if fog:
                source=.32+.104*direct
                if kind=='haze': source=.41+.096*direct
            else:
                ambient=.156+.102*local
                source=ambient+(.495+.23*math.sin(er))*direct
                source*=.76+.37*(k+.5)/len(b)
            light.append(source)
            trans=np.exp(-kappa*density)
            bright+=local*(1-trans)*source
            local*=trans
            incoming+=half*2
        tint=(.83,.905,1.) if kind=='haze' else (.898,.946,1.) if fog else (1.,.995,.987)
        scatter+=((sky*bright)[:,:,None]*np.array(tint,dtype=np.float32))
        sky*=local
        illumination.append((np.stack(light[::-1]),kappa,tint))
    near[~np.isfinite(near)]=np.nan
    far[~np.isfinite(far)]=np.nan
    t_up=np.exp(-tau)
    t_down=np.exp(-tau_s)
    # Soft indirect fill on the surface. t_down remains direct-only.
    irradiance=.345+.655*nd.gaussian_filter(np.exp(-.62*tau_s),max(.5,12/dx))
    maps=dict(tau=tau,tau_sun=tau_s,t_up=t_up,t_down=t_down,
              base_m=near,top_m=far,t_detail=sky,irradiance=irradiance,path=scatter)
    return maps,illumination[::-1]


def simulate(key,clear,seed=2035,width=10240.,strength=1.,edge=.8,wind=None,elev=48.,az=308.):
    if not (10<=elev<=90 and math.isfinite(az)): raise ValueError('Invalid sun angle')
    n=clear.shape[0]
    if clear.shape!=(n,n,3) or clear.dtype!=np.uint8: raise ValueError('Expected square uint8 RGB image')
    air=list(layers(key,seed,n,width,strength,edge,wind))
    maps,light=project(air,elev,az)
    # Input image rows run north to south. Physical arrays run south to north.
    rgb=linear(clear[::-1])*(maps['t_detail']*maps['irradiance'])[:,:,None]+maps['path']
    return display(rgb[::-1]),maps,air,light

