"""Build one or more cloud and fog scenes from a clear RGB tile."""
import argparse
from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor
from .fields import TYPES, recipe
from .export import assemble, render, to_rgb


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',type=Path,default=Path('examples/clear/j4c7_0.png'))
    p.add_argument('--out',type=Path,default=Path('output/atlas'))
    p.add_argument('--size',type=int,default=1024,help='square resolution, 64 to 3072')
    p.add_argument('--types',nargs='+',default=list(TYPES),help='preset names or mixtures, e.g. mist=0.7+streets+cirrus=0.45')
    p.add_argument('--seed',type=int,default=2035)
    p.add_argument('--width',type=float,default=10240.,help='square extent in metres')
    p.add_argument('--wind',type=float,default=None,help='base heading, degrees CCW from east')
    p.add_argument('--elevation',type=float,default=48.)
    p.add_argument('--azimuth',type=float,default=308.)
    p.add_argument('--strength',type=float,default=1.)
    p.add_argument('--edge',type=float,default=.8)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--labels',action='store_true')
    p.add_argument('--volumes',action='store_true')
    p.add_argument('--no-viewer',action='store_true')
    p.add_argument('--rebuild-viewer',action='store_true',help='use existing preview cache only')
    a=p.parse_args()
    if a.rebuild_viewer:
        assemble(a.out)
        return
    if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())):
        p.error('Output must be new or empty. Choose --out to keep previous runs.')
    if not 64<=a.size<=3072 or a.workers<1 or a.seed<0:
        p.error('Invalid size, worker count or seed')
    try:
        for key in a.types: recipe(key)
    except ValueError as exc:
        p.error(str(exc))
    im=to_rgb(a.image,a.size)
    a.out.mkdir(parents=True,exist_ok=True)
    im.save(a.out/'clear.png')
    if not a.no_viewer:
        im.save(a.out/'clear.jpg',quality=96,subsampling=0)
    keys=list(dict.fromkeys(a.types))
    params=dict(seed=a.seed,width=a.width,wind=a.wind,elev=a.elevation,az=a.azimuth,strength=a.strength,edge=a.edge)
    custom={k:len(TYPES)+j+1 for j,k in enumerate(k for k in keys if k not in TYPES)}
    options=dict(params=params,labels=a.labels,volumes=a.volumes,viewer=not a.no_viewer)
    if custom:options["custom"]=custom
    (a.out/'index.json').write_text(json.dumps(dict(image=a.image.name,keys=keys,size=a.size,**options),ensure_ascii=False,indent=2),encoding='utf8')
    jobs=[(a.out,k,options) for k in keys]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,key in enumerate(pool.map(render,jobs),1):
            print(f'[{i:02}/{len(keys)}] {key}',flush=True)
    if not a.no_viewer:
        assemble(a.out)
    print('Saved',a.out)


if __name__=='__main__':
    main()

