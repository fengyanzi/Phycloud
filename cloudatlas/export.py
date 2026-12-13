"""Write nadir RGB, optional scientific arrays and compact offline preview assets."""
from pathlib import Path
import base64
import json
import numpy as np
from PIL import Image, ImageOps
from .fields import TYPES, recipe
from .transfer import simulate, linear, display


def to_rgb(path, n):
    with Image.open(path) as fd:
        im=ImageOps.exif_transpose(fd).convert('RGB')
        return ImageOps.fit(im, (n,n), method=Image.Resampling.LANCZOS)


def byte(x):
    return np.rint(np.clip(x,0,1)*255).astype(np.uint8)


def reduce_float(x, n):
    return np.asarray(Image.fromarray(x).resize((n,n),Image.Resampling.BOX))


def preview(folder, image, clear, maps, air, light):
    # These small arrays are for the offline inspection UI only. Never train from them.
    n=image.shape[0]
    small=min(512,n)
    thumb=min(360,n)
    pil=Image.fromarray(image)
    pil.save(folder/'view.jpg',quality=96,subsampling=0)
    pil.resize((thumb,thumb),Image.Resampling.LANCZOS).save(folder/'thumb.jpg',quality=90)
    gain=maps['irradiance']*maps['t_detail']
    Image.fromarray(byte(gain[::-1])).save(folder/'gain.png',compress_level=3)
    chans=[np.log1p(maps['tau'])/np.log(21.),maps['t_up'],maps['t_down']]
    signals=np.stack([byte(reduce_float(ch[::-1].astype('f'),small)) for ch in chans],-1)
    Image.fromarray(signals).save(folder/'maps.png',compress_level=3)
    ground=display(linear(clear)*maps['irradiance'][::-1,:,None])
    Image.fromarray(ground).resize((small,small),Image.Resampling.LANCZOS).save(folder/'ground.jpg',quality=89)
    size=min(192,n)
    count=sum(len(beta) for beta,_ in air)
    tiles=np.zeros((((count+3)//4)*size,8*size),dtype=np.uint8)
    frames=[]
    for (beta,m),(source,scale,tint) in zip(air,light):
        for k,b in enumerate(beta):
            a=-np.expm1(-scale*m['dz']*b)
            w=reduce_float(a[::-1],size)
            lum=reduce_float((a*source[k])[::-1],size)
            j,i=divmod(len(frames),4)
            x,y=i*2*size,j*size
            tiles[y:y+size,x:x+size]=byte(np.sqrt(w))
            tiles[y:y+size,x+size:x+2*size]=byte(np.sqrt(lum/1.25))
            frames.append([round(m['base']+(k+.5)*m['dz'],2),*tint])
    Image.fromarray(tiles).save(folder/'stack.png',compress_level=3)
    return dict(frames=frames,tile=size)


def render(job):
    root,key,options=job
    name,group,guide,_,_=recipe(key)
    folder=root/key
    folder.mkdir()
    with Image.open(root/'clear.png') as im:
        clear=np.asarray(im.convert('RGB'))
    params=options['params']
    rgb,maps,air,light=simulate(key,clear,**params)
    for name in ('tau','tau_sun','t_up','t_down','path','irradiance','t_detail'):
        if not np.isfinite(maps[name]).all() or maps[name].min()<0:
            raise ValueError('Bad field '+name)
    for t,tau in [('t_up','tau'),('t_down','tau_sun')]:
        np.testing.assert_allclose(maps[t],np.exp(-maps[tau].astype('d')),atol=2e-7,rtol=1e-6)
    Image.fromarray(rgb).save(folder/'nadir.png',compress_level=3)
    info=dict(key=key,name=name,group=group,guide=guide,number=list(TYPES).index(key)+1 if key in TYPES else options["custom"][key],
              n=len(clear),params=params,layers=[m for b,m in air],axes='south_to_north,west_to_east',
              tauMean=float(maps['tau'].mean()),tMean=float(maps['t_up'].mean()),
              frac=float((maps['tau']>.5).mean()))
    if options['labels']:
        np.savez_compressed(folder/'labels.npz',**maps)
    if options['volumes']:
        np.savez_compressed(folder/'volume.npz',**{'beta_'+str(i):b for i,(b,m) in enumerate(air)})
    if options['viewer']:
        info.update(preview(folder,rgb,clear,maps,air,light))
    (folder/'scene.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
    return key


def data_url(path):
    mime='jpeg' if path.suffix=='.jpg' else 'png'
    return 'data:image/'+mime+';base64,'+base64.b64encode(path.read_bytes()).decode('ascii')


def assemble(root):
    root=Path(root)
    keys=json.loads((root/'index.json').read_text(encoding='utf8'))['keys']
    data={'scenes':[],'clear':data_url(root/'clear.jpg')}
    for key in keys:
        folder=root/key
        scene=json.loads((folder/'scene.json').read_text(encoding='utf8'))
        for file in ('thumb.jpg','view.jpg','gain.png','stack.png','ground.jpg','maps.png'):
            scene[Path(file).stem]=data_url(folder/file)
        data['scenes'].append(scene)
    template=Path(__file__).with_name('viewer.html').read_text(encoding='utf8')
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    (root/'CloudAtlas.html').write_text(template.replace('/*SCENES*/null',payload),encoding='utf8')

