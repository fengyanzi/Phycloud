"""Spatial priors for metric multi-layer extinction. All arrays south to north.
Common v5 names are retained. This is a NumPy parametrization, not the torch solver.
"""
import math
import re
import numpy as np
from .organization import Weather, distribute

# name, group, short guide, (layer key, loading)*, wind azimuth from +x
TYPES = {
    'mist': ('斑块薄雾',0,'大片清透区与浅雾斑交错，细雾沿湿区边缘逐渐消散。',[('mist',1)],24),
    'fog': ('贴地雾海',0,'近地雾汇聚成片，较厚的雾团之间仍有露出地面的窗口。',[('fog',1)],-12),
    'advection': ('平流雾带',0,'迎风侧形成宽阔雾锋，背风侧分成细长的低雾羽流。',[('advection',1)],30),
    'valley': ('河谷薄雾',0,'雾沿理想化的主谷与支谷汇聚。示意地形，未使用红河实测高程。',[('valley',1)],35),
    'haze': ('区域性霾',0,'尺度大、对比较低的气溶胶层，背景仍能透出，局部有输送纹理。',[('haze',1)],-34),
    'cumulus': ('散积云',1,'独立上升热泡组成大小不一的云簇，周围有随风散开的薄碎云。',[('cumulus',1)],15),
    'floccus': ('絮状积云',1,'较小的云瓣集中在几片湿区中，排列随局部气流改变。',[('floccus',1)],-26),
    'streets': ('积云云街',1,'同向排列的上升带随风弯曲，云街间留有明显的下沉区。',[('streets',1)],28),
    'cellular_cumulus': ('密集胞状积云',1,'相邻云头共享一层薄云底，干空气在间隙形成细窄裂隙。',[('cellular',1)],-9),
    'open_cell': ('开放胞状云',1,'云团沿弯曲的胞壁聚集，胞心保留更大的晴空区。',[('open_cell',1)],12),
    'thin': ('薄幕云',2,'高于地面薄雾的透光云幕，大片薄层内可见细小褶皱。',[('thin',1)],39),
    'stratus': ('破碎层云',2,'成片低云覆盖下垫面，干空气侵入形成不规则云洞。',[('stratus',1)],-30),
    'cirrus': ('羽状卷云',2,'弯曲细丝汇成高层羽状云束，末端受切变拉长。',[('cirrus',1)],-29),
    'wispy': ('丝缕碎云',2,'短而弯折的丝缕疏密交替，局部出现脱离母体的碎片。',[('wispy',1)],51),
    'waves': ('波状云列',2,'连续的波峰上发生凝结，条带间隔和强度沿程变化。',[('waves',1)],-21),
    'veil_cumulus': ('薄幕与积云',3,'少量亮云头从薄幕下透出，两层共享大尺度湿区，边缘留有絮状残云。',[('cumulus',.98),('thin',.61)],-37),
    'thin_cumulus': ('薄云与浅积云',3,'浅积云散布在一条较高的薄云带下，缝隙仍保留透光纹理。',[('floccus',.96),('ribbon',.80)],20),
    'haze_cumulus_cirrus': ('霾、积云与卷云',3,'近地霾降低背景对比度，中低层云簇与高层卷云相互交叠。',[('haze',.55),('cumulus',.96),('cirrus',.94)],-8),
    'haze_stratus_cirrus': ('霾、层云与卷云',3,'宽尺度霾层上方依次是破碎层云与高空纤维状云。',[('haze',.46),('stratus',.62),('cirrus',1.20)],34),
    'wispy_thin_cirrus': ('丝缕、薄幕与卷云',3,'三个高度层的细丝与薄幕方向错开，交汇处光学厚度增加。',[('wispy',1.2),('thin',.52),('cirrus',1.24)],-42),
}
# base, maximum thickness, computational slices
GEOMETRY={
    'mist':(0,110,8),'fog':(0,150,10),'advection':(0,190,10),'valley':(0,145,9),'haze':(0,490,8),
    'cumulus':(680,630,20),'floccus':(825,345,14),'streets':(505,615,18),
    'cellular':(640,515,16),'open_cell':(610,485,15),
    'thin':(1660,215,9),'ribbon':(1820,250,10),'stratus':(515,335,12),
    'cirrus':(8100,590,10),'wispy':(1010,260,10),'waves':(1760,340,12)
}
CONVECTIVE={'cumulus','floccus','streets','cellular','open_cell'}
GROUND={'mist','fog','advection','valley','haze'}


def recipe(key):
    """Resolve a preset or an ordered mixture, e.g. mist=0.6+streets+cirrus=0.4."""
    if key in TYPES:
        return TYPES[key]
    parts=key.split('+')
    if not 2<=len(parts)<=5 or len(key)>110:
        raise ValueError('Choose a known type or mix 2 to 5 base layers with +')
    layers_used=[]
    names=[]
    angle=None
    prev=0
    for part in parts:
        match=re.fullmatch(r'([a-z_]+)(?:=([0-9](?:[.][0-9]{1,4})?))?',part)
        if not match:
            raise ValueError('Expected layer or layer=weight, e.g. mist=0.7')
        kind=match.group(1)
        weight=float(match.group(2) or 1)
        if kind not in GEOMETRY or not 0<weight<=3:
            raise ValueError('Unknown base layer or weight outside (0,3]')
        base,depth,_=GEOMETRY[kind]
        if base<prev:
            raise ValueError('List layers from the ground up without overlapping altitude ranges')
        prev=base+depth
        alias='cellular_cumulus' if kind=='cellular' else kind
        name,theta=(TYPES[alias][0],TYPES[alias][4]) if alias in TYPES else ('薄云带',15)
        if angle is None or kind in CONVECTIVE: angle=theta
        names.append(name)
        layers_used.append((kind,weight))
    return (' · '.join(names),3,'自定义组合，按高度从低到高叠加，共 '+str(len(parts))+' 层。',layers_used,angle)


def layers(key,seed=2035,n=1024,width=10240.,strength=1.,edge=.8,wind=None):
    """Generate ascending, non-overlapping layers. Axes are z,y,x as in street3d."""
    if not (64<=n<=3072 and 2000<=width<=45000 and 0<=edge<=1.5 and 0<=strength<=5):
        raise ValueError('n=64..3072, width=2000..45000 m, edge=0..1.5, strength=0..5')
    _,_,_,layout,angle=recipe(key)
    if wind is not None:
        if not math.isfinite(wind): raise ValueError("Nonfinite angle")
        angle=wind
    code = list(TYPES).index(key) if key in TYPES else 100+list(GEOMETRY).index(layout[0][0])
    system = Weather(n, width, angle, np.random.SeedSequence([seed, code, 541]))
    for i,(kind,loading) in enumerate(layout):
        turn = (32 if kind=='cirrus' else -16) * i
        is_plume = kind in CONVECTIVE
        if key=='veil_cumulus':
            style = 'heads' if kind=='cumulus' else 'veil'
        else:
            style = kind
        if is_plume:
            tau, top = system.plumes(style,turn,edge)
        else:
            tau, top = system.diffuse(style,turn,edge)
        base,depth,nz = GEOMETRY[kind]
        meta = dict(kind=kind,base=base,depth=depth,nz=nz,dz=depth/nz,dx=system.dx,
                    loading=loading*strength,angle_deg=angle+turn,profile=style)
        b = distribute(system, kind, tau, top, meta, edge, kind in GROUND, is_plume)
        b *= loading*strength
        yield b, meta
