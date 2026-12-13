"""Print-ready mosaic of the standard twenty cases. Needs a CJK TTF or TTC."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from .fields import TYPES


def make(root,output,font_path,index=0):
    types=list(TYPES)
    labels=['近地雾霾','积云与胞状云','云幕与云带','多层混合']
    en=['MIST  /  FOG  /  HAZE','CUMULUS  /  CELLS','SHEETS  /  FILAMENTS','MULTILAYER']
    first=json.loads((root/types[0]/'scene.json').read_text(encoding='utf8'))
    n=first['n']
    km=first['params']['width']/1000
    margin=53
    size=468
    gap=19
    W=2*margin+size*5+4*gap
    H=143+4*(size+143)+67
    pic=Image.new('RGB',(W,H),'#0c191f')
    d=ImageDraw.Draw(pic)
    white='#eff7f7'
    soft='#afc6ce'
    mint='#93dfcb'
    def write(x,y,txt,sz,col=white,anchor='lt'):
        font=ImageFont.truetype(str(font_path),sz,index=index)
        d.text((x,y),txt,font=font,fill=col,anchor=anchor)
    write(margin,42,'云雾图谱',63)
    write(margin+298,63,'遥感正俯视   /   20 个场景',35,soft)
    write(W-margin,62,f'{km:.2f} × {km:.2f} km     ·     {n} × {n} px     ·     {1000*km/n:g} m/px',34,soft,'rt')
    d.line((margin,136,W-margin,136),fill='#40565b',width=2)
    for row in range(4):
        y=143+row*(size+143)
        write(margin,y+27,'ABCD'[row],35,mint)
        write(margin+57,y+23,labels[row],40)
        write(W-margin,y+34,en[row],26,mint,'rt')
        for col in range(5):
            i=row*5+col
            key=types[i]
            x=margin+(size+gap)*col
            with Image.open(root/key/'nadir.png') as im:
                pic.paste(im.resize((size,size),Image.Resampling.LANCZOS),(x,y+82))
            write(x+1,y+size+99,f'{i+1:02d}',28,mint)
            write(x+56,y+size+96,TYPES[key][0],33)
    d.line((margin,H-59,W-margin,H-59),fill='#40565b',width=2)
    write(margin,H-41,'参数化三维消光场   ·   近似可见光渲染   ·   河谷为理想化示意',24,soft)
    write(W-margin,H-41,'CLOUD  ATLAS    /    SEED  '+str(first['params']['seed']),24,soft,'rt')
    pic.save(output,quality=96,subsampling=0)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--font',required=True)
    p.add_argument('--index',type=int,default=0)
    a=p.parse_args()
    make(a.root,a.output,a.font,a.index)

