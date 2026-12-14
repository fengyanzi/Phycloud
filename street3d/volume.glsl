#version 300 es
precision highp float;
precision highp sampler3D;
precision highp sampler2D;
uniform sampler3D uField;
uniform sampler3D uLit;
uniform sampler3D uDetail;
uniform bool detail;
uniform sampler2D uShade;
uniform sampler2D uWaves;
uniform sampler2D uGround;
uniform vec2 res;
uniform vec3 eye,forwardDir,rightDir,upDir,sun;
uniform vec3 uLow,uHigh,uTint;
uniform float uPadKm,uVertScale;
uniform float gain,ortho,quality,slicePos,scale;
uniform bool shadow,gridOn,heat,cut,useGround,isFog;
out vec4 color;
float sat(float x){return clamp(x,0.,1.);}
float seed(vec2 p){return fract(52.982*fract(dot(p,vec2(.06711056,.00583715))));}
float hg(float cosT,float g){
 float g2=g*g;
 return (1.-g2)/pow(max(.001,1.+g2-2.*g*cosT),1.5);
}
vec3 palette(float beta){
 float s=sqrt(sat(beta/.088));
 return mix(mix(vec3(.016,.08,.20),vec3(.015,.79,.73),smoothstep(.0,.53,s)),
            vec3(1.,.79,.28),smoothstep(.48,.98,s));
}
vec3 sky(vec3 ray){
 float cosSun=max(0.,dot(sun,ray));
 float y=max(ray.z,0.);
 vec3 col=mix(vec3(.635,.797,.925),vec3(.119,.393,.728),1.-exp(-y*4.6));
 col=mix(col,vec3(.036,.19,.494),smoothstep(.2,1.,y));
 return col+vec3(1.,.83,.59)*(.25*pow(cosSun,11.)+.48*pow(cosSun,135.)+2.*pow(cosSun,3700.));
}
vec3 sea(vec3 p,vec3 ray,float dist,vec3 low,vec3 high,vec3 size){
 vec2 q=(p.xy+(low.z/uVertScale)*sun.xy/max(.08,sun.z)-low.xy+vec2(uPadKm))/(size.xy+vec2(2.*uPadKm));
 float direct=1.;
 if(shadow && all(greaterThan(q,vec2(0)))&&all(lessThan(q,vec2(1))))
     direct=texture(uShade,q).r;
 if(useGround){
   vec2 guv=(p.xy-low.xy)/size.xy;
   if(all(greaterThanEqual(guv,vec2(0)))&&all(lessThanEqual(guv,vec2(1)))){
     vec3 gcol=pow(texture(uGround,vec2(guv.x,1.-guv.y)).rgb,vec3(2.2));
     vec3 litG=gcol*(.17+.83*direct)*(.76+.34*sun.z);
     if(gridOn){
       vec2 d=abs(fract(p.xy+.5)-.5);
       float blur=clamp(dist/res.y*.8,.0008,.065);
       float lines=1.-smoothstep(.1*blur,1.15*blur,min(d.x,d.y));
       litG=mix(litG,vec3(.37,.86,.9),lines*.48);
     }
     float haze=1.-exp(-.009*dist*(1.-abs(ray.z)*.78));
     return mix(litG,sky(vec3(ray.xy,0.)),haze);
   }
 }
 vec2 uv=p.xy*vec2(.26,1.);
 float grazing=pow(1.-abs(ray.z),4.);
 vec2 ripple=textureLod(uWaves,uv*.9,clamp(log2(max(.005,dist*.29)),0.,6.)).rg-.5;
 vec2 swell=textureLod(uWaves,uv*.067,0.).rg-.5;
 float mottled=textureLod(uWaves,p.xy*.005,0.).r;
 vec3 norm=normalize(vec3((ripple*.27+swell*.055)*vec2(.72,1.),1.));
 vec3 reflected=reflect(ray,norm);
 float spec=pow(max(0.,dot(reflected,sun)),105.);
 vec3 base=mix(vec3(.007,.039,.069),vec3(.012,.114,.151),mottled);
 float textureFactor=1.+.14*swell.y+.11*ripple.y;
 vec3 ocean=base*textureFactor*(.18+.82*direct)*(.65+.56*sun.z);
 ocean=mix(ocean,sky(reflected)*(.42+.58*direct),.035+.81*grazing);
 ocean+=spec*vec3(1.,.85,.64)*direct*(.34+.75*grazing);
 if(gridOn&&all(lessThan(abs(p.xy),high.xy))){
   vec2 d=abs(fract(p.xy+.5)-.5);
   float blur=clamp(dist/res.y*.8,.0008,.065);
   float lines=1.-smoothstep(.1*blur,1.15*blur,min(d.x,d.y));
   ocean=mix(ocean,vec3(.37,.86,.9),lines*.53);
 }
 float haze=1.-exp(-.011*dist*(1.-abs(ray.z)*.78));
 return mix(ocean,sky(vec3(ray.xy,0.)),haze);
}
void main(){
 vec3 low=vec3(uLow.xy,uLow.z*uVertScale);
 vec3 high=vec3(uHigh.xy,uHigh.z*uVertScale);
 vec3 size=max(high-low,vec3(1.e-4));
 vec2 screen=(2.*gl_FragCoord.xy-res)/res.y;
 vec3 side=rightDir*screen.x+upDir*screen.y;
 vec3 origin=eye,ray=normalize(forwardDir+.397*side);
 if(ortho>0.) {origin+=side*ortho;ray=forwardDir;}
 vec3 back=sky(ray);
 if(ray.z<-.00001){
   float tSea=min(150.,-origin.z/ray.z);
   back=sea(origin+ray*tSea,ray,tSea,low,high,size);
 }
 vec3 lo=low,hi=high;
 if(cut){if(eye.x<slicePos) lo.x=slicePos; else hi.x=slicePos;}
 vec3 idir=1./(ray+vec3(1.e-8));
 vec3 a=(lo-origin)*idir,b=(hi-origin)*idir;
 vec3 nearV=min(a,b),farV=max(a,b);
 float entry=max(0.,max(nearV.x,max(nearV.y,nearV.z)));
 float last=min(farV.x,min(farV.y,farV.z));
 vec3 L=vec3(0);
 float T=1.;
 if(last>entry){
   float lengthRay=last-entry;
   float stepLen=max(quality*.007, lengthRay/594.);
   float pos=entry+stepLen*(.15+.70*seed(gl_FragCoord.xy));
   float cosT=dot(ray,sun);
   // Dual-lobe Henyey-Greenstein phase: forward silver lining + sunlit top backscatter
   float phase=clamp(.64*hg(cosT,.70)+.36*hg(cosT,-.24),.48,2.20);
   float invVert=1./max(1.,uVertScale);
   vec3 physSize=vec3(size.xy,max(.05,uHigh.z-uLow.z));
   vec3 gradStep=vec3(.012,.012,.038);
   for(int i=0;i<600;i++){
     if(pos>=last||T<.005)break;
     vec3 pWorld=origin+pos*ray;
     vec3 q=(pWorld-low)/size;
     float signal=textureLod(uField,q,0.).x;
     float edgeTone=1.;
     if(detail && !isFog && signal>.0015){
       // Narrow-rim 3-octave fractal Perlin-Worley carving + cauliflower lobe relief:
       // preserves bright opaque cores while carving crisp, tattered semi-transparent rims.
       float rimW=exp(-signal*2.85);
       vec3 wp=q*physSize;
       vec4 d1=textureLod(uDetail,wp*.46,0.);
       vec4 d2=textureLod(uDetail,wp*1.18,0.);
       vec4 d3=textureLod(uDetail,wp*2.65,0.);
       vec3 shift=(.008+.026*rimW)*(d1.gba-.5)+(.004+.014*rimW)*(d2.gba-.5)+(.007*rimW)*(d3.gba-.5);
       q+=shift/physSize;
       signal=textureLod(uField,q,0.).x;
       float billow=.56*d1.r+.30*d2.r+.14*d3.r;
       float wisp=.46*d1.g+.34*d2.g+.20*d3.g;
       float tatter=smoothstep(.18,.84,.52*billow+.48*wisp);
       signal*=mix(.92+.18*billow,1.34*tatter,.76*rimW);
       edgeTone=mix(.92+.16*billow,.86+.26*billow,rimW);
     }
     float beta=scale*signal*signal*gain;
     if(beta>0.000005){
       vec2 light=textureLod(uLit,q,0.).rg;
       float skyVis=light.g;
       // Keep optical depth physically invariant under vertical exaggeration.
       float physStep=stepLen*length(vec3(ray.xy,ray.z*invVert));
       float trans=exp(-beta*physStep*1000.);
       // Volumetric macro-slope relief inside optically solid cloud cores
       float slopeMod=1.;
       if(!isFog && !heat && beta>.0025){
         float solidW=1.-exp(-beta*52.);
         float gx=textureLod(uField,q+vec3(gradStep.x,0.,0.),0.).x-signal;
         float gy=textureLod(uField,q+vec3(0.,gradStep.y,0.),0.).x-signal;
         float gz=textureLod(uField,q+vec3(0.,0.,gradStep.z),0.).x-signal;
         vec3 nOut=normalize(vec3(-gx,-gy,-gz)+vec3(0.,0.,.0001));
         float ndotl=dot(nOut,sun);
         slopeMod=mix(1.,mix(.78,1.18,smoothstep(-.55,.70,ndotl)),.82*solidW);
       }
       // Beer-Powder self-contrast on sunlit billows (keeps translucent edges airy)
       float powder=isFog?1.:(1.-.24*exp(-beta*68.));
       vec3 bounce=mix(vec3(.145,.195,.295),vec3(.31,.40,.53),skyVis);
       vec3 sunlight=mix(vec3(1.12,.74,.46),vec3(1.03,.985,.925),smoothstep(.14,.70,sun.z));
       float surround=mix(.76,1.06,smoothstep(0.,.94,q.z));
       float directGain=(.68+.24*sun.z)*mix(1.,phase,.30)*powder*slopeMod*edgeTone;
       vec3 source=(bounce*surround + sunlight*directGain*light.r)*uTint;
       source=mix(source,vec3(.583,.752,.91),1.-exp(-pos*.011));
       if(heat)source=palette(beta);
       L+=T*(1.-trans)*source;
       T*=trans;
     }
     pos+=stepLen;
   }
 }
 vec3 outRGB=back*T+L;
 if(cut && abs(ray.x)>.0001){
   float hit=(slicePos-origin.x)/ray.x;
   vec3 q=(origin+hit*ray-low)/size;
   if(hit>0.&&q.y>0.&&q.y<1.&&q.z>0.&&q.z<1.){
     float sig=textureLod(uField,q,0.).r;
     float edge=min(min(q.z,1.-q.z)*size.z,min(q.y,1.-q.y)*size.y);
     float mask=smoothstep(.00001,.002,scale*sig*sig*gain);
     outRGB=mix(outRGB,mix(vec3(.04,.35,.43),palette(scale*sig*sig*gain),mask),.13+.74*mask);
     outRGB=mix(outRGB,vec3(.48,1.,.93),1.-smoothstep(.002,.012,edge));
   }
 }
 outRGB=max(vec3(0),outRGB);
 vec3 k=max(vec3(0.),outRGB-.84);
 outRGB=min(outRGB,vec3(.84))+.158*(1.-exp(-k/.158));
 color=vec4(pow(outRGB,vec3(1./2.2)),1.);
}
