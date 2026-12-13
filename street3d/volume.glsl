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
     vec3 litG=gcol*(.24+.76*direct)*(.72+.36*sun.z);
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
 vec3 ocean=base*textureFactor*(.23+.77*direct)*(.63+.58*sun.z);
 ocean=mix(ocean,sky(reflected)*(.38+.62*direct),.035+.81*grazing);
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
   float phase=pow(sat(dot(ray,sun)),7.);
   float invVert=1./max(1.,uVertScale);
   for(int i=0;i<600;i++){
     if(pos>=last||T<.005)break;
     vec3 pWorld=origin+pos*ray;
     vec3 q=(pWorld-low)/size;
     float signal=textureLod(uField,q,0.).x;
     float edgeTone=1.;
     if(detail && !isFog && signal>.002){
       vec3 wp=vec3(q.xy*size.xy, q.z*(uHigh.z-uLow.z));
       vec2 a=textureLod(uDetail,wp*.62,0.).rg-.5;
       vec2 b=textureLod(uDetail,wp.yzx*1.42,0.).rg-.5;
       vec2 c=textureLod(uDetail,wp.zxy*3.12,0.).rg-.5;
       vec3 shift=.022*vec3(a.x,a.y,a.x-a.y)+.012*vec3(b.xy,b.x+b.y)+.006*vec3(c.xy,c.y-c.x);
       q+=shift/vec3(size.xy,max(.05,uHigh.z-uLow.z));
       signal=textureLod(uField,q,0.).x;
       float fold=a.x+.66*b.y+.41*c.x;
       signal=max(0.,signal*(1.+.38*fold)-.024*max(.0,.52-fold));
       edgeTone=clamp(.99+.20*fold+.06*c.y,.76,1.15);
     }
     float beta=scale*signal*signal*gain;
     if(beta>0.000005){
       vec2 light=textureLod(uLit,q,0.).rg;
       float skyVis=light.g;
       // Keep optical depth physically invariant under vertical exaggeration.
       float physStep=stepLen*length(vec3(ray.xy,ray.z*invVert));
       float trans=exp(-beta*physStep*1000.);
       vec3 bounce=mix(vec3(.128,.165,.227),vec3(.282,.358,.466),skyVis);
       vec3 sunlight=mix(vec3(1.12,.72,.43),vec3(1.,.971,.914),smoothstep(.15,.72,sun.z));
       float surround=mix(.71,1.07,smoothstep(0.,.94,q.z));
       vec3 source=(bounce*surround + sunlight*(.67+.25*sun.z+.43*phase)*light.r*edgeTone)*uTint;
       source=mix(source,vec3(.583,.752,.91),1.-exp(-pos*.012));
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
 vec3 k=max(vec3(0.),outRGB-.78);
 outRGB=min(outRGB,vec3(.78))+.218*(1.-exp(-k/.218));
 color=vec4(pow(outRGB,vec3(1./2.2)),1.);
}
