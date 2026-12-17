#version 300 es
precision highp float;
precision highp sampler3D;
precision highp sampler2D;
uniform sampler3D uField;
uniform sampler3D uThinField;
uniform sampler3D uLit;
uniform sampler3D uDetail;
uniform bool detail;
uniform sampler2D uShade;
uniform sampler2D uWaves;
uniform sampler2D uGround;
uniform vec2 res;
uniform vec3 eye,forwardDir,rightDir,upDir,sun;
uniform vec3 uLow,uHigh,uTint,uThinTint;
uniform float uPadKm,uVertScale;
uniform float gain,ortho,quality,slicePos,scale,scaleThin,compareSplit;
uniform float uTime,uEvolve;
uniform vec2 uWindUV;
uniform bool shadow,gridOn,heat,cut,useGround,isFog,hasThinChannel;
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
vec2 advectDt(vec2 xy,float zNorm,float shearMul,float dt){
 float shear=1.+.28*shearMul*(zNorm-.35);
 vec2 perp=vec2(-uWindUV.y,uWindUV.x);
 return fract(xy-uWindUV*(dt*shear)-perp*(.04*shearMul*(zNorm-.35)*dt));
}
float tileWeight1D(float x){
 float d=.5-abs(fract(x)-.5);
 return smoothstep(.07,.43,d);
}
// Seamless 4-tile half-period partition of unity: zero weight on all texture edges (kills + seams)
float sample3DSeamless(sampler3D tex,vec3 q){
 if(uTime<=0.)return textureLod(tex,q,0.).x;
 vec2 u0=fract(q.xy);
 vec2 u1=fract(q.xy+vec2(.5));
 float wx=tileWeight1D(u0.x);
 float wy=tileWeight1D(u0.y);
 float w00=wx*wy, w10=(1.-wx)*wy, w01=wx*(1.-wy), w11=(1.-wx)*(1.-wy);
 float v=0.;
 if(w00>.002) v+=w00*textureLod(tex,vec3(u0.x,u0.y,q.z),0.).x;
 if(w10>.002) v+=w10*textureLod(tex,vec3(u1.x,u0.y,q.z),0.).x;
 if(w01>.002) v+=w01*textureLod(tex,vec3(u0.x,u1.y,q.z),0.).x;
 if(w11>.002) v+=w11*textureLod(tex,vec3(u1.x,u1.y,q.z),0.).x;
 return v;
}
vec2 sampleLitSeamless(vec3 q){
 if(uTime<=0.)return textureLod(uLit,q,0.).rg;
 vec2 u0=fract(q.xy);
 vec2 u1=fract(q.xy+vec2(.5));
 float wx=tileWeight1D(u0.x);
 float wy=tileWeight1D(u0.y);
 float w00=wx*wy, w10=(1.-wx)*wy, w01=wx*(1.-wy), w11=(1.-wx)*(1.-wy);
 vec2 v=vec2(0.);
 if(w00>.002) v+=w00*textureLod(uLit,vec3(u0.x,u0.y,q.z),0.).rg;
 if(w10>.002) v+=w10*textureLod(uLit,vec3(u1.x,u0.y,q.z),0.).rg;
 if(w01>.002) v+=w01*textureLod(uLit,vec3(u0.x,u1.y,q.z),0.).rg;
 if(w11>.002) v+=w11*textureLod(uLit,vec3(u1.x,u1.y,q.z),0.).rg;
 return v;
}
float sampleShadeSeamless(vec2 su,vec2 sizeXY){
 vec2 u0=fract(su);
 vec2 u1=fract(su+vec2(.5));
 float wx=tileWeight1D(u0.x);
 float wy=tileWeight1D(u0.y);
 float w00=wx*wy, w10=(1.-wx)*wy, w01=wx*(1.-wy), w11=(1.-wx)*(1.-wy);
 vec2 denom=sizeXY+vec2(2.*uPadKm);
 float v=0.;
 if(w00>.002) v+=w00*texture(uShade,(vec2(u0.x,u0.y)*sizeXY+vec2(uPadKm))/denom).r;
 if(w10>.002) v+=w10*texture(uShade,(vec2(u1.x,u0.y)*sizeXY+vec2(uPadKm))/denom).r;
 if(w01>.002) v+=w01*texture(uShade,(vec2(u0.x,u1.y)*sizeXY+vec2(uPadKm))/denom).r;
 if(w11>.002) v+=w11*texture(uShade,(vec2(u1.x,u1.y)*sizeXY+vec2(uPadKm))/denom).r;
 return v;
}
// Fixed Eulerian phase offset per thermal zone so anchored hotspots cycle asynchronously
float zonePhaseOffset(vec2 groundXY){
 return textureLod(uDetail,vec3(groundXY*.45,.25),0.).r*.42*sat(uTime*.35);
}
vec3 sea(vec3 p,vec3 ray,float dist,vec3 low,vec3 high,vec3 size,bool useShadow){
 vec2 shadowP=p.xy+(low.z/uVertScale)*sun.xy/max(.08,sun.z);
 float direct=1.;
 if(useShadow && shadow){
   vec2 qDom=(shadowP-low.xy)/size.xy;
   if(uTime>0.){
     // Restrict dynamic cloud shadows strictly to the cloud domain footprint (zero outer-ocean tiling)
     float inMask=smoothstep(0.,.06,min(qDom.x,1.-qDom.x))*smoothstep(0.,.06,min(qDom.y,1.-qDom.y));
     if(inMask>.001){
       float sh=1.;
       if(uEvolve>.001){
         float lifeT=22./uEvolve;
         float pA=fract(uTime/lifeT+.5+zonePhaseOffset(qDom));
         float pB=fract(pA+.5);
         float sA=sin(3.14159265*pA);
         float wA=sA*sA, wB=1.-wA;
         float shA=wA>.005?sampleShadeSeamless(advectDt(qDom,.35,1.,(pA-.5)*lifeT),size.xy):1.;
         float shB=wB>.005?sampleShadeSeamless(advectDt(qDom,.35,1.,(pB-.5)*lifeT),size.xy):1.;
         sh=wA*shA+wB*shB;
       }else{
         sh=sampleShadeSeamless(advectDt(qDom,.35,1.,uTime),size.xy);
       }
       direct=mix(1.,clamp(sh,0.,1.),inMask);
     }
   }else{
     vec2 q=(shadowP-low.xy+vec2(uPadKm))/(size.xy+vec2(2.*uPadKm));
     if(all(greaterThan(q,vec2(0)))&&all(lessThan(q,vec2(1))))
       direct=texture(uShade,q).r;
   }
 }
 if(useGround){
   vec2 guv=(p.xy-low.xy)/size.xy;
   if(all(greaterThanEqual(guv,vec2(0)))&&all(lessThanEqual(guv,vec2(1)))){
     vec3 gcol=pow(texture(uGround,vec2(guv.x,1.-guv.y)).rgb,vec3(2.2));
     // cloudsim_reference ground irradiance: f * sky + (1 - f) * sun * t_down (f = 0.18)
     vec3 skyIrr=vec3(.88,.96,1.08);
     vec3 sunIrr=(vec3(1.)-.18*skyIrr)/.82;
     vec3 irr=.18*skyIrr+.82*sunIrr*direct;
     vec3 litG=gcol*irr*(.84+.24*sun.z);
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
 vec3 ocean=base*textureFactor*(.18+.82*direct)*(.68+.52*sun.z);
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
 bool clearSide=(compareSplit>0. && (gl_FragCoord.x/res.x)<compareSplit);
 vec3 back=sky(ray);
 if(ray.z<-.00001){
   float tSea=min(150.,-origin.z/ray.z);
   back=sea(origin+ray*tSea,ray,tSea,low,high,size,!clearSide);
 }
 if(clearSide){
   vec3 outC=max(vec3(0),back);
   vec3 kc=max(vec3(0.),outC-.85);
   outC=min(outC,vec3(.85))+.148*(1.-exp(-kc/.148));
   color=vec4(pow(outC,vec3(1./2.2)),1.);
   return;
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
   float baseStep=max(quality*.0055, lengthRay/1000.);
   float pos=entry+baseStep*(.15+.70*seed(gl_FragCoord.xy));
   float cosT=dot(ray,sun);
   // Dual-lobe Henyey-Greenstein phase: forward silver lining + cotton top backscatter
   float phase=clamp(.62*hg(cosT,.70)+.38*hg(cosT,-.22),.52,2.10);
   float invVert=1./max(1.,uVertScale);
   vec3 physSize=vec3(size.xy,max(.05,uHigh.z-uLow.z));
   vec3 gradStep=vec3(.007,.007,.020);
   vec3 sunQStep=vec3(sun.x/physSize.x,sun.y/physSize.y,sun.z/physSize.z);
   float evoT=uTime*uEvolve;
   bool useLifecycle=(uTime>0. && uEvolve>.001);
   float lifeT=useLifecycle?(22./uEvolve):1.;
   for(int i=0;i<1200;i++){
     if(pos>=last||T<.004)break;
     vec3 pWorld=origin+pos*ray;
     vec3 q=(pWorld-low)/size;
     vec3 qA=q, qB=q, qTA=q, qTB=q;
     float wA=1., wB=0., fadeA=0., fadeB=0.;
     if(useLifecycle){
       // Fixed-anchor dual-phase lifecycle: clouds condense at fixed physical hotspots, drift downwind, and dissipate downwind
       float pA=fract(uTime/lifeT+.5+zonePhaseOffset(q.xy));
       float pB=fract(pA+.5);
       float sA=sin(3.14159265*pA);
       wA=sA*sA; wB=1.-wA;
       float dtA=(pA-.5)*lifeT, dtB=(pB-.5)*lifeT;
       float zA=clamp(q.z+max(0.,.45-pA)*.12,0.,1.);
       float zB=clamp(q.z+max(0.,.45-pB)*.12,0.,1.);
       fadeA=smoothstep(.55,1.,pA);
       fadeB=smoothstep(.55,1.,pB);
       qA=vec3(advectDt(q.xy,q.z,1.,dtA),zA);
       qB=vec3(advectDt(q.xy,q.z,1.,dtB),zB);
       if(hasThinChannel){
         qTA=vec3(advectDt(q.xy,q.z,.72,dtA),q.z);
         qTB=vec3(advectDt(q.xy,q.z,.72,dtB),q.z);
       }
     }else if(uTime>0.){
       qA=vec3(advectDt(q.xy,q.z,1.,uTime),q.z);
       if(hasThinChannel) qTA=vec3(advectDt(q.xy,q.z,.72,uTime),q.z);
     }
     float sigA=wA>.005?max(0.,sample3DSeamless(uField,qA)-.10*fadeA):0.;
     float sigB=wB>.005?max(0.,sample3DSeamless(uField,qB)-.10*fadeB):0.;
     float rawSig=wA*sigA+wB*sigB;
     float rawThin=0.;
     if(hasThinChannel){
       float thA=wA>.005?sample3DSeamless(uThinField,qTA):0.;
       float thB=wB>.005?sample3DSeamless(uThinField,qTB):0.;
       rawThin=wA*thA+wB*thB;
     }
     if(rawSig<.0006 && rawThin<.0008){
       pos+=baseStep*2.25;
       continue;
     }
     float stepLen=baseStep*mix(.85,1.,sat(max(rawSig,rawThin)*4.5));
     float signal=rawSig;
     vec3 qDom=(wA>=wB)?qA:qB;
     vec3 qSample=qDom;
     float edgeTone=1.;
     float microRelief=1.;
     float billowVal=.5;
     if(detail && !isFog && rawSig>.0008){
       float rimW=exp(-rawSig*3.15);
       vec3 wp=qDom*physSize-vec3(0.,0.,.045*evoT);
       vec4 d1=textureLod(uDetail,wp*.62,0.);
       vec4 d2=textureLod(uDetail,wp*1.62,0.);
       vec4 d3=textureLod(uDetail,wp*3.80,0.);
       vec3 w1=vec3(d1.b-.5, d1.a-.5, (d1.b-d1.a)*.7);
       vec3 w2=vec3(d2.a-.5, .5-d2.b, (d2.b+d2.a-1.)*.6);
       vec3 w3=vec3(d3.b-.5, d3.a-.5, (d3.a-d3.b)*.6);
       vec3 shift=(.008+.042*rimW)*w1+(.004+.022*rimW)*w2+(.014*rimW)*w3;
       vec3 dQ=vec3(shift.xy/physSize.xy,shift.z/physSize.z);
       vec3 qSA=vec3(fract(qA.xy+dQ.xy),clamp(qA.z+dQ.z,0.,1.));
       vec3 qSB=vec3(fract(qB.xy+dQ.xy),clamp(qB.z+dQ.z,0.,1.));
       qSample=(wA>=wB)?qSA:qSB;
       float sDetA=wA>.005?max(0.,sample3DSeamless(uField,qSA)-.10*fadeA):0.;
       float sDetB=wB>.005?max(0.,sample3DSeamless(uField,qSB)-.10*fadeB):0.;
       signal=wA*sDetA+wB*sDetB;
       vec4 d4=rimW>.06?textureLod(uDetail,wp*8.40,0.):vec4(.5);
       float billow=.48*d1.r+.28*d2.r+.16*d3.r+.08*d4.r;
       float wisp=.30*d1.g+.30*d2.g+.24*d3.g+.16*d4.g;
       billowVal=billow;
       float filament=smoothstep(.16,.82,.38*billow+.62*wisp);
       float bud=textureLod(uDetail,wp*2.05,0.).r;
       signal*=mix(.86+.30*bud, .10+1.42*pow(filament,1.12)*(.82+.36*bud), clamp(rimW*1.25,0.,1.));
       float bSun=textureLod(uDetail,(wp+sun*.055)*1.62,0.).r-d2.r;
       float bSunFine=textureLod(uDetail,(wp+sun*.024)*3.80,0.).r-d3.r;
       microRelief=clamp(1.-(.72*bSun+.34*bSunFine)*(1.-rimW),.74,1.26);
       edgeTone=mix(.90+.20*billow,.94+.14*(.45*billow+.55*wisp),rimW);
     }
     float betaThick=scale*signal*signal*gain;
     float betaThin=hasThinChannel?(scaleThin*rawThin*rawThin*gain):0.;
     float betaTot=betaThick+betaThin;
     if(betaTot>0.000003){
       float physStep=stepLen*length(vec3(ray.xy,ray.z*invVert));
       vec2 light=(wA>.005?wA*sampleLitSeamless(qA):vec2(0.))+(wB>.005?wB*sampleLitSeamless(qB):vec2(0.));
       float skyVis=light.g;
       vec3 sunTone=mix(vec3(1.08,.82,.60),vec3(1.01,.995,.975),smoothstep(.14,.68,sun.z));
       float distFade=1.-exp(-pos*.009);

       if(heat){
         float transH=exp(-betaTot*physStep*1000.);
         vec3 srcH=mix(palette(betaTot),vec3(.62,.76,.90),distFade);
         L+=T*(1.-transH)*srcH;
         T*=transH;
       }else{
         // Separate optical integration for thick convective cores vs silky thin haze/veils
         float extThick=0.;
         vec3 srcThick=vec3(0.);
         if(betaThick>0.000003){
           float reliefW=1.-exp(-betaThick*125.);
           float coreOpaque=smoothstep(.003,.032,betaThick);
           float visExt=isFog?.52:mix(.18,.78,coreOpaque);
           extThick=betaThick*visExt;
           float slopeMod=1.;
           float screenShade=1.;
           if(!isFog && reliefW>.08){
             // Fast single-tap finite differences for micro-relief
             float gx=textureLod(uField,qSample+vec3(gradStep.x,0.,0.),0.).x
                     -textureLod(uField,qSample-vec3(gradStep.x,0.,0.),0.).x;
             float gy=textureLod(uField,qSample+vec3(0.,gradStep.y,0.),0.).x
                     -textureLod(uField,qSample-vec3(0.,gradStep.y,0.),0.).x;
             float gz=textureLod(uField,qSample+vec3(0.,0.,gradStep.z),0.).x
                     -textureLod(uField,qSample-vec3(0.,0.,gradStep.z),0.).x;
             vec3 nOut=normalize(vec3(-gx,-gy,-gz)+vec3(0.,0.,.0001));
             float ndotl=dot(nOut,sun);
             slopeMod=mix(1.,mix(.42,1.30,smoothstep(-.45,.65,ndotl)),.90*reliefW);
             float upSun1=textureLod(uField,qSample+sunQStep*.16,0.).x;
             float upSun2=textureLod(uField,qSample+sunQStep*.36,0.).x;
             float occ=max(0.,max(upSun1,upSun2)-rawSig);
             screenShade=1.-.46*reliefW*(1.-exp(-occ*4.8));
           }
           float ao=mix(.78,1.04,skyVis)*mix(.88,1.08,billowVal);
           float litSun=isFog?light.r:mix(light.r,max(light.r,.70),.16*(1.-reliefW));
           float litTerm=clamp(litSun*slopeMod*microRelief*screenShade*edgeTone*mix(1.,phase,.24), .22, 1.28);
           float cloudAmb=isFog?.55:(.22+.12*skyVis)*ao;
           float bodyLuma=(cloudAmb+.74*litTerm)*(.94+.10*sun.z);
           float warmDelta=clamp(litTerm-.85,-.25,.25);
           vec3 microTint=vec3(1.+.045*warmDelta, 1.+.012*warmDelta, 1.-.045*warmDelta);
           float surround=mix(.76,1.04,smoothstep(0.,.92,q.z));
           srcThick=(bodyLuma*surround*sunTone*microTint)*uTint;
         }

         float extThin=0.;
         vec3 srcThin=vec3(0.);
         if(betaThin>0.000003){
           // Silky translucent haze/veil: forward-scattering airlight, zero gritty noise
           extThin=betaThin*.30;
           vec2 lightT=(wA>.005?wA*sampleLitSeamless(qTA):vec2(0.))+(wB>.005?wB*sampleLitSeamless(qTB):vec2(0.));
           float thinLuma=(.44+.16*lightT.g+.38*mix(lightT.r,max(lightT.r,.72),.35)*mix(1.,phase,.18))*(.90+.12*sun.z);
           srcThin=(thinLuma*sunTone)*uThinTint;
         }

         float extTot=extThick+extThin;
         if(extTot>0.000001){
           vec3 source=(extThick*srcThick+extThin*srcThin)/extTot;
           source=mix(source,vec3(.62,.76,.90),distFade);
           float trans=exp(-extTot*physStep*1000.);
           L+=T*(1.-trans)*source;
           T*=trans;
         }
       }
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
     float sigT=hasThinChannel?textureLod(uThinField,q,0.).r:0.;
     float bVal=(scale*sig*sig+(hasThinChannel?scaleThin*sigT*sigT:0.))*gain;
     float edge=min(min(q.z,1.-q.z)*size.z,min(q.y,1.-q.y)*size.y);
     float mask=smoothstep(.00001,.002,bVal);
     outRGB=mix(outRGB,mix(vec3(.04,.35,.43),palette(bVal),mask),.13+.74*mask);
     outRGB=mix(outRGB,vec3(.48,1.,.93),1.-smoothstep(.002,.012,edge));
   }
 }
 outRGB=max(vec3(0),outRGB);
 // Soft knee roll-off matching cloudsim_reference soft_clip(knee=0.85)
 vec3 k=max(vec3(0.),outRGB-.85);
 outRGB=min(outRGB,vec3(.85))+.148*(1.-exp(-k/.148));
 color=vec4(pow(outRGB,vec3(1./2.2)),1.);
}
