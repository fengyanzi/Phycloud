'use strict';
const $=id=>document.getElementById(id), canvas=$('sky'), main=document.querySelector('main');
const rad=Math.PI/180;
let nx=scene.nx, ny=scene.ny, nz=scene.nz, dx=scene.dx, dz=scene.dz, scale=scene.scale;
let N=nx*ny, lxKm=scene.lx/1000, lyKm=scene.ly/1000, baseKm=scene.base/1000, topKm=(scene.base+scene.depth)/1000;
let padCells=Math.min(512,Math.max(64,Math.ceil((scene.base+scene.depth)/Math.tan(10*rad)/dx)+8));
let padKm=padCells*dx/1000;

let gl,prog,field,thinField=null,fieldTex,thinTex,lights,shade,groundTex,hasGround=false;
let activeSun,activeGain,worker,busy=false,desired=null;
const u={}, clamp=(v,a,b)=>Math.max(a,Math.min(b,v)), add=(a,b,k=1)=>a.map((x,i)=>x+b[i]*k);
let camera,cut=false,ready=false,drawID=0,highTimer,noticeTimer,sliderTimer;
let compareOn=false, compareSplit=0.5;
let animOn=false, simTime=0, lastAnimMs=0, animRAF=0;

// Studio mode state
let studioActive=!!scene.studioMode;
let currentVolId=null, currentGroundId=null, currentTier='preview';
let seedHistory=[];
let pendingThumbVolId=null;
let activeBatchId=null, batchPollTimer=null;

const projectedX=()=>((+$('pos').value+.5)*dx-scene.lx/2)/1000;
const beta=i=>scale*(field[i]/255)**2;
const vertScale=()=>+($('vscale')?.value||100)/100;

function syncDomainVars(){
  nx=scene.nx; ny=scene.ny; nz=scene.nz; dx=scene.dx; dz=scene.dz; scale=scene.scale;
  N=nx*ny;
  lxKm=scene.lx/1000; lyKm=scene.ly/1000; baseKm=scene.base/1000; topKm=(scene.base+scene.depth)/1000;
  padCells=Math.min(512,Math.max(64,Math.ceil((scene.base+scene.depth)/Math.tan(10*rad)/dx)+8));
  padKm=padCells*dx/1000;
}

function note(s){
  $('notice').textContent=s; $('notice').hidden=false;
  clearTimeout(noticeTimer); noticeTimer=setTimeout(()=>$('notice').hidden=true,3200);
}
function failure(e){
  $('loading').hidden=false; $('progress').textContent=e.message||String(e);
  console.error(e);
}

function buildDetail3D(seed,size=64){
  let s=seed>>>0;
  const rand=()=>{s=(Math.imul(1664525,s)+1013904223)>>>0;return s/4294967296;};
  const GRADS=new Float32Array([
    1,1,0,-1,1,0,1,-1,0,-1,-1,0,
    1,0,1,-1,0,1,1,0,-1,-1,0,-1,
    0,1,1,0,-1,1,0,1,-1,0,-1,-1
  ]);
  function makeGrad(n){const g=new Uint8Array(n*n*n);for(let i=0;i<g.length;i++)g[i]=(rand()*12)|0;return g;}
  function perlin3(g,n,x,y,z){
    const fx=x*n,fy=y*n,fz=z*n;
    const x0=Math.floor(fx)%n,y0=Math.floor(fy)%n,z0=Math.floor(fz)%n;
    const x1=(x0+1)%n,y1=(y0+1)%n,z1=(z0+1)%n;
    const dx=fx-Math.floor(fx),dy=fy-Math.floor(fy),dz=fz-Math.floor(fz);
    const ux=dx*dx*dx*(dx*(dx*6-15)+10),uy=dy*dy*dy*(dy*(dy*6-15)+10),uz=dz*dz*dz*(dz*(dz*6-15)+10);
    const n2=n*n;
    const dot=(ix,iy,iz,ax,ay,az)=>{const k=g[iz*n2+iy*n+ix]*3;return GRADS[k]*ax+GRADS[k+1]*ay+GRADS[k+2]*az;};
    const c000=dot(x0,y0,z0,dx,dy,dz),c100=dot(x1,y0,z0,dx-1,dy,dz);
    const c010=dot(x0,y1,z0,dx,dy-1,dz),c110=dot(x1,y1,z0,dx-1,dy-1,dz);
    const c001=dot(x0,y0,z1,dx,dy,dz-1),c101=dot(x1,y0,z1,dx-1,dy,dz-1);
    const c011=dot(x0,y1,z1,dx,dy-1,dz-1),c111=dot(x1,y1,z1,dx-1,dy-1,dz-1);
    const c00=c000+(c100-c000)*ux,c10=c010+(c110-c010)*ux;
    const c01=c001+(c101-c001)*ux,c11=c011+(c111-c011)*ux;
    const c0=c00+(c10-c00)*uy,c1=c01+(c11-c01)*uy;
    return .5+.5*clamp((c0+(c1-c0)*uz)*1.18,-1,1);
  }
  function makeWorleyPts(n){const pts=new Float32Array(n*n*n*3);for(let i=0;i<pts.length;i++)pts[i]=rand();return pts;}
  function worley(pts,n,x,y,z){
    const fx=x*n,fy=y*n,fz=z*n;
    const ix=Math.floor(fx),iy=Math.floor(fy),iz=Math.floor(fz);
    let minD=10;const n2=n*n;
    for(let dz=-1;dz<=1;dz++){
      const cz=(iz+dz+n)%n,oz=iz+dz-fz;
      for(let dy=-1;dy<=1;dy++){
        const cy=(iy+dy+n)%n,oy=iy+dy-fy;
        const row=cz*n2+cy*n;
        for(let dx=-1;dx<=1;dx++){
          const cx=(ix+dx+n)%n,idx=(row+cx)*3;
          const px=ix+dx+pts[idx]-fx,py=oy+pts[idx+1],pz=oz+pts[idx+2];
          const d=px*px+py*py+pz*pz;
          if(d<minD)minD=d;
        }
      }
    }
    return clamp(1-Math.sqrt(minD)*1.04,0,1);
  }
  const wPts1=makeWorleyPts(5),wPts2=makeWorleyPts(10);
  const pWisp1=makeGrad(6),pWisp2=makeGrad(12),pWisp3=makeGrad(24);
  const pCurlX1=makeGrad(6),pCurlX2=makeGrad(12),pCurlY1=makeGrad(6),pCurlY2=makeGrad(12);
  const out=new Uint8Array(size*size*size*4);
  let p=0;
  for(let z=0;z<size;z++){
    const fz=z/size;
    for(let y=0;y<size;y++){
      const fy=y/size;
      for(let x=0;x<size;x++){
        const fx=x/size;
        const w1=worley(wPts1,5,fx,fy,fz),w2=worley(wPts2,10,fx,fy,fz);
        const f1=perlin3(pWisp1,6,fx,fy,fz),f2=perlin3(pWisp2,12,fx,fy,fz),f3=perlin3(pWisp3,24,fx,fy,fz);
        const wisp=clamp(.52*f1+.31*f2+.17*f3,0,1);
        const billow=clamp(.58*w1+.28*w2+.14*f2,0,1);
        const cx=clamp(.65*perlin3(pCurlX1,6,fx,fy,fz)+.35*perlin3(pCurlX2,12,fx,fy,fz),0,1);
        const cy=clamp(.65*perlin3(pCurlY1,6,fx,fy,fz)+.35*perlin3(pCurlY2,12,fx,fy,fz),0,1);
        out[p++]=Math.round(billow*255);out[p++]=Math.round(wisp*255);
        out[p++]=Math.round(cx*255);out[p++]=Math.round(cy*255);
      }
    }
  }
  return {size,data:out};
}

function makeTexture(index,is3D,internal,format,data,repeat=false,w2=0,h2=0,d3=0){
  const target=is3D?gl.TEXTURE_3D:gl.TEXTURE_2D;
  const tex=gl.createTexture();
  gl.activeTexture(gl.TEXTURE0+index); gl.bindTexture(target,tex);
  gl.texParameteri(target,gl.TEXTURE_MIN_FILTER,repeat&&!is3D?gl.LINEAR_MIPMAP_LINEAR:gl.LINEAR);
  gl.texParameteri(target,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
  for(const axis of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T,gl.TEXTURE_WRAP_R]){
    gl.texParameteri(target,axis,repeat?gl.REPEAT:gl.CLAMP_TO_EDGE);
  }
  if(is3D)gl.texImage3D(target,0,internal,w2||nx,h2||ny,d3||nz,0,format,gl.UNSIGNED_BYTE,data);
  else gl.texImage2D(target,0,internal,w2||(repeat?256:nx+2*padCells),h2||(repeat?256:ny+2*padCells),0,format,gl.UNSIGNED_BYTE,data);
  if(repeat&&!is3D)gl.generateMipmap(target);
  return tex;
}

function computeThickChannel(totalQ, thinQ){
  if(!thinQ||!scene.hasThinChannel||!(scene.scaleThin>0))return totalQ;
  const out=new Uint8Array(totalQ.length);
  const invScale=1/Math.max(1e-8,scale);
  const sThin=scene.scaleThin;
  for(let i=0;i<totalQ.length;i++){
    const bTot=scale*(totalQ[i]/255)**2;
    const bThin=sThin*(thinQ[i]/255)**2;
    const bThick=Math.max(0,bTot-bThin);
    out[i]=Math.min(255,Math.round(Math.sqrt(bThick*invScale)*255));
  }
  return out;
}

function uploadVolumeTextures(){
  const thickData=computeThickChannel(field,thinField);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D,fieldTex);
  gl.texImage3D(gl.TEXTURE_3D,0,gl.R8,nx,ny,nz,0,gl.RED,gl.UNSIGNED_BYTE,thickData);
  gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_3D,thinTex);
  if(thinField&&scene.hasThinChannel){
    gl.texImage3D(gl.TEXTURE_3D,0,gl.R8,nx,ny,nz,0,gl.RED,gl.UNSIGNED_BYTE,thinField);
  }else{
    gl.texImage3D(gl.TEXTURE_3D,0,gl.R8,1,1,1,0,gl.RED,gl.UNSIGNED_BYTE,new Uint8Array([0]));
  }
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_3D,lights);
  gl.texImage3D(gl.TEXTURE_3D,0,gl.RG8,nx,ny,nz,0,gl.RG,gl.UNSIGNED_BYTE,null);
  gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D,shade);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.R8,nx+2*padCells,ny+2*padCells,0,gl.RED,gl.UNSIGNED_BYTE,null);
}

function loadGroundFromSrc(srcUrl, labelName){
  const img=new Image();
  img.onload=()=>{
    gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D,groundTex);
    gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,img);
    hasGround=true;
    if($('groundToggle')){$('groundToggle').disabled=false;$('groundToggle').checked=true;}
    if($('groundName')&&labelName)$('groundName').textContent=labelName;
    requestDraw();
  };
  img.src=srcUrl;
}

function setup(){
  gl=canvas.getContext('webgl2',{alpha:false,antialias:false,depth:false,preserveDrawingBuffer:true});
  if(!gl||gl.getParameter(gl.MAX_3D_TEXTURE_SIZE)<Math.max(nx,ny,nz))
    throw Error('此设备无法加载三维纹理。请用启用硬件加速的新版 Chrome 或 Edge 打开。');
  prog=gl.createProgram();
  function attach(type,src){
    const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);
    if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));
    gl.attachShader(prog,s);
  }
  attach(gl.VERTEX_SHADER,'#version 300 es\nvoid main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(2.*p-1.,0.,1.);}');
  attach(gl.FRAGMENT_SHADER,$('fragment').textContent);
  gl.linkProgram(prog);
  if(!gl.getProgramParameter(prog,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(prog));
  gl.useProgram(prog);
  for(const key of 'res eye forwardDir rightDir upDir sun uLow uHigh uTint uThinTint uPadKm uVertScale gain ortho quality slicePos scale scaleThin compareSplit uTime uEvolve uWindUV shadow gridOn heat cut detail useGround isFog hasThinChannel'.split(' '))
    u[key]=gl.getUniformLocation(prog,key);
  ['uField','uLit','uShade','uWaves','uDetail','uGround','uThinField'].forEach((k,i)=>gl.uniform1i(gl.getUniformLocation(prog,k),i));
  gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
  fieldTex=makeTexture(0,true,gl.R8,gl.RED,null,false,1,1,1);
  lights=makeTexture(1,true,gl.RG8,gl.RG,null,false,1,1,1);
  shade=makeTexture(2,false,gl.R8,gl.RED,null,false,1,1);
  thinTex=makeTexture(6,true,gl.R8,gl.RED,new Uint8Array([0]),false,1,1,1);
  for(const [unit,tex] of [[0,fieldTex],[1,lights],[6,thinTex]]){
    gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(gl.TEXTURE_3D,tex);
    gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_WRAP_S,gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_WRAP_T,gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_WRAP_R,gl.CLAMP_TO_EDGE);
  }
  if(field)uploadVolumeTextures();

  const randoms=new Uint8Array(256*256*2);
  let s=scene.seed||2035;
  for(let i=0;i<randoms.length;i++){s=(Math.imul(1664525,s)+1013904223)>>>0;randoms[i]=s>>>24;}
  makeTexture(3,false,gl.RG8,gl.RG,randoms,true);

  gl.activeTexture(gl.TEXTURE4);
  gl.bindTexture(gl.TEXTURE_3D,gl.createTexture());
  gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_WRAP_S,gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_WRAP_T,gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_WRAP_R,gl.REPEAT);
  const det=buildDetail3D((scene.seed||2035)+7919,64);
  gl.texImage3D(gl.TEXTURE_3D,0,gl.RGBA8,det.size,det.size,det.size,0,gl.RGBA,gl.UNSIGNED_BYTE,det.data);

  groundTex=makeTexture(5,false,gl.RGBA8,gl.RGBA,new Uint8Array([12,48,74,255]),false,1,1);
  const groundData=$('groundData')?.textContent?.trim();
  if(groundData)loadGroundFromSrc('data:image/jpeg;base64,'+groundData,'已嵌入底图');
  canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();failure(Error('显卡资源已释放，请刷新页面。'));});
}

function lightWorker(){
  let data,thinData,meta,pad;
  self.onmessage=({data:msg})=>{
    if(msg.field){data=msg.field;thinData=msg.thinField||null;meta=msg.scene;pad=msg.padCells;return;}
    if(!data||!meta)return;
    const {sun,gain}=msg,{nx,ny,nz,dx,dz,scale}=meta,n=nx*ny;
    const hasThin=!!(thinData&&meta.hasThinChannel&&meta.scaleThin>0);
    const scaleThin=meta.scaleThin||0;
    const a=sun[0]*dz/(sun[2]*dx),b=sun[1]*dz/(sun[2]*dx);
    const ix=Math.floor(a),iy=Math.floor(b),fx=a-ix,fy=b-iy;
    const mw=nx+2*pad,mh=ny+2*pad;
    const lit=new Uint8Array(n*nz*2),mask=new Uint8Array(mw*mh),vertical=new Float32Array(n);
    const ground=new Float32Array(mw*mh);
    let prev=new Float32Array(n),next=new Float32Array(n);
    const lut=new Float32Array(256), lutThin=new Float32Array(256);
    for(let i=0;i<256;i++){
      lut[i]=scale*(i/255)**2*gain*dz;
      lutThin[i]=scaleThin*(i/255)**2*gain*dz;
    }
    const inv=1/sun[2];
    const multiSun=t=>.52*Math.exp(-.95*t)+.34*Math.exp(-.24*t)+.14*Math.exp(-.055*t);
    const multiSky=t=>.55*Math.exp(-.32*t)+.45*Math.exp(-.09*t);
    for(let z=nz-1;z>=0;--z){
      const ox=pad-(z+.5)*a,oy=pad-(z+.5)*b;
      const X=Math.floor(ox),Y=Math.floor(oy),fxg=ox-X,fyg=oy-Y;
      const xy=X+Y*mw;
      for(let y=0;y<ny;y++){
        const sy=y+iy;
        for(let x=0;x<nx;x++){
          const k=y*nx+x,i=z*n+k,sx=x+ix,j=sy*nx+sx;
          let tau=0;
          if(sx>=0&&sx<nx-1&&sy>=0&&sy<ny-1){
            tau=(prev[j]*(1-fx)+prev[j+1]*fx)*(1-fy)+(prev[j+nx]*(1-fx)+prev[j+nx+1]*fx)*fy;
          }
          const d=lut[data[i]];
          if(d>0){
            const jg=xy+x+y*mw,slant=d*inv;
            // Thin haze scatters forward instead of casting harsh dark shadows on the ground
            let shSlant=slant;
            if(hasThin){
              const dT=Math.min(d,lutThin[thinData[i]]);
              shSlant=((d-dT)+.16*dT)*inv;
            }
            if(jg>=0&&jg+mw+1<ground.length){
              ground[jg]+=shSlant*(1-fxg)*(1-fyg);ground[jg+1]+=shSlant*fxg*(1-fyg);
              ground[jg+mw]+=shSlant*(1-fxg)*fyg;ground[jg+mw+1]+=shSlant*fxg*fyg;
            }
            lit[2*i]=Math.round(255*multiSun(tau+.5*slant));
            lit[2*i+1]=Math.round(255*multiSky(vertical[k]+.5*d));
          }else{
            lit[2*i]=tau>0?Math.round(255*multiSun(tau)):255;
            lit[2*i+1]=vertical[k]>0?Math.round(255*multiSky(vertical[k])):255;
          }
          next[k]=tau+d*inv;
          vertical[k]+=d;
        }
      }
      [prev,next]=[next,prev];
    }
    const direct=new Float32Array(mw*mh),tmp=new Float32Array(mw*mh);
    for(let i=0;i<direct.length;i++)direct[i]=.78*Math.exp(-.42*ground[i])+.22*Math.exp(-.16*ground[i]);
    const r=2,win=2*r+1;
    for(let y=0;y<mh;y++){
      const row=y*mw;let acc=direct[row]*(r+1);
      for(let x=1;x<=r;x++)acc+=direct[row+Math.min(mw-1,x)];
      for(let x=0;x<mw;x++){
        tmp[row+x]=acc/win;
        acc+=direct[row+Math.min(mw-1,x+r+1)]-direct[row+Math.max(0,x-r)];
      }
    }
    for(let x=0;x<mw;x++){
      let acc=tmp[x]*(r+1);
      for(let y=1;y<=r;y++)acc+=tmp[Math.min(mh-1,y)*mw+x];
      for(let y=0;y<mh;y++){
        const idx=y*mw+x;
        mask[idx]=Math.round(255*(.78*direct[idx]+.22*(acc/win)));
        acc+=tmp[Math.min(mh-1,y+r+1)*mw+x]-tmp[Math.max(0,y-r)*mw+x];
      }
    }
    self.postMessage({lit,mask,sun,gain,nx,ny,nz,pad},[lit.buffer,mask.buffer]);
  };
}

function runLight(){
  if(!desired||busy||!worker||!field)return;
  busy=true;worker.postMessage(desired);desired=null;
}
function requestLight(){
  const a=+$('az').value*rad,e=+$('elev').value*rad;
  desired={sun:[Math.sin(a)*Math.cos(e),Math.cos(a)*Math.cos(e),Math.sin(e)],gain:+$('gain').value/100};
  runLight();
}
function installLight({data:{lit,mask,sun,gain,nx:lnx,ny:lny,nz:lnz,pad:lpad}}){
  busy=false;
  if(lnx!==nx||lny!==ny||lnz!==nz||lpad!==padCells){runLight();return;}
  activeSun=sun;activeGain=gain;
  gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_3D,lights);
  gl.texSubImage3D(gl.TEXTURE_3D,0,0,0,0,nx,ny,nz,gl.RG,gl.UNSIGNED_BYTE,lit);
  gl.activeTexture(gl.TEXTURE2);gl.bindTexture(gl.TEXTURE_2D,shade);
  gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,nx+2*padCells,ny+2*padCells,gl.RED,gl.UNSIGNED_BYTE,mask);
  ready=true;draw(false);$('loading').hidden=true;
  if(pendingThumbVolId&&pendingThumbVolId===currentVolId){
    captureHistoryThumb(pendingThumbVolId);
    pendingThumbVolId=null;
  }
  runLight();
}

function preset(id){
  const ar=Math.max(.2,canvas.clientWidth/Math.max(1,canvas.clientHeight));
  const span=Math.max(lxKm,lyKm), midZ=.5*(baseKm+topKm)*vertScale();
  const [yaw,pitch,d,t]={
    oblique:[22,25,span*.77,[-lxKm*.07,-lyKm*.015,midZ]],
    top:[90,90,Math.max(lyKm*.56,lxKm*.53/ar)/.397,[0,0,midZ]],
    along:[0,6.5,span*.72,[0,0,midZ]],
    side:[90,9,span*.64,[0,0,midZ]],
    base:[8,baseKm>0.1?-8:8,span*.38,[0,lyKm*.11,midZ]],
    near:[39,15,span*.22,[lxKm*.13,lyKm*.13,midZ]]
  }[id];
  camera={yaw,pitch,d,t,top:id==='top'};
  document.querySelectorAll('[data-cam]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.cam===id));
  requestDraw();
}
function basis(){
  const a=camera.yaw*rad,e=camera.pitch*rad,c=Math.cos(a),s=Math.sin(a),v=Math.cos(e),w=Math.sin(e);
  const f=[c*v,s*v,-w],r=[s,-c,0],up=[c*w,s*w,v];
  return {f,r,up,eye:add(camera.t,f,-camera.d)};
}
function qualitySetting(){
  const qv=+($('qual')?.value||2);
  return qv===1?{maxW:1280,maxH:800,step:1.05}:qv===3?{maxW:2560,maxH:1600,step:.44}:{maxW:2048,maxH:1280,step:.58};
}
function draw(low){
  if(!ready)return;
  const W=canvas.clientWidth,H=canvas.clientHeight;
  const qs=qualitySetting();
  let fac=Math.min(devicePixelRatio,(low?960:qs.maxW)/W,(low?640:qs.maxH)/H);
  const w=Math.max(1,Math.round(W*fac)),h=Math.max(1,Math.round(H*fac));
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
  gl.viewport(0,0,w,h);
  const {f,r,up,eye}=basis();
  const vs=vertScale();
  gl.uniform2f(u.res,w,h);gl.uniform3fv(u.eye,eye);
  gl.uniform3fv(u.forwardDir,f);gl.uniform3fv(u.rightDir,r);gl.uniform3fv(u.upDir,up);
  gl.uniform3fv(u.sun,activeSun);
  gl.uniform3f(u.uLow,-lxKm/2,-lyKm/2,baseKm);
  gl.uniform3f(u.uHigh,lxKm/2,lyKm/2,topKm);
  const tint=scene.tint||[1,1,1];
  const thinTint=scene.thinTint||[.90,.94,.99];
  gl.uniform3f(u.uTint,tint[0],tint[1],tint[2]);
  gl.uniform3f(u.uThinTint,thinTint[0],thinTint[1],thinTint[2]);
  gl.uniform1f(u.uPadKm,padKm);gl.uniform1f(u.uVertScale,vs);
  gl.uniform1f(u.ortho,camera.top?camera.d*.397:0);
  gl.uniform1f(u.gain,activeGain);gl.uniform1f(u.scale,scale);
  gl.uniform1f(u.scaleThin,scene.scaleThin||0);
  gl.uniform1f(u.compareSplit,compareOn?compareSplit:0);
  const windSpd=(scene.cfg?.wind_speed??8)*(+($('windMul')?.value??120)/100);
  const windRad=(+($('windDir')?.value??35))*rad;
  // Visual time-lapse factor (18x real-time) for smooth observable cloud drift across km-scale domain
  const advSpeed=windSpd*18.0;
  gl.uniform1f(u.uTime,simTime);
  gl.uniform1f(u.uEvolve,+($('evolveRate')?.value??80)/100);
  gl.uniform2f(u.uWindUV,advSpeed*Math.cos(windRad)/Math.max(100,scene.lx),advSpeed*Math.sin(windRad)/Math.max(100,scene.ly));
  gl.uniform1f(u.quality,low?1.7:qs.step);gl.uniform1f(u.slicePos,projectedX());
  gl.uniform1i(u.gridOn,$('grid').checked);gl.uniform1i(u.shadow,$('shadow').checked);
  gl.uniform1i(u.heat,$('heat').checked);gl.uniform1i(u.cut,cut);
  gl.uniform1i(u.useGround,hasGround&&$('groundToggle')?.checked);
  gl.uniform1i(u.isFog,!!scene.isFog);
  gl.uniform1i(u.hasThinChannel,!!(thinField&&scene.hasThinChannel));
  gl.uniform1i(u.detail,$('detail').checked&&!$('heat').checked&&!cut);
  gl.drawArrays(gl.TRIANGLES,0,3);
  $('camera').textContent=(camera.top?'正交俯视':'俯角 '+camera.pitch.toFixed(1)+'°')+'  视距 '+camera.d.toFixed(2)+' km';
}
function requestDraw(low=false){
  if(!ready)return;
  if(drawID)cancelAnimationFrame(drawID);
  clearTimeout(highTimer);
  drawID=requestAnimationFrame(()=>{drawID=0;draw(low);});
  if(low)highTimer=setTimeout(()=>requestDraw(),170);
}
function cameraUpdate(){
  const vs=vertScale();
  camera.t[0]=clamp(camera.t[0],-lxKm*.5,lxKm*.5);camera.t[1]=clamp(camera.t[1],-lyKm*.5,lyKm*.5);
  camera.t[2]=clamp(camera.t[2],Math.max(.05,baseKm*vs*.3),Math.max(1.2,topKm*vs*1.15));
  camera.d=clamp(camera.d,.18,Math.max(27,Math.max(lxKm,lyKm)*2.2*canvas.clientHeight/Math.max(1,canvas.clientWidth)));
  const min=Math.asin(clamp((.03-camera.t[2])/camera.d,-1,0))/rad;
  camera.pitch=clamp(camera.pitch,min,90);
  requestDraw(true);
}
function zoom(f){camera.d*=f;cameraUpdate();}
function focus(e){
  if(!field)return;
  const rect=canvas.getBoundingClientRect(),{eye,f,r,up}=basis(),vs=vertScale();
  const sx=(2*(e.clientX-rect.left)-rect.width)/rect.height,sy=1-2*(e.clientY-rect.top)/rect.height;
  const side=add(r.map(a=>a*sx),up,sy);
  const origin=camera.top?add(eye,side,.397*camera.d):eye;
  const ray=camera.top?f:add(f,side,.397);
  let pt=null;
  for(let d=.05;d<camera.d+16;d+=.012){
    const p=add(origin,ray,d);
    const x=Math.floor((1000*p[0]+scene.lx/2)/dx),y=Math.floor((1000*p[1]+scene.ly/2)/dx),z=Math.floor((1000*p[2]/vs-scene.base)/dz);
    if(cut&&(eye[0]-projectedX())*(p[0]-projectedX())>0)continue;
    if(x>=0&&x<nx&&y>=0&&y<ny&&z>=0&&z<nz&&beta(z*N+y*nx+x)>.0015){pt=p;break;}
  }
  camera.t=pt||add(origin,ray,camera.d);zoom(.55);
}
function navigation(){
  const pts=new Map();
  canvas.oncontextmenu=e=>e.preventDefault();
  canvas.onwheel=e=>{e.preventDefault();zoom(Math.exp(clamp(e.deltaY*.001,-.55,.55)));};
  canvas.ondblclick=focus;
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);pts.set(e.pointerId,[e.clientX,e.clientY]);};
  canvas.onpointerup=canvas.onpointercancel=canvas.onlostpointercapture=e=>pts.delete(e.pointerId);
  canvas.onpointermove=e=>{
    const old=pts.get(e.pointerId);if(!old)return;
    const x=e.clientX,y=e.clientY;
    pts.set(e.pointerId,[x,y]);
    if(pts.size>1){
      const [a,b]=[...pts].find(([id])=>id!==e.pointerId)[1];
      zoom(Math.hypot(a-old[0],b-old[1])/Math.max(1,Math.hypot(a-x,b-y)));return;
    }
    const mx=x-old[0],my=y-old[1];
    if(e.buttons===2||e.shiftKey){
      const {r}=basis(),v=.794*camera.d/canvas.clientHeight;
      camera.t=add(add(camera.t,r,-v*mx),[-r[1],r[0],0],v*my);
    }else{
      camera.top=false;camera.yaw+=mx*.25;camera.pitch+=my*.22;
      document.querySelectorAll('[data-cam]').forEach(b=>b.setAttribute('aria-pressed',false));
    }
    cameraUpdate();
  };
  window.addEventListener('resize',()=>{requestDraw(true);plot();});
}
function plot(){
  const c=$('plot'),w=c.clientWidth,h=c.clientHeight;
  if(!field||!w||!h)return;
  const dpr=Math.min(devicePixelRatio,2);
  c.width=Math.round(w*dpr);c.height=Math.round(h*dpr);
  const ctx=c.getContext('2d');ctx.scale(dpr,dpr);
  const off=document.createElement('canvas');off.width=ny;off.height=nz;
  const src=off.getContext('2d'),pixels=src.createImageData(ny,nz);
  const x=clamp(+$('pos').value,0,nx-1),gain=+$('gain').value/100;
  $('plotLabel').textContent='β / m⁻¹';
  for(let z=0;z<nz;z++)for(let y=0;y<ny;y++){
    const v=Math.min(1,Math.sqrt(beta(z*N+y*nx+x)*gain/.088)),i=((nz-1-z)*ny+ny-1-y)*4;
    const a=Math.min(1,v/.48),b=clamp((v-.48)/.52,0,1);
    pixels.data[i]=10+20*a+218*b;pixels.data[i+1]=35+184*a-7*b;
    pixels.data[i+2]=56+134*a-93*b;pixels.data[i+3]=255;
  }
  src.putImageData(pixels,0,0);
  ctx.drawImage(off,46,5,w-50,h-21);
  ctx.font='10px Consolas, monospace';ctx.fillStyle='#BCD9E5';ctx.textAlign='right';
  ctx.fillText(Math.round(scene.base+scene.depth)+' m',42,11);ctx.fillText(Math.round(scene.base)+' m',42,h-16);
  ctx.strokeStyle='#b9dcef26';ctx.lineWidth=1;
  for(let i=0;i<=4;i++){
    const sx=46+(w-50)*i/4;ctx.beginPath();ctx.moveTo(sx,5);ctx.lineTo(sx,h-16);ctx.stroke();
    ctx.textAlign=i===0?'left':i===4?'right':'center';
    ctx.fillText(i===0?lyKm.toFixed(2)+' km':(lyKm*(4-i)/4).toFixed(1),sx,h-3);
  }
}
function bar(id){
  const elm=$(id);if(!elm)return;
  const n=+elm.value;
  elm.style.setProperty('--progress',100*(n-elm.min)/(elm.max-elm.min)+'%');
  const out=$(id+'Out');if(!out)return;
  if(id==='pos')out.textContent=((n+.5)*dx/1000).toFixed(3)+' km';
  else if(id==='gain'||id==='vscale'||id==='windMul'||id==='evolveRate')out.textContent=(n/100).toFixed(2)+' ×';
  else if(id==='qual')out.textContent=n===1?'流畅':n===3?'精细':'标准';
  else if(id==='amtSlider')out.textContent=(n/100).toFixed(2);
  else out.textContent=n+'°';
}
let previousView;
function toggleCut(on){
  if(cut===on)return;
  cut=on;$('slice').setAttribute('aria-pressed',on);$('slice').textContent=on?'恢复全景':'剖开云层';
  if(on){
    previousView={camera,id:document.querySelector('[data-cam][aria-pressed=true]')?.dataset.cam};
    preset('along');camera.pitch=10;camera.d=Math.max(lxKm,lyKm)*.60;camera.t[0]=projectedX();
    note('剖面按消光系数着色，光照和地表云影保留完整云体的贡献。');
  }else if(previousView){
    camera=previousView.camera;
    document.querySelectorAll('[data-cam]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.cam===previousView.id));
  }
  detailState();
  requestDraw();
}
function detailState(){
  $('detail').disabled=cut||$('heat').checked||!!scene.isFog;
  $('detail').parentElement.style.opacity=$('detail').disabled?'.46':'1';
}
function fold(id,btn,closed){
  if(!$(id)||!$(btn))return;
  $(id).classList.toggle('closed',closed);$(btn).textContent=closed?'＋':'−';
  $(btn).setAttribute('aria-expanded',!closed);plot();
}
function updateMetaUI(){
  const title=scene.title||'积云云街';
  document.title=title+' · PhyCloud 3D';
  $('brandTitle').textContent=title;
  $('loadTitle').textContent=title;
  $('gridTag').textContent=nx+' × '+ny+' × '+nz;
  $('dxTag').textContent='· '+dx.toFixed(0)+' m / '+dz.toFixed(1)+' m';
  $('thinBadge').hidden=!(thinField&&scene.hasThinChannel);
  $('statDomain').textContent=lxKm.toFixed(2)+' × '+lyKm.toFixed(2)+' km';
  $('statVert').textContent=Math.round(scene.base)+' – '+Math.round(scene.base+scene.depth)+' m';
  $('statWind').textContent=(scene.cfg?.wind_speed??8)+' m/s';
  $('pitch').textContent=(scene.pitchSpectrum/1000).toFixed(3)+' km';
  if($('statCov')){
    $('statCov').textContent=((scene.fraction||0)*100).toFixed(1)+'% / τ '+(scene.tauMean||0).toFixed(2);
  }
  $('pos').max=String(Math.max(1,nx-1));
  const defPos=Math.min(Math.max(0,nx-1),Math.round(nx*.65));
  $('pos').value=String(defPos);$('pos').defaultValue=String(defPos);
  bar('pos');
  if($('vscale')&&scene.defaultVertScale){
    const dv=String(Math.round(scene.defaultVertScale*100));
    $('vscale').value=dv;$('vscale').defaultValue=dv;bar('vscale');
  }
  detailState();
}

function setupCompareBar(){
  const barEl=$('compareBar');
  const btn=$('compareBtn');
  const setSplit=px=>{
    const rect=main.getBoundingClientRect();
    compareSplit=clamp((px-rect.left)/Math.max(1,rect.width),0.05,0.95);
    barEl.style.left=(compareSplit*100).toFixed(2)+'%';
    requestDraw(true);
  };
  btn.onclick=()=>{
    compareOn=!compareOn;
    btn.setAttribute('aria-pressed',compareOn);
    barEl.hidden=!compareOn;
    barEl.style.left=(compareSplit*100).toFixed(2)+'%';
    if(compareOn&&!hasGround)note('已开启对比：可点击顶部「底图」或拖入图片加载遥感底图。');
    requestDraw();
  };
  let dragging=false;
  barEl.onpointerdown=e=>{dragging=true;barEl.setPointerCapture(e.pointerId);setSplit(e.clientX);};
  barEl.onpointermove=e=>{if(dragging)setSplit(e.clientX);};
  barEl.onpointerup=barEl.onpointercancel=()=>{dragging=false;requestDraw(false);};
}

async function handleLocalGroundFile(file){
  if(!file)return;
  const objUrl=URL.createObjectURL(file);
  loadGroundFromSrc(objUrl,file.name);
  note('已加载遥感底图：'+file.name);
  if(studioActive){
    try{
      const fd=new FormData();fd.append('file',file);
      const res=await fetch('/api/upload-ground',{method:'POST',body:fd});
      if(res.ok){
        const info=await res.json();
        currentGroundId=info.id;
        const sel=$('groundSelect');
        if(sel){
          const opt=document.createElement('option');
          opt.value=info.id;opt.textContent=info.name+' ('+info.width+'×'+info.height+')';
          sel.appendChild(opt);sel.value=info.id;
        }
      }
    }catch(err){console.warn('upload-ground failed',err);}
  }
}

function setupGroundUpload(){
  $('uploadBtn').onclick=()=>$('groundFile').click();
  $('groundFile').onchange=e=>{if(e.target.files?.[0])handleLocalGroundFile(e.target.files[0]);e.target.value='';};
  main.addEventListener('dragover',e=>{e.preventDefault();main.classList.add('dragover');});
  main.addEventListener('dragleave',()=>main.classList.remove('dragover'));
  main.addEventListener('drop',e=>{
    e.preventDefault();main.classList.remove('dragover');
    const f=e.dataTransfer?.files?.[0];
    if(f&&f.type.startsWith('image/'))handleLocalGroundFile(f);
  });
}

function currentViewPayload(){
  const {f,r,up,eye}=basis();
  const a=+$('az').value*rad,e=+$('elev').value*rad;
  return {
    kind:'phycloud-view',
    cloudType:scene.cloudType||'streets',
    seed:scene.seed,
    width:canvas.width,height:canvas.height,
    eye,forward:f,right:r,up,
    ortho:camera.top?camera.d*.397:0,
    fovY:.397,
    sun:[Math.sin(a)*Math.cos(e),Math.cos(a)*Math.cos(e),Math.sin(e)],
    elevation:+$('elev').value,azimuth:+$('az').value,
    gain:+$('gain').value/100,
    vertScale:vertScale(),
    lx:scene.lx,ly:scene.ly,base:scene.base,depth:scene.depth
  };
}

function updateAnimUI(){
  if($('animBtn')){
    $('animBtn').setAttribute('aria-pressed',animOn);
    const sp=$('animBtn').querySelector('span');if(sp)sp.textContent=animOn?'暂停':'动态';
  }
  if($('animToggleBtn'))$('animToggleBtn').textContent=animOn?'⏸ 暂停动态':'▶ 播放动态';
  if($('animClock'))$('animClock').textContent='t = '+simTime.toFixed(1)+' s';
}
function animLoop(now){
  if(!animOn){animRAF=0;return;}
  if(!document.hidden && ready){
    const dt=lastAnimMs?Math.min(.1,(now-lastAnimMs)/1000):0;
    simTime+=dt;
    if($('animClock'))$('animClock').textContent='t = '+simTime.toFixed(1)+' s';
    draw(false);
  }
  lastAnimMs=now;
  animRAF=requestAnimationFrame(animLoop);
}
function setAnim(on){
  animOn=!!on;
  updateAnimUI();
  if(animOn){
    lastAnimMs=performance.now();
    if(!animRAF)animRAF=requestAnimationFrame(animLoop);
  }else if(animRAF){
    cancelAnimationFrame(animRAF);animRAF=0;
    requestDraw(false);
  }
}
function resetAnimTime(){
  simTime=0;
  updateAnimUI();
  requestDraw(false);
}

function installUI(){
  updateMetaUI();
  if($('windDir')&&typeof scene.cfg?.wind_deg==='number'){
    const wd=String(Math.round(((scene.cfg.wind_deg%360)+360)%360));
    $('windDir').value=wd;$('windDir').defaultValue=wd;
  }
  for(const id of ['pos','elev','az','gain','vscale','qual','amtSlider','windMul','windDir','evolveRate']){
    if(!$(id))continue;
    bar(id);
    $(id).oninput=()=>{
      bar(id);
      if(id==='pos'){plot();if(cut){camera.t[0]=projectedX();requestDraw(true);}return;}
      if(id==='vscale'||id==='qual'||id==='windMul'||id==='windDir'||id==='evolveRate'){requestDraw(true);return;}
      if(id==='amtSlider')return;
      if(id==='gain')plot();
      clearTimeout(sliderTimer);sliderTimer=setTimeout(requestLight,90);
    };
  }
  if($('animBtn'))$('animBtn').onclick=()=>setAnim(!animOn);
  if($('animToggleBtn'))$('animToggleBtn').onclick=()=>setAnim(!animOn);
  if($('animResetBtn'))$('animResetBtn').onclick=()=>resetAnimTime();
  updateAnimUI();
  $('plot').onpointermove=e=>{
    if(!field)return;
    const r=$('plot').getBoundingClientRect(),c=$('profile').getBoundingClientRect();
    const j=ny-1-Math.floor(ny*(e.clientX-r.left-46)/(r.width-50));
    const k=nz-1-Math.floor(nz*(e.clientY-r.top-5)/(r.height-21));
    const tip=$('tip');tip.hidden=j<0||j>=ny||k<0||k>=nz;
    if(tip.hidden)return;
    const v=beta(k*N+j*nx+(+$('pos').value))*$('gain').value/100;
    tip.textContent='y '+((j+.5)*dx/1000).toFixed(2)+' km  '+(scene.base+(k+.5)*dz).toFixed(0)+' m  β '+v.toFixed(5)+' m⁻¹';
    tip.style.left=clamp(e.clientX-c.left-120,5,c.width-tip.offsetWidth-5)+'px';tip.style.top=(e.clientY-c.top-37)+'px';
  };
  $('plot').onpointerleave=()=>$('tip').hidden=true;
  for(const id of ['shadow','heat','grid','detail','groundToggle']){
    if($(id))$(id).onchange=()=>{detailState();requestDraw();};
  }
  for(const b of document.querySelectorAll('[data-cam]'))b.onclick=()=>preset(b.dataset.cam);
  $('slice').onclick=()=>toggleCut(!cut);
  $('viewToggle').onclick=()=>{
    $('viewToggle').setAttribute('aria-pressed',!main.classList.toggle('hideControls'));plot();
  };
  for(const [id,btn] of [['panel','fold'],['profile','pfold'],['studioPanel','sfold']]){
    if(!$(id)||!$(btn))continue;
    fold(id,btn,id!=='studioPanel'&&(innerWidth<740||innerHeight<590));
    $(btn).onclick=()=>fold(id,btn,!$(id).classList.contains('closed'));
  }
  $('reset').onclick=()=>{
    setAnim(false);simTime=0;
    for(const id of ['elev','az','gain','pos','vscale','qual','windMul','windDir','evolveRate']){if($(id)){$(id).value=$(id).defaultValue;bar(id);}}
    for(const id of ['shadow','grid','heat','detail'])$(id).checked=$(id).defaultChecked;
    if($('groundToggle'))$('groundToggle').checked=hasGround;
    if(compareOn)$('compareBtn').click();
    if(main.classList.contains('hideControls'))$('viewToggle').click();
    updateAnimUI();
    toggleCut(false);detailState();preset('oblique');plot();requestLight();
  };
  $('full').onclick=async()=>{
    try{if(!document.fullscreenElement)await document.documentElement.requestFullscreen();
        else await document.exitFullscreen();}
    catch(e){note('当前窗口限制了全屏，请用浏览器打开后按 F11。');}
  };
  if($('exportView'))$('exportView').onclick=()=>{
    if(!ready){note('场景还在载入。');return;}
    const payload=currentViewPayload();
    const blob=new Blob([JSON.stringify(payload)],{type:'application/json'});
    const link=document.createElement('a');link.href=URL.createObjectURL(blob);
    link.download='PhyCloudView_'+(scene.cloudType||'streets')+'_'+scene.seed+'.json';link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),15000);
    note('已下载相机 JSON。离线出图：python -m street3d.still --volume streets.npz --view 该文件');
  };
  $('save').onclick=()=>{
    if(!ready||busy||desired){note('正在更新光照，请稍后再导出。');return;}
    draw(false);canvas.toBlob(blob=>{
      if(!blob)return;
      const a=document.createElement('a');a.href=URL.createObjectURL(blob);
      a.download='PhyCloud3D_'+(scene.cloudType||'streets')+'_'+scene.seed+'_'+Date.now()+'.png';a.click();
      setTimeout(()=>URL.revokeObjectURL(a.href),15000);
    });
  };
  window.addEventListener('keydown',e=>{
    if(e.metaKey||e.ctrlKey||e.altKey)return;
    if(['INPUT','SELECT','TEXTAREA'].includes(document.activeElement?.tagName))return;
    if(e.code==='Space'){e.preventDefault();setAnim(!animOn);return;}
    const id={r:'reset',h:'viewToggle',f:'full'}[e.key.toLowerCase()];if(id)$(id).click();
  });
  setupCompareBar();
  setupGroundUpload();
  detailState();preset('oblique');navigation();plot();
}

async function gunzipBytes(buf){
  const stream=new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}
async function gunzipBase64(b64){
  const s=atob(b64),compressed=new Uint8Array(s.length);
  for(let i=0;i<s.length;i++)compressed[i]=s.charCodeAt(i);
  return gunzipBytes(compressed);
}

// ---------------------------------------------------------------------------
// Studio Mode: Interactive Generation, Seed Filmstrip, Offline Ultra & Batch
// ---------------------------------------------------------------------------
function renderFilmstrip(){
  const box=$('filmstrip');if(!box)return;
  $('histCount').textContent=seedHistory.length+' 条';
  box.innerHTML='';
  for(const item of seedHistory){
    const div=document.createElement('div');
    div.className='seed-card'+(item.volId===currentVolId?' active':'');
    div.title=item.title+' · seed '+item.seed+' · 覆盖率 '+(item.fraction*100).toFixed(1)+'%';
    const img=document.createElement('img');img.src=item.thumb||'';
    const sp=document.createElement('span');sp.textContent='#'+item.seed;
    div.appendChild(img);div.appendChild(sp);
    div.onclick=()=>restoreFromHistory(item);
    box.appendChild(div);
  }
}

function captureHistoryThumb(volId){
  const item=seedHistory.find(x=>x.volId===volId);
  if(!item)return;
  const off=document.createElement('canvas');off.width=160;off.height=120;
  off.getContext('2d').drawImage(canvas,0,0,160,120);
  item.thumb=off.toDataURL('image/jpeg',0.72);
  renderFilmstrip();
}

async function applyHotVolume(meta, fieldBytes, thinBytes, volId){
  Object.assign(scene, meta);
  syncDomainVars();
  field=fieldBytes;
  thinField=thinBytes||null;
  currentVolId=volId;
  uploadVolumeTextures();
  updateMetaUI();
  plot();
  worker.postMessage({field,thinField,scene,padCells});
  pendingThumbVolId=volId;
  requestLight();
}

async function restoreFromHistory(item){
  if(item.volId===currentVolId)return;
  try{
    $('progress').textContent='正在切换历史种子 #'+item.seed+'…';
    $('loading').hidden=false;
    const fRes=await fetch('/api/volume/'+item.volId+'/field');
    if(!fRes.ok)throw Error('缓存已过期，请点击重新生成');
    const fBytes=await gunzipBytes(await fRes.arrayBuffer());
    let tBytes=null;
    if(item.meta.hasThinChannel){
      const tRes=await fetch('/api/volume/'+item.volId+'/thin');
      if(tRes.ok)tBytes=await gunzipBytes(await tRes.arrayBuffer());
    }
    $('seedInput').value=String(item.seed);
    await applyHotVolume(item.meta,fBytes,tBytes,item.volId);
    renderFilmstrip();
  }catch(e){
    $('loading').hidden=true;note(e.message||String(e));
  }
}

async function studioGenerate(overrideSeed){
  const custom=$('customRecipe').value.trim();
  const cloudType=custom||$('cloudSelect').value||'thin_cumulus';
  const seed=overrideSeed!==undefined?overrideSeed:(+$('seedInput').value||2035);
  $('seedInput').value=String(seed);
  const amount=+$('amtSlider').value/100;
  $('genBtn').disabled=true;$('rerollBtn').disabled=true;
  $('progress').textContent='正在生成 '+cloudType+' (seed '+seed+')…';
  $('loading').hidden=false;
  try{
    const res=await fetch('/api/generate',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({
        cloudType,seed,amount,
        perfPreset:currentTier,
        groundId:currentGroundId||null
      })
    });
    if(!res.ok){
      const err=await res.json().catch(()=>({detail:res.statusText}));
      throw Error(err.detail||'生成失败');
    }
    const info=await res.json();
    $('genTime').textContent=info.elapsedSec+'s';
    const fRes=await fetch('/api/volume/'+info.volumeId+'/field');
    const fBytes=await gunzipBytes(await fRes.arrayBuffer());
    let tBytes=null;
    if(info.hasThin){
      const tRes=await fetch('/api/volume/'+info.volumeId+'/thin');
      if(tRes.ok)tBytes=await gunzipBytes(await tRes.arrayBuffer());
    }
    if(info.groundDataUrl)loadGroundFromSrc(info.groundDataUrl);
    seedHistory.unshift({
      volId:info.volumeId,seed:info.meta.seed,cloudType:info.meta.cloudType,
      title:info.meta.title,fraction:info.meta.fraction,tauMean:info.meta.tauMean,
      meta:info.meta,thumb:''
    });
    if(seedHistory.length>12)seedHistory=seedHistory.slice(0,12);
    await applyHotVolume(info.meta,fBytes,tBytes,info.volumeId);
    renderFilmstrip();
    note('生成完成：'+info.meta.title+'（耗时 '+info.elapsedSec+'s）');
  }catch(e){
    $('loading').hidden=true;note(e.message||String(e));
  }finally{
    $('genBtn').disabled=false;$('rerollBtn').disabled=false;
  }
}

async function initStudio(){
  $('studioPanel').hidden=false;
  $('batchBtn').hidden=false;
  $('ultraBtn').hidden=false;
  const sys=await (await fetch('/api/system')).json();
  const hw=sys.hardware;
  $('hwText').textContent=hw.cuda
    ? (hw.gpuName+' ('+hw.vramGb+' GB) · 推荐 '+hw.presets[hw.recommended].label)
    : ('CPU '+hw.cpuCores+' 核 / '+hw.ramGb+' GB · 推荐 '+hw.presets[hw.recommended].label);

  currentTier=hw.recommended||'preview';
  document.querySelectorAll('#tierGrid .tier-btn').forEach(btn=>{
    btn.classList.toggle('active',btn.dataset.tier===currentTier);
    btn.onclick=()=>{
      currentTier=btn.dataset.tier;
      document.querySelectorAll('#tierGrid .tier-btn').forEach(b=>b.classList.toggle('active',b===btn));
      if(currentTier==='offline_ultra')$('ultraModal').hidden=false;
    };
  });

  // Populate cloud catalog
  const sel=$('cloudSelect');sel.innerHTML='';
  const batchChips=$('batchRecipes');batchChips.innerHTML='';
  const defaultBatch=new Set(['thin_cumulus','haze_cumulus_cirrus','mist_broken_sc_cirrus','veil_cumulus']);
  for(const grp of sys.catalog){
    const og=document.createElement('optgroup');og.label=grp.group;
    for(const item of grp.items){
      const opt=document.createElement('option');opt.value=item.id;opt.textContent=item.label+' ('+item.id+')';
      if(item.id==='thin_cumulus')opt.selected=true;
      og.appendChild(opt);
      const chip=document.createElement('span');
      chip.className='chip'+(defaultBatch.has(item.id)?' on':'');
      chip.dataset.id=item.id;chip.textContent=item.label;
      chip.onclick=()=>chip.classList.toggle('on');
      batchChips.appendChild(chip);
    }
    sel.appendChild(og);
  }

  // Populate built-in ground maps
  const gsel=$('groundSelect');
  for(const g of sys.grounds){
    const opt=document.createElement('option');opt.value=g.id;
    opt.textContent=g.name+' ('+g.width+'×'+g.height+')';
    gsel.appendChild(opt);
  }
  if(sys.grounds.length){
    currentGroundId=sys.grounds[0].id;
    gsel.value=currentGroundId;
    $('groundName').textContent=sys.grounds[0].name;
  }
  gsel.onchange=async()=>{
    currentGroundId=gsel.value||null;
    if(!currentGroundId){
      hasGround=false;
      if($('groundToggle')){$('groundToggle').checked=false;$('groundToggle').disabled=true;}
      $('groundName').textContent='默认海洋';
      requestDraw();return;
    }
    const r=await fetch('/api/ground/'+currentGroundId+'?nx='+nx+'&ny='+ny);
    if(r.ok){const d=await r.json();loadGroundFromSrc(d.dataUrl,d.name);}
  };

  $('genBtn').onclick=()=>studioGenerate();
  $('rerollBtn').onclick=()=>studioGenerate(Math.floor(1000+Math.random()*900000));

  $('exportHtmlBtn').onclick=async()=>{
    if(!currentVolId){note('请先生成一个场景');return;}
    note('正在打包离线单页 HTML…');
    const res=await fetch('/api/export/html',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({volumeId:currentVolId,groundId:currentGroundId})
    });
    if(!res.ok){note('导出失败');return;}
    const blob=await res.blob();
    const a=document.createElement('a');a.href=URL.createObjectURL(blob);
    a.download='PhyCloud3D_'+(scene.cloudType||'cloud')+'_'+scene.seed+'.html';a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),15000);
  };

  // Offline Ultra Modal
  $('ultraBtn').onclick=()=>$('ultraModal').hidden=false;
  $('closeUltra').onclick=()=>$('ultraModal').hidden=true;
  $('runUltraBtn').onclick=async()=>{
    if(!currentVolId){note('请先生成场景');return;}
    const [w,h]=$('ultraRes').value.split('x').map(Number);
    const orders=+$('ultraOrders').value;
    $('runUltraBtn').disabled=true;$('runUltraBtn').textContent='正在离线高保真渲染（float32）…';
    try{
      const res=await fetch('/api/export/still',{
        method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({
          volumeId:currentVolId,view:currentViewPayload(),
          width:w,height:h,orders,groundId:currentGroundId
        })
      });
      if(!res.ok)throw Error('离线渲染失败');
      const blob=await res.blob();
      const a=document.createElement('a');a.href=URL.createObjectURL(blob);
      a.download='PhyCloudUltra_'+(scene.cloudType||'cloud')+'_'+scene.seed+'_'+w+'x'+h+'.png';a.click();
      setTimeout(()=>URL.revokeObjectURL(a.href),15000);
      note('离线超清图已下载！');
      $('ultraModal').hidden=true;
    }catch(e){note(e.message||String(e));}
    finally{$('runUltraBtn').disabled=false;$('runUltraBtn').textContent='开始离线高保真合成并下载 PNG';}
  };

  // Industrial Batch Modal
  $('batchBtn').onclick=()=>$('batchModal').hidden=false;
  $('closeBatch').onclick=()=>$('batchModal').hidden=true;
  $('startBatchBtn').onclick=async()=>{
    const recipes=[...document.querySelectorAll('#batchRecipes .chip.on')].map(el=>el.dataset.id);
    if(!recipes.length){note('请至少勾选一个配方');return;}
    const res=await fetch('/api/batch/start',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({
        mode:$('batchMode').value,
        inputDir:$('batchInDir').value.trim(),
        outputDir:$('batchOutDir').value.trim(),
        recipes,
        variantsPerImage:+$('batchVariants').value||1,
        seedStart:+$('batchSeed').value||2035,
        amountMin:+$('batchAmtMin').value||0.35,
        amountMax:+$('batchAmtMax').value||0.70,
        perfPreset:$('batchTier').value,
        labels:$('batchLabels').value,
        resumeSkip:$('batchResume').checked
      })
    });
    if(!res.ok){note('启动批量任务失败');return;}
    const {jobId}=await res.json();
    activeBatchId=jobId;
    $('batchStatusBox').hidden=false;$('cancelBatchBtn').hidden=false;$('startBatchBtn').disabled=true;
    clearInterval(batchPollTimer);
    batchPollTimer=setInterval(pollBatchStatus,1200);
    pollBatchStatus();
  };
  $('cancelBatchBtn').onclick=async()=>{
    if(!activeBatchId)return;
    await fetch('/api/batch/'+activeBatchId+'/cancel',{method:'POST'});
  };

  // Trigger initial fast preview
  await studioGenerate(2035);
}

async function pollBatchStatus(){
  if(!activeBatchId)return;
  const res=await fetch('/api/batch/'+activeBatchId);
  if(!res.ok)return;
  const job=await res.json();
  const pct=job.total?Math.round(100*job.done/job.total):0;
  $('batchProg').style.width=pct+'%';
  $('batchCountText').textContent=job.done+' / '+job.total+' ('+pct+'%)';
  $('batchStatText').textContent='状态: '+job.status+' · 耗时 '+job.elapsedSec+'s · 跳过 '+job.skipped+' · 失败 '+job.failed;
  $('batchCurrent').textContent=job.current||'';
  const box=$('batchThumbs');box.innerHTML='';
  for(const s of job.samples||[]){
    const img=document.createElement('img');img.src=s.thumb;img.title=s.label+' (seed '+s.seed+')';
    box.appendChild(img);
  }
  if(['completed','cancelled'].includes(job.status)){
    clearInterval(batchPollTimer);
    $('cancelBatchBtn').hidden=true;$('startBatchBtn').disabled=false;
    note(job.status==='completed'?'工业批量任务完成，输出至 '+job.outputDir:'批量任务已取消');
  }
}

async function start(){
  if(!window.DecompressionStream)throw Error('浏览器缺少 gzip 解压支持，请使用新版 Chrome 或 Edge。');
  const rawB64=$('data')?.textContent?.trim()||'';
  const thinB64=$('thinData')?.textContent?.trim()||'';
  if(rawB64){
    field=await gunzipBase64(rawB64);
    if(field.length!==N*nz)throw Error('云体数据长度异常，请重新获取完整文件。');
    if(thinB64){
      const tb=await gunzipBase64(thinB64);
      if(tb.length===N*nz)thinField=tb;
    }
  }
  $('progress').textContent='正在初始化 WebGL2 渲染管线…';
  setup();installUI();
  const url=URL.createObjectURL(new Blob(['('+lightWorker.toString()+')()'],{type:'text/javascript'}));
  worker=new Worker(url);URL.revokeObjectURL(url);
  worker.onerror=e=>failure(Error(e.message||'无法启动光照线程。请直接在本地浏览器中打开此文件。'));
  worker.onmessage=installLight;
  if(field){
    $('progress').textContent='正在计算云内光照和地表投影…';
    worker.postMessage({field,thinField,scene,padCells});
    requestLight();
  }else if(studioActive){
    await initStudio();
  }else{
    throw Error('缺少三维体场数据。');
  }
}
start().catch(failure);
