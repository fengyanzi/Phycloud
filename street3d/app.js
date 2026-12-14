'use strict';
const $=id=>document.getElementById(id), canvas=$('sky'), main=document.querySelector('main');
const {nx,ny,nz,dx,dz,scale}=scene, N=nx*ny, rad=Math.PI/180;
const lxKm=scene.lx/1000, lyKm=scene.ly/1000, baseKm=scene.base/1000, topKm=(scene.base+scene.depth)/1000;
const padCells=Math.min(512,Math.max(64,Math.ceil((scene.base+scene.depth)/Math.tan(10*rad)/dx)+8));
const padKm=padCells*dx/1000;
let gl,prog,field,lights,shade,groundTex,hasGround=false,activeSun,activeGain,worker,busy=false,desired=null;
const u={}, clamp=(v,a,b)=>Math.max(a,Math.min(b,v)), add=(a,b,k=1)=>a.map((x,i)=>x+b[i]*k);
let camera,cut=false,ready=false,drawID=0,highTimer,noticeTimer,sliderTimer;
const projectedX=()=>((+$('pos').value+.5)*dx-scene.lx/2)/1000;
const beta=i=>scale*(field[i]/255)**2;
const vertScale=()=>+($('vscale')?.value||100)/100;
function note(s){
  $('notice').textContent=s; $('notice').hidden=false;
  clearTimeout(noticeTimer); noticeTimer=setTimeout(()=>$('notice').hidden=true,2900);
}
function failure(e){
  $('loading').hidden=false;$('progress').textContent=e.message||e;
  console.error(e);
}
function buildDetail3D(seed,size=64){
  // Tileable 64^3 C2-smooth Gradient-Perlin + 3-octave Worley + decorrelated curl-warp RGBA8.
  let s=seed>>>0;
  const rand=()=>{s=(Math.imul(1664525,s)+1013904223)>>>0;return s/4294967296;};
  // 12 unit-edge Perlin 3D gradient directions (isotropic, zero grid-axis bias).
  const GRADS=new Float32Array([
    1,1,0,-1,1,0,1,-1,0,-1,-1,0,
    1,0,1,-1,0,1,1,0,-1,-1,0,-1,
    0,1,1,0,-1,1,0,1,-1,0,-1,-1
  ]);
  function makeGrad(n){
    const g=new Uint8Array(n*n*n);
    for(let i=0;i<g.length;i++)g[i]=(rand()*12)|0;
    return g;
  }
  function perlin3(g,n,x,y,z){
    const fx=x*n,fy=y*n,fz=z*n;
    const x0=Math.floor(fx)%n,y0=Math.floor(fy)%n,z0=Math.floor(fz)%n;
    const x1=(x0+1)%n,y1=(y0+1)%n,z1=(z0+1)%n;
    const dx=fx-Math.floor(fx),dy=fy-Math.floor(fy),dz=fz-Math.floor(fz);
    const ux=dx*dx*dx*(dx*(dx*6-15)+10);
    const uy=dy*dy*dy*(dy*(dy*6-15)+10);
    const uz=dz*dz*dz*(dz*(dz*6-15)+10);
    const n2=n*n;
    const dot=(ix,iy,iz,ax,ay,az)=>{
      const k=g[iz*n2+iy*n+ix]*3;
      return GRADS[k]*ax+GRADS[k+1]*ay+GRADS[k+2]*az;
    };
    const c000=dot(x0,y0,z0,dx,dy,dz),c100=dot(x1,y0,z0,dx-1,dy,dz);
    const c010=dot(x0,y1,z0,dx,dy-1,dz),c110=dot(x1,y1,z0,dx-1,dy-1,dz);
    const c001=dot(x0,y0,z1,dx,dy,dz-1),c101=dot(x1,y0,z1,dx-1,dy,dz-1);
    const c011=dot(x0,y1,z1,dx,dy-1,dz-1),c111=dot(x1,y1,z1,dx-1,dy-1,dz-1);
    const c00=c000+(c100-c000)*ux,c10=c010+(c110-c010)*ux;
    const c01=c001+(c101-c001)*ux,c11=c011+(c111-c011)*ux;
    const c0=c00+(c10-c00)*uy,c1=c01+(c11-c01)*uy;
    return .5+.5*clamp((c0+(c1-c0)*uz)*1.18,-1,1);
  }
  function makeWorleyPts(n){
    const pts=new Float32Array(n*n*n*3);
    for(let i=0;i<pts.length;i++)pts[i]=rand();
    return pts;
  }
  function worley(pts,n,x,y,z){
    const fx=x*n,fy=y*n,fz=z*n;
    const ix=Math.floor(fx),iy=Math.floor(fy),iz=Math.floor(fz);
    let minD=10;
    const n2=n*n;
    for(let dz=-1;dz<=1;dz++){
      const cz=(iz+dz+n)%n,oz=iz+dz-fz;
      for(let dy=-1;dy<=1;dy++){
        const cy=(iy+dy+n)%n,oy=iy+dy-fy;
        const row=cz*n2+cy*n;
        for(let dx=-1;dx<=1;dx++){
          const cx=(ix+dx+n)%n;
          const idx=(row+cx)*3;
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
  const pCurlX1=makeGrad(6),pCurlX2=makeGrad(12);
  const pCurlY1=makeGrad(6),pCurlY2=makeGrad(12);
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
        out[p++]=Math.round(billow*255);
        out[p++]=Math.round(wisp*255);
        out[p++]=Math.round(cx*255);
        out[p++]=Math.round(cy*255);
      }
    }
  }
  return {size,data:out};
}
function makeTexture(index,is3D,internal,format,data,repeat=false,w2=0,h2=0){
  const target=is3D?gl.TEXTURE_3D:gl.TEXTURE_2D;
  const tex=gl.createTexture();
  gl.activeTexture(gl.TEXTURE0+index); gl.bindTexture(target,tex);
  gl.texParameteri(target,gl.TEXTURE_MIN_FILTER,repeat&&!is3D?gl.LINEAR_MIPMAP_LINEAR:gl.LINEAR);
  gl.texParameteri(target,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
  for(const axis of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T,gl.TEXTURE_WRAP_R]){
    gl.texParameteri(target,axis,repeat?gl.REPEAT:gl.CLAMP_TO_EDGE);
  }
  if(is3D)gl.texImage3D(target,0,internal,nx,ny,nz,0,format,gl.UNSIGNED_BYTE,data);
  else gl.texImage2D(target,0,internal,w2||(repeat?256:nx+2*padCells),h2||(repeat?256:ny+2*padCells),0,format,gl.UNSIGNED_BYTE,data);
  if(repeat&&!is3D)gl.generateMipmap(target);
  return tex;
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
  for(const key of 'res eye forwardDir rightDir upDir sun uLow uHigh uTint uPadKm uVertScale gain ortho quality slicePos scale shadow gridOn heat cut detail useGround isFog'.split(' '))
    u[key]=gl.getUniformLocation(prog,key);
  ['uField','uLit','uShade','uWaves','uDetail','uGround'].forEach((k,i)=>gl.uniform1i(gl.getUniformLocation(prog,k),i));
  gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
  makeTexture(0,true,gl.R8,gl.RED,field);
  lights=makeTexture(1,true,gl.RG8,gl.RG,null);
  shade=makeTexture(2,false,gl.R8,gl.RED,null);
  const randoms=new Uint8Array(256*256*2);
  let s=scene.seed;
  for(let i=0;i<randoms.length;i++){s=(Math.imul(1664525,s)+1013904223)>>>0;randoms[i]=s>>>24;}
  makeTexture(3,false,gl.RG8,gl.RG,randoms,true);
  gl.activeTexture(gl.TEXTURE4);
  gl.bindTexture(gl.TEXTURE_3D,gl.createTexture());
  gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_WRAP_S,gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_WRAP_T,gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_WRAP_R,gl.REPEAT);
  const det=buildDetail3D(scene.seed+7919,64);
  gl.texImage3D(gl.TEXTURE_3D,0,gl.RGBA8,det.size,det.size,det.size,0,gl.RGBA,gl.UNSIGNED_BYTE,det.data);
  groundTex=makeTexture(5,false,gl.RGBA8,gl.RGBA,new Uint8Array([12,48,74,255]),false,1,1);
  const groundData=$('groundData')?.textContent?.trim();
  if(groundData){
    const img=new Image();
    img.onload=()=>{
      gl.activeTexture(gl.TEXTURE5);gl.bindTexture(gl.TEXTURE_2D,groundTex);
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,img);
      hasGround=true;
      if($('groundToggle')){$('groundToggle').disabled=false;$('groundToggle').checked=true;}
      requestDraw();
    };
    img.src='data:image/jpeg;base64,'+groundData;
  }
  canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();failure(Error('显卡资源已释放，请刷新页面。'));});
}
function lightWorker(){
  let data,meta,pad;
  self.onmessage=({data:msg})=>{
    if(msg.field){data=msg.field;meta=msg.scene;pad=msg.padCells;return;}
    const {sun,gain}=msg,{nx,ny,nz,dx,dz,scale}=meta,n=nx*ny;
    const a=sun[0]*dz/(sun[2]*dx),b=sun[1]*dz/(sun[2]*dx);
    const ix=Math.floor(a),iy=Math.floor(b),fx=a-ix,fy=b-iy;
    const mw=nx+2*pad,mh=ny+2*pad;
    const lit=new Uint8Array(n*nz*2),mask=new Uint8Array(mw*mh),vertical=new Float32Array(n);
    const ground=new Float32Array(mw*mh);
    let prev=new Float32Array(n),next=new Float32Array(n);
    const lut=new Float32Array(256);
    for(let i=0;i<256;i++)lut[i]=scale*(i/255)**2*gain*dz;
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
            if(jg>=0&&jg+mw+1<ground.length){
              ground[jg]+=slant*(1-fxg)*(1-fyg);ground[jg+1]+=slant*fxg*(1-fyg);
              ground[jg+mw]+=slant*(1-fxg)*fyg;ground[jg+mw+1]+=slant*fxg*fyg;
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
    // Soft diffuse sky penumbra on ground shadow (matches atmospheric scattering).
    const direct=new Float32Array(mw*mh);
    const tmp=new Float32Array(mw*mh);
    for(let i=0;i<direct.length;i++)direct[i]=.78*Math.exp(-.42*ground[i])+.22*Math.exp(-.16*ground[i]);
    const r=2,win=2*r+1;
    for(let y=0;y<mh;y++){
      const row=y*mw;
      let acc=direct[row]*(r+1);
      for(let x=1;x<=r;x++)acc+=direct[row+Math.min(mw-1,x)];
      for(let x=0;x<mw;x++){
        tmp[row+x]=acc/win;
        const xAdd=Math.min(mw-1,x+r+1),xSub=Math.max(0,x-r);
        acc+=direct[row+xAdd]-direct[row+xSub];
      }
    }
    for(let x=0;x<mw;x++){
      let acc=tmp[x]*(r+1);
      for(let y=1;y<=r;y++)acc+=tmp[Math.min(mh-1,y)*mw+x];
      for(let y=0;y<mh;y++){
        const idx=y*mw+x;
        const soft=acc/win;
        mask[idx]=Math.round(255*(.78*direct[idx]+.22*soft));
        const yAdd=Math.min(mh-1,y+r+1),ySub=Math.max(0,y-r);
        acc+=tmp[yAdd*mw+x]-tmp[ySub*mw+x];
      }
    }
    self.postMessage({lit,mask,sun,gain},[lit.buffer,mask.buffer]);
  };
}
function runLight(){
  if(!desired||busy)return;
  busy=true;worker.postMessage(desired);desired=null;
}
function requestLight(){
  const a=+$('az').value*rad,e=+$('elev').value*rad;
  desired={sun:[Math.sin(a)*Math.cos(e),Math.cos(a)*Math.cos(e),Math.sin(e)],gain:+$('gain').value/100};
  runLight();
}
function installLight({data:{lit,mask,sun,gain}}){
  activeSun=sun;activeGain=gain;
  gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_3D,lights);
  gl.texSubImage3D(gl.TEXTURE_3D,0,0,0,0,nx,ny,nz,gl.RG,gl.UNSIGNED_BYTE,lit);
  gl.activeTexture(gl.TEXTURE2);gl.bindTexture(gl.TEXTURE_2D,shade);
  gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,nx+2*padCells,ny+2*padCells,gl.RED,gl.UNSIGNED_BYTE,mask);
  busy=false;ready=true;draw(false);$('loading').hidden=true;runLight();
}
function preset(id){
  const ar=canvas.clientWidth/canvas.clientHeight;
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
function draw(low){
  if(!ready)return;
  const W=canvas.clientWidth,H=canvas.clientHeight;
  let fac=Math.min(devicePixelRatio,(low?960:2560)/W,(low?640:1600)/H);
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
  gl.uniform3f(u.uTint,tint[0],tint[1],tint[2]);
  gl.uniform1f(u.uPadKm,padKm);gl.uniform1f(u.uVertScale,vs);
  gl.uniform1f(u.ortho,camera.top?camera.d*.397:0);
  gl.uniform1f(u.gain,activeGain);gl.uniform1f(u.scale,scale);
  gl.uniform1f(u.quality,low?1.7:.58);gl.uniform1f(u.slicePos,projectedX());
  gl.uniform1i(u.gridOn,$('grid').checked);gl.uniform1i(u.shadow,$('shadow').checked);
  gl.uniform1i(u.heat,$('heat').checked);gl.uniform1i(u.cut,cut);
  gl.uniform1i(u.useGround,hasGround&&$('groundToggle')?.checked);
  gl.uniform1i(u.isFog,!!scene.isFog);
  gl.uniform1i(u.detail,$('detail').checked&&!$('heat').checked&&!cut);
  gl.drawArrays(gl.TRIANGLES,0,3);
  $('camera').textContent=(camera.top?'正交俯视':'俯角 '+camera.pitch.toFixed(1)+'°')+'　视距 '+camera.d.toFixed(2)+' km';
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
  camera.d=clamp(camera.d,.18,Math.max(27,Math.max(lxKm,lyKm)*2.2*canvas.clientHeight/canvas.clientWidth));
  const min=Math.asin(clamp((.03-camera.t[2])/camera.d,-1,0))/rad;
  camera.pitch=clamp(camera.pitch,min,90);
  requestDraw(true);
}
function zoom(f){camera.d*=f;cameraUpdate();}
function focus(e){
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
  const x=+$('pos').value,gain=+$('gain').value/100;
  $('plotLabel').textContent='β  /  m⁻¹';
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
  const elm=$(id),n=+elm.value;
  elm.style.setProperty('--progress',100*(n-elm.min)/(elm.max-elm.min)+'%');
  $(id+'Out').textContent=id==='pos'?((n+.5)*dx/1000).toFixed(3)+' km':id==='gain'||id==='vscale'?(n/100).toFixed(2)+' ×':n+'°';
}
let previousView;
function toggleCut(on){
  if(cut===on)return;
  cut=on;$('slice').setAttribute('aria-pressed',on);$('slice').textContent=on?'恢复全景':'剖开云层';
  if(on){
    previousView={camera,id:document.querySelector('[data-cam][aria-pressed=true]')?.dataset.cam};
    preset('along');camera.pitch=10;camera.d=Math.max(lxKm,lyKm)*.60;camera.t[0]=projectedX();
    note('剖面按消光系数着色，光照和地表云影保留完整云体的贡献。');
  }else{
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
  $(id).classList.toggle('closed',closed);$(btn).textContent=closed?'＋':'−';
  $(btn).setAttribute('aria-expanded',!closed);plot();
}
function installUI(){
  const title=scene.title||'积云云街';
  document.title=title+' · PhyCloud 3D';
  $('brandTitle').textContent=title;
  $('loadTitle').textContent=title;
  $('gridTag').textContent=nx+' × '+ny+' × '+nz;
  $('dxTag').textContent='·　'+dx.toFixed(0)+' m / '+dz.toFixed(1)+' m 网格';
  $('statDomain').textContent=lxKm.toFixed(2)+' × '+lyKm.toFixed(2)+' km';
  $('statVert').textContent=Math.round(scene.base)+' – '+Math.round(scene.base+scene.depth)+' m';
  $('statWind').textContent=(scene.cfg?.wind_speed??8)+' m/s';
  $('pitch').textContent=(scene.pitchSpectrum/1000).toFixed(3)+' km';
  $('pos').max=String(nx-1);
  const defPos=Math.min(nx-1,Math.round(nx*.65));
  $('pos').value=String(defPos);$('pos').defaultValue=String(defPos);
  if($('vscale')&&scene.defaultVertScale){
    const dv=String(Math.round(scene.defaultVertScale*100));
    $('vscale').value=dv;$('vscale').defaultValue=dv;
  }
  for(const id of ['pos','elev','az','gain','vscale']){
    if(!$(id))continue;
    bar(id);
    $(id).oninput=()=>{
      bar(id);
      if(id==='pos'){plot();if(cut){camera.t[0]=projectedX();requestDraw(true);}return;}
      if(id==='vscale'){requestDraw(true);return;}
      if(id==='gain')plot();
      clearTimeout(sliderTimer);sliderTimer=setTimeout(requestLight,90);
    };
  }
  $('plot').onpointermove=e=>{
    const r=$('plot').getBoundingClientRect(),c=$('profile').getBoundingClientRect();
    const j=ny-1-Math.floor(ny*(e.clientX-r.left-46)/(r.width-50));
    const k=nz-1-Math.floor(nz*(e.clientY-r.top-5)/(r.height-21));
    const tip=$('tip');tip.hidden=j<0||j>=ny||k<0||k>=nz;
    if(tip.hidden)return;
    const v=beta(k*N+j*nx+(+$('pos').value))*$('gain').value/100;
    tip.textContent='y '+((j+.5)*dx/1000).toFixed(2)+' km　'+(scene.base+(k+.5)*dz).toFixed(0)+' m　β '+v.toFixed(5)+' m⁻¹';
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
  for(const [id,btn] of [['panel','fold'],['profile','pfold']]){
    fold(id,btn,innerWidth<740||innerHeight<590);
    $(btn).onclick=()=>fold(id,btn,!$(id).classList.contains('closed'));
  }
  $('reset').onclick=()=>{
    for(const id of ['elev','az','gain','pos','vscale']){if($(id)){$(id).value=$(id).defaultValue;bar(id);}}
    for(const id of ['shadow','grid','heat','detail'])$(id).checked=$(id).defaultChecked;
    if($('groundToggle'))$('groundToggle').checked=hasGround;
    if(main.classList.contains('hideControls'))$('viewToggle').click();
    toggleCut(false);detailState();preset('oblique');plot();requestLight();
  };
  $('full').onclick=async()=>{
    try{if(!document.fullscreenElement)await document.documentElement.requestFullscreen();
        else await document.exitFullscreen();}
    catch(e){note('当前窗口限制了全屏，请用浏览器打开后按 F11。');}
  };
  if($('exportView'))$('exportView').onclick=()=>{
    if(!ready){note('场景还在载入。');return;}
    const {f,r,up,eye}=basis();
    const a=+$('az').value*rad,e=+$('elev').value*rad;
    const payload={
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
    const id={r:'reset',h:'viewToggle',f:'full'}[e.key.toLowerCase()];if(id)$(id).click();
  });
  detailState();preset('oblique');navigation();plot();
}
async function start(){
  if(!window.DecompressionStream)throw Error('浏览器缺少 gzip 解压支持，请使用新版 Chrome 或 Edge。');
  const s=atob($('data').textContent.trim()),compressed=new Uint8Array(s.length);
  for(let i=0;i<s.length;i++)compressed[i]=s.charCodeAt(i);
  const stream=new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'));
  field=new Uint8Array(await new Response(stream).arrayBuffer());
  if(field.length!==N*nz)throw Error('云体数据长度异常，请重新获取完整文件。');
  $('progress').textContent='正在计算云内光照和地表投影…';
  setup();installUI();
  const url=URL.createObjectURL(new Blob(['('+lightWorker.toString()+')()'],{type:'text/javascript'}));
  worker=new Worker(url);URL.revokeObjectURL(url);
  worker.onerror=e=>failure(Error(e.message||'无法启动光照线程。请直接在本地浏览器中打开此文件。'));
  worker.onmessage=installLight;
  worker.postMessage({field,scene,padCells});requestLight();
}
start().catch(failure);
