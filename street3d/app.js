'use strict';
const $=id=>document.getElementById(id), canvas=$('sky'), main=document.querySelector('main');
const {nx,ny,nz,dx,dz,scale}=scene, N=nx*ny, rad=Math.PI/180;
let gl,prog,field,lights,shade,activeSun,activeGain,worker,busy=false,desired=null;
const u={}, clamp=(v,a,b)=>Math.max(a,Math.min(b,v)), add=(a,b,k=1)=>a.map((x,i)=>x+b[i]*k);
let camera,cut=false,ready=false,drawID=0,highTimer,noticeTimer,sliderTimer;
const projectedX=()=>((+$('pos').value+.5)*dx-scene.lx/2)/1000;
const beta=i=>scale*(field[i]/255)**2;
function note(s){
  $('notice').textContent=s; $('notice').hidden=false;
  clearTimeout(noticeTimer); noticeTimer=setTimeout(()=>$('notice').hidden=true,2900);
}
function failure(e){
  $('loading').hidden=false;$('progress').textContent=e.message||e;
  console.error(e);
}
function makeTexture(index,is3D,internal,format,data,repeat=false){
  const target=is3D?gl.TEXTURE_3D:gl.TEXTURE_2D;
  const tex=gl.createTexture();
  gl.activeTexture(gl.TEXTURE0+index); gl.bindTexture(target,tex);
  gl.texParameteri(target,gl.TEXTURE_MIN_FILTER,repeat?gl.LINEAR_MIPMAP_LINEAR:gl.LINEAR);
  gl.texParameteri(target,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
  for(const axis of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T,gl.TEXTURE_WRAP_R]){
    gl.texParameteri(target,axis,repeat?gl.REPEAT:gl.CLAMP_TO_EDGE);
  }
  if(is3D)gl.texImage3D(target,0,internal,nx,ny,nz,0,format,gl.UNSIGNED_BYTE,data);
  else gl.texImage2D(target,0,internal,repeat?256:nx+480,repeat?256:ny+480,0,format,gl.UNSIGNED_BYTE,data);
  if(repeat)gl.generateMipmap(target);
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
  for(const key of 'res eye forwardDir rightDir upDir sun gain ortho quality slicePos scale shadow gridOn heat cut'.split(' '))
    u[key]=gl.getUniformLocation(prog,key);
  ['uField','uLit','uShade','uWaves'].forEach((k,i)=>gl.uniform1i(gl.getUniformLocation(prog,k),i));
  gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
  makeTexture(0,true,gl.R8,gl.RED,field);
  lights=makeTexture(1,true,gl.RG8,gl.RG,null);
  shade=makeTexture(2,false,gl.R8,gl.RED,null);
  const randoms=new Uint8Array(256*256*2);
  let s=scene.seed;
  for(let i=0;i<randoms.length;i++){s=(Math.imul(1664525,s)+1013904223)>>>0;randoms[i]=s>>>24;}
  makeTexture(3,false,gl.RG8,gl.RG,randoms,true);
  // Independent periodic 3D texture, used only to shade the sub-grid interface.
  gl.uniform1i(gl.getUniformLocation(prog,'uDetail'),4);
  gl.uniform1i(gl.getUniformLocation(prog,'detail'),1);
  gl.activeTexture(gl.TEXTURE4);
  gl.bindTexture(gl.TEXTURE_3D,gl.createTexture());
  gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
  const detailData=new Uint8Array(64*64*64*2);
  for(let i=0;i<detailData.length;i++){s=(Math.imul(1664525,s)+1013904223)>>>0;detailData[i]=s>>>24;}
  gl.texImage3D(gl.TEXTURE_3D,0,gl.RG8,64,64,64,0,gl.RG,gl.UNSIGNED_BYTE,detailData);
  canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();failure(Error('显卡资源已释放，请刷新页面。'));});
}
// Sweep the light field once per sun/density change. Work in optical depth.
// A separate worker keeps camera movement responsive during a light update.
function lightWorker(){
  let data,meta;
  self.onmessage=({data:msg})=>{
    if(msg.field){data=msg.field;meta=msg.scene;return;}
    const {sun,gain}=msg,{nx,ny,nz,dx,dz,scale}=meta,n=nx*ny;
    const a=sun[0]*dz/(sun[2]*dx),b=sun[1]*dz/(sun[2]*dx);
    const ix=Math.floor(a),iy=Math.floor(b),fx=a-ix,fy=b-iy;
    const mw=nx+480,mh=ny+480;
    const lit=new Uint8Array(n*nz*2),mask=new Uint8Array(mw*mh),vertical=new Float32Array(n);
    const ground=new Float32Array(mw*mh);
    let prev=new Float32Array(n),next=new Float32Array(n);
    const lut=new Float32Array(256);
    for(let i=0;i<256;i++)lut[i]=scale*(i/255)**2*gain*dz;
    const inv=1/sun[2];
    for(let z=nz-1;z>=0;--z){
      const ox=240-(z+.5)*a,oy=240-(z+.5)*b;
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
            // Splat each level into a padded projection domain. At a sun
            // elevation of 10 degrees the largest offset is < 228 cells.
            const jg=xy+x+y*mw,slant=d*inv;
            ground[jg]+=slant*(1-fxg)*(1-fyg);ground[jg+1]+=slant*fxg*(1-fyg);
            ground[jg+mw]+=slant*(1-fxg)*fyg;ground[jg+mw+1]+=slant*fxg*fyg;
            lit[2*i]=Math.round(255*Math.exp(-.48*(tau+.5*d*inv)));
            lit[2*i+1]=Math.round(255*Math.exp(-.26*(vertical[k]+.5*d)));
          }else{
            lit[2*i]=tau>0?Math.round(255*Math.exp(-.48*tau)):255;
            lit[2*i+1]=vertical[k]>0?Math.round(255*Math.exp(-.26*vertical[k])):255;
          }
          next[k]=tau+d*inv;
          vertical[k]+=d;
        }
      }
      [prev,next]=[next,prev];
    }
    for(let i=0;i<mask.length;i++)mask[i]=Math.round(255*Math.exp(-ground[i]));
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
  gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,nx+480,ny+480,gl.RED,gl.UNSIGNED_BYTE,mask);
  busy=false;ready=true;draw(false);$('loading').hidden=true;runLight();
}
function preset(id){
  const ar=canvas.clientWidth/canvas.clientHeight;
  const [yaw,pitch,d,t]={
    oblique:[22,25,9.45,[-.9,-.14,.77]], top:[90,90,Math.max(5.15,6.55/ar)/.397,[0,0,.78]],
    along:[0,6.5,8.8,[0,0,.74]],side:[90,9,7.9,[0,0,.72]],base:[8,-8,4.72,[0,1.03,.73]],
    near:[39,15,2.7,[1.6,1.2,.77]]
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
  let fac=Math.min(devicePixelRatio,(low?780:2100)/W,(low?540:1400)/H);
  const w=Math.max(1,Math.round(W*fac)),h=Math.max(1,Math.round(H*fac));
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
  gl.viewport(0,0,w,h);
  const {f,r,up,eye}=basis();
  gl.uniform2f(u.res,w,h);gl.uniform3fv(u.eye,eye);
  gl.uniform3fv(u.forwardDir,f);gl.uniform3fv(u.rightDir,r);gl.uniform3fv(u.upDir,up);
  gl.uniform3fv(u.sun,activeSun);gl.uniform1f(u.ortho,camera.top?camera.d*.397:0);
  gl.uniform1f(u.gain,activeGain);gl.uniform1f(u.scale,scale);
  gl.uniform1f(u.quality,low?2.25:.85);gl.uniform1f(u.slicePos,projectedX());
  gl.uniform1i(u.gridOn,$('grid').checked);gl.uniform1i(u.shadow,$('shadow').checked);
  gl.uniform1i(u.heat,$('heat').checked);gl.uniform1i(u.cut,cut);
  gl.uniform1i(gl.getUniformLocation(prog,'detail'),$('detail').checked&&!$('heat').checked&&!cut);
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
  camera.t[0]=clamp(camera.t[0],-6.1,6.1);camera.t[1]=clamp(camera.t[1],-4.6,4.6);
  camera.t[2]=clamp(camera.t[2],.18,1.16);
  camera.d=clamp(camera.d,.18,Math.max(27,18*canvas.clientHeight/canvas.clientWidth));
  const min=Math.asin(clamp((.038-camera.t[2])/camera.d,-1,0))/rad;
  camera.pitch=clamp(camera.pitch,min,90);
  requestDraw(true);
}
function zoom(f){camera.d*=f;cameraUpdate();}
function focus(e){
  const rect=canvas.getBoundingClientRect(),{eye,f,r,up}=basis();
  const sx=(2*(e.clientX-rect.left)-rect.width)/rect.height,sy=1-2*(e.clientY-rect.top)/rect.height;
  const side=add(r.map(a=>a*sx),up,sy);
  const origin=camera.top?add(eye,side,.397*camera.d):eye;
  const ray=camera.top?f:add(f,side,.397);
  let pt=null;
  for(let d=.05;d<camera.d+16;d+=.012){
    const p=add(origin,ray,d);
    const x=Math.floor((1000*p[0]+scene.lx/2)/dx),y=Math.floor((1000*p[1]+scene.ly/2)/dx),z=Math.floor((1000*p[2]-scene.base)/dz);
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
  ctx.drawImage(off,42,5,w-46,h-21);
  ctx.font='10px Consolas, monospace';ctx.fillStyle='#BCD9E5';ctx.textAlign='right';
  ctx.fillText('1120 m',37,11);ctx.fillText('480 m',37,h-16);
  ctx.strokeStyle='#b9dcef26';ctx.lineWidth=1;
  for(let i=0;i<=4;i++){
    const sx=42+(w-46)*i/4;ctx.beginPath();ctx.moveTo(sx,5);ctx.lineTo(sx,h-16);ctx.stroke();
    ctx.textAlign=i===0?'left':i===4?'right':'center';
    ctx.fillText(i===0?'9.22 km':(scene.ly*(4-i)/4000).toFixed(1),sx,h-3);
  }
}
function bar(id){
  const elm=$(id),n=+elm.value;
  elm.style.setProperty('--progress',100*(n-elm.min)/(elm.max-elm.min)+'%');
  $(id+'Out').textContent=id==='pos'?((n+.5)*dx/1000).toFixed(3)+' km':id==='gain'?(n/100).toFixed(2)+' ×':n+'°';
}
let previousView;
function toggleCut(on){
  if(cut===on)return;
  cut=on;$('slice').setAttribute('aria-pressed',on);$('slice').textContent=on?'恢复全景':'剖开云层';
  if(on){
    previousView={camera,id:document.querySelector('[data-cam][aria-pressed=true]')?.dataset.cam};
    preset('along');camera.pitch=10;camera.d=7.4;camera.t[0]=projectedX();
    note('剖面按消光系数着色，光照和海面云影保留完整云体的贡献。');
  }else{
    camera=previousView.camera;
    document.querySelectorAll('[data-cam]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.cam===previousView.id));
  }
  detailState();
  requestDraw();
}
function detailState(){
  $('detail').disabled=cut||$('heat').checked;
  $('detail').parentElement.style.opacity=$('detail').disabled?'.46':'1';
}
function fold(id,btn,closed){
  $(id).classList.toggle('closed',closed);$(btn).textContent=closed?'＋':'−';
  $(btn).setAttribute('aria-expanded',!closed);plot();
}
function installUI(){
  $('pitch').textContent=(scene.pitchSpectrum/1000).toFixed(3)+' km';
  $('pos').value=540;
  for(const id of ['pos','elev','az','gain']){
    bar(id);
    $(id).oninput=()=>{
      bar(id);
      if(id==='pos'){plot();if(cut){camera.t[0]=projectedX();requestDraw(true);}return;}
      if(id==='gain')plot();
      clearTimeout(sliderTimer);sliderTimer=setTimeout(requestLight,90);
    };
  }
  $('plot').onpointermove=e=>{
    const r=$('plot').getBoundingClientRect(),c=$('profile').getBoundingClientRect();
    const j=ny-1-Math.floor(ny*(e.clientX-r.left-42)/(r.width-46));
    const k=nz-1-Math.floor(nz*(e.clientY-r.top-5)/(r.height-21));
    const tip=$('tip');tip.hidden=j<0||j>=ny||k<0||k>=nz;
    if(tip.hidden)return;
    const v=beta(k*N+j*nx+(+$('pos').value))*$('gain').value/100;
    tip.textContent='y '+((j+.5)*dx/1000).toFixed(2)+' km　'+(scene.base+(k+.5)*dz)+' m　β '+v.toFixed(5)+' m⁻¹';
    tip.style.left=clamp(e.clientX-c.left-120,5,c.width-tip.offsetWidth-5)+'px';tip.style.top=(e.clientY-c.top-37)+'px';
  };
  $('plot').onpointerleave=()=>$('tip').hidden=true;
  for(const id of ['shadow','heat','grid','detail'])$(id).onchange=()=>{detailState();requestDraw();};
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
    for(const id of ['elev','az','gain','pos']){$(id).value=id==='pos'?540:$(id).defaultValue;bar(id);}
    for(const id of ['shadow','grid','heat','detail'])$(id).checked=$(id).defaultChecked;
    if(main.classList.contains('hideControls'))$('viewToggle').click();
    toggleCut(false);detailState();preset('oblique');plot();requestLight();
  };
  $('full').onclick=async()=>{
    try{if(!document.fullscreenElement)await document.documentElement.requestFullscreen();
        else await document.exitFullscreen();}
    catch(e){note('当前窗口限制了全屏，请用浏览器打开后按 F11。');}
  };
  $('save').onclick=()=>{
    if(!ready||busy||desired){note('正在更新光照，请稍后再导出。');return;}
    draw(false);canvas.toBlob(blob=>{
      if(!blob)return;
      const a=document.createElement('a');a.href=URL.createObjectURL(blob);
      a.download='CloudStreets_'+scene.seed+'_'+Date.now()+'.png';a.click();
      setTimeout(()=>URL.revokeObjectURL(a.href),15000);
    });
  };
  window.addEventListener('keydown',e=>{
    if(e.metaKey||e.ctrlKey||e.altKey)return;
    const id={r:'reset',h:'viewToggle',f:'full'}[e.key.toLowerCase()];if(id)$(id).click();
  });
  preset('oblique');navigation();plot();
}
async function start(){
  if(!window.DecompressionStream)throw Error('浏览器缺少 gzip 解压支持，请使用新版 Chrome 或 Edge。');
  const s=atob($('data').textContent.trim()),compressed=new Uint8Array(s.length);
  for(let i=0;i<s.length;i++)compressed[i]=s.charCodeAt(i);
  const stream=new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'));
  field=new Uint8Array(await new Response(stream).arrayBuffer());
  if(field.length!==N*nz)throw Error('云体数据长度异常，请重新获取完整文件。');
  $('progress').textContent='正在计算云内光照和海面投影…';
  setup();installUI();
  const url=URL.createObjectURL(new Blob(['('+lightWorker.toString()+')()'],{type:'text/javascript'}));
  worker=new Worker(url);URL.revokeObjectURL(url);
  worker.onerror=e=>failure(Error(e.message||'无法启动光照线程。请直接在本地浏览器中打开此文件。'));
  worker.onmessage=installLight;
  worker.postMessage({field,scene});requestLight();
}
start().catch(failure);
