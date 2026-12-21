// Shared 3-D surface viewer (three.js, vendored). Plane = parameters, height = loss.
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
export const palette=()=>({acc:css('--acc'),grn:css('--grn'),red:css('--red'),org:css('--org'),pur:css('--pur'),mut:css('--mut'),axis:css('--axis'),grid:css('--grid'),txt:css('--txt')});
const SPAN=8;

export function surface3d(host,o){
  const {xr,yr,height=4,res=96,curve='lin'}=o;
  let f=o.f;
  const W=host.clientWidth||860,H=host.clientHeight||440;
  const renderer=new THREE.WebGLRenderer({antialias:true,alpha:true});
  renderer.setPixelRatio(Math.min(devicePixelRatio||1,2));
  renderer.setSize(W,H);host.appendChild(renderer.domElement);
  const scene=new THREE.Scene();
  const camera=new THREE.PerspectiveCamera(40,W/H,.1,200);
  camera.position.set(...(o.cam||[5,11,9]));
  const controls=new OrbitControls(camera,renderer.domElement);
  controls.enableDamping=true;controls.dampingFactor=.08;controls.target.set(0,1.4,0);controls.maxPolarAngle=Math.PI*.495;controls.minDistance=5;controls.maxDistance=40;
  scene.add(new THREE.HemisphereLight(0xffffff,0x888888,1.15));
  const sun=new THREE.DirectionalLight(0xffffff,1.1);sun.position.set(6,12,5);scene.add(sun);

  const cx=(xr[0]+xr[1])/2,cy=(yr[0]+yr[1])/2,rx=xr[1]-xr[0],ry=yr[1]-yr[0];
  // keep equal world scale on both axes
  const k=SPAN/Math.max(rx,ry);
  const wx=x=>(x-cx)*k,wz=y=>(y-cy)*k;
  let fmin=0,fmax=1;
  const shape=v=>curve==='sqrt'?Math.sqrt(Math.max(v,0)):v;
  function range(){fmin=Infinity;fmax=-Infinity;for(let i=0;i<=40;i++)for(let j=0;j<=40;j++){const v=f(xr[0]+rx*i/40,yr[0]+ry*j/40);if(v<fmin)fmin=v;if(v>fmax)fmax=v}}
  const hgt=v=>height*shape(v-fmin)/(shape(fmax-fmin)||1);
  const P=(x,y)=>new THREE.Vector3(wx(x),hgt(f(x,y)),wz(y));

  const group=new THREE.Group();scene.add(group);
  let mesh,wire,grid;
  const mat=new THREE.MeshStandardMaterial({vertexColors:true,roughness:.55,metalness:0,side:THREE.DoubleSide,transparent:true,opacity:.96});
  const wmat=new THREE.MeshBasicMaterial({wireframe:true,transparent:true,opacity:.22});
  function fill(geo,n){
    const pos=geo.attributes.position,uv=geo.attributes.uv,col=new Float32Array(pos.count*3);
    const c=palette(),lo=new THREE.Color(css('--line')),hi=new THREE.Color(css('--mut')),tmp=new THREE.Color();
    for(let i=0;i<pos.count;i++){
      const u=uv.getX(i), v=uv.getY(i);
      const x=xr[0]+rx*u,y=yr[0]+ry*v,val=f(x,y),t=Math.min(1,shape(val-fmin)/(shape(fmax-fmin)||1));
      pos.setXYZ(i,wx(x),hgt(val),wz(y));
      tmp.copy(lo).lerp(hi,t*.85);
      col.set([tmp.r,tmp.g,tmp.b],i*3);
    }
    geo.setAttribute('color',new THREE.BufferAttribute(col,3));geo.computeVertexNormals();
  }
  function build(){
    range();
    if(mesh){group.remove(mesh,wire,grid);mesh.geometry.dispose();wire.geometry.dispose()}
    const g1=new THREE.PlaneGeometry(rx*k,ry*k,res,res),g2=new THREE.PlaneGeometry(rx*k,ry*k,24,24);
    fill(g1);fill(g2);
    mesh=new THREE.Mesh(g1,mat);wire=new THREE.Mesh(g2,wmat);wire.position.y=.004;
    grid=new THREE.GridHelper(Math.max(rx,ry)*k,12,0x888888,0x888888);grid.position.y=-.01;grid.material.transparent=true;grid.material.opacity=.35;
    group.add(mesh,wire,grid);recolor();
  }
  function recolor(){
    const c=palette();wmat.color.set(c.txt);
    if(grid){grid.material.color.set(c.axis)}
    if(mesh){fill(mesh.geometry);fill(wire.geometry)}
  }
  build();

  // picking: click (not drag) on the surface
  const ray=new THREE.Raycaster(),ptr=new THREE.Vector2();let down=null;
  renderer.domElement.addEventListener('pointerdown',e=>{down=[e.clientX,e.clientY]});
  renderer.domElement.addEventListener('pointerup',e=>{
    if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>5||!o.onPick)return;
    const r=renderer.domElement.getBoundingClientRect();
    ptr.set((e.clientX-r.left)/r.width*2-1,-(e.clientY-r.top)/r.height*2+1);
    ray.setFromCamera(ptr,camera);const hit=ray.intersectObject(mesh)[0];
    if(hit)o.onPick(hit.point.x/k+cx,hit.point.z/k+cy);
  });

  const tick=()=>{
    if(!host.isConnected){renderer.dispose();renderer.forceContextLoss();return}
    requestAnimationFrame(tick);
    if(!vis)return;controls.update();o.onFrame&&o.onFrame();renderer.render(scene,camera);
  };
  let vis=true;new IntersectionObserver(es=>{vis=es[0].isIntersecting}).observe(host);
  new ResizeObserver(()=>{const w=host.clientWidth,h=host.clientHeight;if(w&&h){renderer.setSize(w,h);camera.aspect=w/h;camera.updateProjectionMatrix()}}).observe(host);
  requestAnimationFrame(tick);

  /* helpers for callers */
  const ball=(color,r=.2)=>{const m=new THREE.Mesh(new THREE.SphereGeometry(r,24,16),new THREE.MeshStandardMaterial({color,roughness:.3,depthTest:false,transparent:true}));m.renderOrder=5;scene.add(m);return m};
  const arrow=(color)=>{
    const g=new THREE.Group(),m=new THREE.MeshStandardMaterial({color,roughness:.4,depthTest:false,transparent:true});
    const shaft=new THREE.Mesh(new THREE.CylinderGeometry(.08,.08,1,12),m),head=new THREE.Mesh(new THREE.ConeGeometry(.22,.5,16),m);
    shaft.renderOrder=head.renderOrder=5;g.add(shaft,head);scene.add(g);
    g.userData.set=(origin,dir,len)=>{
      const d=dir.clone().normalize();g.position.copy(origin);
      g.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),d);
      const sl=Math.max(len-.5,.05);shaft.scale.y=sl;shaft.position.y=sl/2;head.position.y=sl+.25;
    };
    g.userData.color=c=>m.color.set(c);return g};
  const trail=(color,max=400)=>{
    const mk=(c,o)=>new THREE.MeshBasicMaterial({color:c,depthTest:false,transparent:true,opacity:o});
    const tube=new THREE.Mesh(new THREE.BufferGeometry(),mk(color,1));tube.renderOrder=4;tube.frustumCulled=false;scene.add(tube);
    const fgeo=new THREE.BufferGeometry();fgeo.setAttribute('position',new THREE.BufferAttribute(new Float32Array(max*3),3));fgeo.setDrawRange(0,0);
    const floor=new THREE.Line(fgeo,new THREE.LineBasicMaterial({color,depthTest:false,transparent:true,opacity:.55}));floor.renderOrder=3;floor.frustumCulled=false;scene.add(floor);
    return {set(pts){
      pts=pts.slice(-max);tube.geometry.dispose();
      if(pts.length<2){tube.geometry=new THREE.BufferGeometry();fgeo.setDrawRange(0,0);return}
      const v=pts.map(p=>new THREE.Vector3(p.x,p.y+.1,p.z));
      tube.geometry=new THREE.TubeGeometry(new THREE.CatmullRomCurve3(v,false,'centripetal'),Math.min(pts.length*2,700),.075,8,false);
      pts.forEach((p,i)=>fgeo.attributes.position.setXYZ(i,p.x,.03,p.z));fgeo.attributes.position.needsUpdate=true;fgeo.setDrawRange(0,pts.length)},
    color:c=>{tube.material.color.set(c);floor.material.color.set(c)}}};
  const dropLine=color=>{const geo=new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(),new THREE.Vector3(0,1,0)]);const l=new THREE.Line(geo,new THREE.LineDashedMaterial({color,dashSize:.12,gapSize:.1,depthTest:false,transparent:true}));scene.add(l);
    l.userData.set=p=>{const a=geo.attributes.position;a.setXYZ(0,p.x,0.02,p.z);a.setXYZ(1,p.x,p.y,p.z);a.needsUpdate=true;l.computeLineDistances()};return l};
  return {THREE,P,k,cx,cy,setF(nf){f=nf;build()},recolor,build,camera,controls,ball,arrow,trail,dropLine,wx,wz,hgt,fx:()=>f};
}
