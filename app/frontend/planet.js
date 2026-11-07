// Decorative, procedurally textured globe. Not a scientific Mars surface map.
// The research UI works independently if WebGL or this optional CDN is unavailable.
try {
  const THREE = await import('https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js');
  const canvas = document.getElementById('planet'), stage = document.getElementById('planet-stage');
  const renderer = new THREE.WebGLRenderer({canvas,alpha:true,antialias:true});
  renderer.setPixelRatio(Math.min(devicePixelRatio,2));
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(35,1,.1,100);
  camera.position.z = 4.2;
  const map = document.createElement('canvas'); map.width = 1024; map.height = 512;
  const ctx = map.getContext('2d'), pixels = ctx.createImageData(1024,512);
  let seed = 29; const random = () => { seed = (1664525*seed+1013904223)>>>0; return seed/4294967296; };
  for (let y=0; y<512; y++) for (let x=0; x<1024; x++) {
    const u=x/1024*Math.PI*2,v=y/512*Math.PI;
    const waves = Math.sin(u*6+Math.sin(v*9)*2)*Math.sin(v*7+Math.cos(u*4))+Math.sin(u*19+v*23)*.2;
    const dust = random()*30, value = waves*23+dust;
    const i=(y*1024+x)*4; pixels.data[i]=174+value; pixels.data[i+1]=83+value*.67; pixels.data[i+2]=44+value*.4; pixels.data[i+3]=255;
  }
  ctx.putImageData(pixels,0,0);
  for (let i=0;i<700;i++) {
    const x=random()*1024,y=20+random()*472,r=1+random()*9;
    ctx.beginPath();ctx.ellipse(x,y,r,r*.62,0,0,Math.PI*2);ctx.strokeStyle='rgba(52,22,10,.19)';ctx.lineWidth=1.4;ctx.stroke();
    ctx.beginPath();ctx.ellipse(x,y-1,r*.9,r*.5,0,Math.PI,Math.PI*2);ctx.strokeStyle='rgba(255,200,139,.18)';ctx.stroke();
  }
  const texture = new THREE.CanvasTexture(map); texture.colorSpace=THREE.SRGBColorSpace;
  const planet = new THREE.Mesh(new THREE.SphereGeometry(1,80,64),new THREE.MeshStandardMaterial({map:texture,bumpMap:texture,bumpScale:.045,roughness:1}));
  planet.rotation.z=.15;scene.add(planet);
  scene.add(new THREE.AmbientLight(0xffb17e,.5));
  const sun = new THREE.DirectionalLight(0xffe4c7,3.7);sun.position.set(-3,3,4);scene.add(sun);
  const rim = new THREE.DirectionalLight(0xd84b24,1.4);rim.position.set(3,-1,-2);scene.add(rim);
  const resize = () => { const size=stage.clientWidth; renderer.setSize(size,size,false);camera.updateProjectionMatrix(); };
  new ResizeObserver(resize).observe(stage);resize();
  document.querySelector('.planet-fallback').style.display='none';
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let dragging=false,lastX=0,lastY=0,visible=true,previous=0;
  new IntersectionObserver(entries => visible=entries[0].isIntersecting).observe(stage);
  canvas.addEventListener('pointerdown',e=>{dragging=true;lastX=e.clientX;lastY=e.clientY;canvas.setPointerCapture(e.pointerId);canvas.style.cursor='grabbing';});
  canvas.addEventListener('pointermove',e=>{if(!dragging)return;planet.rotation.y+=(e.clientX-lastX)*.008;planet.rotation.x=Math.max(-.7,Math.min(.7,planet.rotation.x+(e.clientY-lastY)*.005));lastX=e.clientX;lastY=e.clientY;});
  const stop=()=>{dragging=false;canvas.style.cursor='grab';};canvas.addEventListener('pointerup',stop);canvas.addEventListener('pointercancel',stop);
  function render(now){requestAnimationFrame(render);const dt=Math.min((now-previous)/1000,.05);previous=now;if(!visible||document.hidden)return;if(!reduced.matches&&!dragging)planet.rotation.y+=dt*.065;renderer.render(scene,camera);}
  requestAnimationFrame(render);
} catch(error) { console.info('Using the static Mars illustration.'); }
