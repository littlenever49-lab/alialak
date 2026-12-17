/** Bake Three.js meshes and the 60 Hz product choreography for render.py. */
import * as THREE from 'three';
import {writeFileSync} from 'node:fs';

const sleeve = new THREE.CylinderGeometry(.54,.448,1.72,128,16,true);
sleeve.rotateY(Math.PI);
sleeve.translate(0,-.495,0);
const filling = new THREE.PlaneGeometry(1.16,1.26,48,8);
const vertices = filling.attributes.position;
for (let index=0; index<vertices.count; index++) {
  const offset = vertices.getX(index);
  vertices.setZ(index, .27-.24*(offset/.555)**2);
}
filling.translate(0,.777,0);
const postcard = new THREE.PlaneGeometry(1,1);
const shapes = {sleeve, filling, postcard};
for (const [name,shape] of Object.entries(shapes)) {
  const mesh = shape.toNonIndexed();
  const data = new Float32Array(mesh.attributes.position.count*5);
  for (let index=0; index<mesh.attributes.position.count; index++) {
    data.set(mesh.attributes.position.array.subarray(index*3,index*3+3),index*5);
    data.set(mesh.attributes.uv.array.subarray(index*2,index*2+2),index*5+3);
  }
  writeFileSync(`build/${name}.bin`,data);
}

const camera = new THREE.PerspectiveCamera(26,9/16,.1,100);
camera.position.z=8;
camera.updateMatrixWorld();
const projection = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse);
const object = new THREE.Object3D();
const radians = THREE.MathUtils.degToRad;
const mix = THREE.MathUtils.lerp;
const clamp = value=>Math.min(1,Math.max(0,value));
const ease = value=>1-(1-clamp(value))**3;
const [sin,cos] = [Math.sin,Math.cos];

const shots = [
  [0,0, 3.9,3.2, -.98,-.87, -9,3],
  [2.117,0, 3.2,2.18, -.44,-.27, 14,6],
  [3.75,0, 2.28,1.74, .95,.68, 19,4],
  [6.3,0, 3.85,1.93, -.47,-.36, -15,9],
  [8.383,0, 1.38,.89, 0,0, -23,9],
  [9.417,0, 2.42,2.04, 1.02,.88, 112,12],
  [10.467,0, 1.89,1.46, .86,.72, -23,-11],
  [11.517,0, 1.44,1.02, .67,.18, 13,8],
  [12.55,0, 1.15,.93, 0,0, -14,12],
  [13.6,0, .81,1.02, 0,0, -18,-6],
  [15.167,0, 1.22,.84, .38,.08, -30,-10],
  [16.733,0, .86,1.01, 0,0, -10,-24],
  [18.817,0, 1.45,1.19, -.2,-.13, 16,7],
  [19.867,0, 2.31,2.01, -.84,-.42, -9,7],
  [20.817,0, 1.32,.76, .79,.19, -55,29],
  [21.95,1, .72,1.09, 0,0, 8,-14],
  [24.033,1, 1.58,1.92, -.07,-.32, -24,-5],
  [25.083,1, 1.78,2.54, .37,-.51, 19,-7],
  [29.1,1, 1,1, 0,0, 0,0],
  [32.9,2, .78,1, 0,0, 26,3],
  [35.517,2, 1.32,.85, 0,0, -20,7],
  [37.6,2, .92,1.92, .04,.78, 8,85],
  [38.633,2, 1.76,.85, .82,.1, -140,0],
  [39.683,3, .78,1.06, 0,0, 13,-8],
  [41.767,4, .78,.96, 0,0, -37,-13],
  [43.867,4, 2.09,1.41, -.41,-.18, -15,3],
  [44.9,4, .98,.85, 0,0, -23,-10],
  [45.95,0, .78,1.05, 0,0, 19,7],
  [48.033,0, 1.14,.9, 0,0, 14,3],
  [49.7,0, 1,1, 0,0, 0,0], [55]
];

function frame(number) {
  const time=number/60;
  const shot=shots.findLastIndex(row=>Math.round(row[0]*60)<=number);
  const [start,variant,from,to,low,high,roll,endRoll]=shots[shot];
  const age=time-start, left=shots[shot+1][0]-time;
  const phase=clamp(age/(age+left));
  const progress=.52*phase+.48*ease(phase);
  const flash=shot===0?0:Math.max(0,1-age*11);
  const layers=[];
  function place(type,texture,horizontal,vertical,depth,width,height,angle,yaw=0,pitch=0) {
    object.position.set(horizontal,vertical,depth);
    object.rotation.set(radians(pitch),radians(yaw),radians(angle),'ZXY');
    object.scale.set(width,height,width);
    object.updateMatrix();
    layers.push([type,texture,new THREE.Matrix4().multiplyMatrices(projection,object.matrix).elements]);
  }
  function product(flavour,horizontal,vertical,depth,size,tilt,yaw,pitch,focus=0) {
    const anchor=new THREE.Vector3(0,focus,0).applyEuler(new THREE.Euler(radians(pitch),radians(yaw),radians(tilt),'ZXY'));
    const centerX=horizontal-anchor.x*size, centerY=vertical-anchor.y*size;
    place('filling',`top${flavour}`,centerX,centerY,depth,size,size,tilt,yaw*.32,pitch);
    place('sleeve',`wrap${flavour}`,centerX,centerY,depth,size,size,tilt,yaw,pitch);
  }
  const outro=time>=49.7;
  const tunnel=time>=29.1&&time<32.9;
  const droplet=time>=25.083&&time<29.1;
  const burst=[7,8,10,11,19,20,27].includes(shot);
  const ring=[4,9,14,22,23,24,29].includes(shot);
  const palette=outro?5:tunnel?6:droplet?7:variant;
  const zoom=mix(from,to,progress)*(1+.011*sin(time*6.02)+.075*flash);
  if (outro) {
    const settle=ease(age/.63);
    const drift=.012*sin(time*2.3);
    for (const [index,side,delay] of [[4,1,.88],[3,0,1.4],[2,-1,.65],[1,2,.27],[0,-2,0]]) {
      const enter=ease((age-delay)/.47);
      if (enter<.002) continue;
      const main=side===-2,outer=Math.abs(side)>1&&!main;
      const xpos=main?0:outer?.696:side*.508;
      const ypos=main?-.105:outer?-.294:side===0?.965:.674;
      const size=main?mix(.91,.561,settle):outer?.394:.396;
      product(index,xpos*enter,ypos*enter+drift-(1-enter)*1.5,main?.6:side===0?-.72:-.38,size,main?0:outer?-12:-side*20,4*sin(index+time),0);
    }
    const enterLeft=ease((age-.03)/.51);
    if(enterLeft>.001) product(2,-.696*enterLeft,-.295-(1-enterLeft)*1.5+drift,-.28,.394,12,0,0);
    const words=ease((age-2.65)/.48);
    if(words>0) place('postcard','title',0,-1.346-(1-words)*.8,.65,1.48*words,.686*words,6);
  } else if (!tunnel) {
    const angle=mix(roll,endRoll,progress)+3*sin(time*2.04);
    const yaw=(shot<4?22:14)*sin(phase*3.3+shot*2.1)+4*cos(time*3.6);
    const pitch=shot===10?23-19*progress:5*sin(time*2.6);
    product(variant,.05*sin(time*2.2),.046*cos(time*3.8),droplet?-1:0,zoom,angle,yaw,pitch,mix(low,high,progress));
  }
  if (!outro && (shot>=4 || shot===2) && !droplet) {
    const count=tunnel?28:ring?10:13;
    for(let index=0;index<count;index++) {
      const theta=index*2.4+time*(index%3===0?.74:-.68);
      const distance=tunnel?(.18+((index*.319+age*.53)%1)**2*2.35):.86+.26*sin(index*22+time*1.7);
      const depth=tunnel?1.35*sin(index+time):1.34*sin(theta*2+index*.32)-.09;
      const xpos=distance*cos(theta), ypos=distance*sin(theta)*(ring?1.14:1.52);
      const size=(tunnel?.21+distance*.31:.17+.1*cos(index*3.4+time)+.075*(depth+1))*(burst?1.15:1);
      const kind=(index+shot)%5;
      const ratio=[.58,.7,.75,1,.92][kind];
      place('postcard',`veg${kind}`,xpos,ypos,depth,size,size*ratio,theta*93,42*sin(time*3+index),33*cos(time*3.5+index));
    }
  }
  if(droplet) {
    const grow=.34+.43*sin(phase*Math.PI)+1.3*ease((phase-.88)/.12);
    place('postcard','veg3',0,.05*sin(time*3),2.2,grow,grow,age*84,0,0);
  }
  return {time,shot,palette,phase,ring,burst,flash,layers};
}
writeFileSync('build/timeline.json',JSON.stringify(Array.from({length:3300},(_,number)=>frame(number))));
