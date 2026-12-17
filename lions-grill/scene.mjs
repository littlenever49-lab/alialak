/** Bake Three.js meshes and the 60 Hz product choreography for render.py. */
import * as THREE from 'three';
import {writeFileSync} from 'node:fs';

import {wrap,garnish} from './model.mjs';

const title = new THREE.PlaneGeometry(1,1);
title.setAttribute('surface',new THREE.BufferAttribute(new Float32Array(8),2));
const shapes={title};
for(let index=0;index<5;index++) shapes[`wrap${index}`]=wrap(index);
garnish().forEach((geometry,index)=>shapes[`veg${index}`]=geometry);
for (const [name,shape] of Object.entries(shapes)) {
  const data = new Float32Array(shape.attributes.position.count*10);
  let offset=0;
  for(const key of ['position','normal','uv','surface']) {
    const {array,itemSize,count}=shape.attributes[key];
    for(let index=0;index<count;index++) data.set(array.subarray(index*itemSize,(index+1)*itemSize),index*10+offset);
    offset+=itemSize;
  }
  writeFileSync(`build/${name}.mesh`,data);
  writeFileSync(`build/${name}.tri`,new Uint32Array(shape.index.array));
}

const camera = new THREE.PerspectiveCamera(26,9/16,.1,100);
camera.position.z=8;
camera.updateMatrixWorld();
const projection = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse);
writeFileSync('build/projection.bin',new Float32Array(projection.elements));
const object = new THREE.Object3D();
const radians = THREE.MathUtils.degToRad;
const mix = THREE.MathUtils.lerp;
const clamp = value=>Math.min(1,Math.max(0,value));
const ease = value=>1-(1-clamp(value))**3;
const [sin,cos] = [Math.sin,Math.cos];

const shots = [
  [0,0, 2.8,2.28, -1.17,-1.04, -9,3],
  [2.117,0, 3.2,2.18, -.44,-.27, 14,6],
  [3.75,0, 1.99,1.55, .94,.64, 19,4],
  [6.3,0, 3.85,1.93, -.47,-.36, -15,9],
  [8.383,0, 1.38,.89, 0,0, -23,9],
  [9.417,0, 1.47,1.29, 1.02,.88, 112,12],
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
  [25.083,1, 1.64,1.97, .84,.89, 19,-7],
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
  function place(type,horizontal,vertical,depth,width,height,angle,yaw=0,pitch=0) {
    object.position.set(horizontal,vertical,depth);
    object.rotation.set(radians(pitch),radians(yaw),radians(angle),'ZXY');
    object.scale.set(width,height,width);
    object.updateMatrix();
    layers.push([type,object.matrix.toArray()]);
  }
  function product(flavour,horizontal,vertical,depth,size,tilt,yaw,pitch,focus=0) {
    const anchor=new THREE.Vector3(0,focus,0).applyEuler(new THREE.Euler(radians(pitch),radians(yaw),radians(tilt),'ZXY'));
    const centerX=horizontal-anchor.x*size, centerY=vertical-anchor.y*size;
    place(`wrap${flavour}`,centerX,centerY,depth,size,size,tilt,yaw,pitch);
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
      product(index,xpos*enter,ypos*enter+drift-(1-enter)*1.5,main?.6:side===0?-.72:-.38,size,main?0:outer?-12:-side*20,4*sin(index+time)+180*(1-enter),13);
    }
    const enterLeft=ease((age-.03)/.51);
    if(enterLeft>.001) product(2,-.696*enterLeft,-.295-(1-enterLeft)*1.5+drift,-.28,.394,12,0,13);
    const words=ease((age-2.65)/.48);
    if(words>0) place('title',0,-1.346-(1-words)*.8,.65,1.48*words,.686*words,6);
  } else if (!tunnel) {
    const angle=mix(roll,endRoll,progress)+3*sin(time*2.04);
    const moves={0:[-71,4,-9,-4],2:[-155,15,9,35],4:[302,360,26,11],5:[-90,56,86,62],6:[56,-32,62,31],
      7:[-83,6,45,18],10:[-75,29,74,28],11:[-20,362,21,12],14:[10,164,31,89],15:[-157,16,59,7],
      17:[-48,265,12,63],19:[153,-16,35,7],21:[-18,100,22,79],22:[100,350,79,36],24:[-102,16,30,9],27:[-123,5,39,14]};
    const move=moves[shot];
    const yaw=move?mix(move[0],move[1],progress):28*sin(phase*3.3+shot*2.1)+4*cos(time*3.6);
    const pitch=move?mix(move[2],move[3],progress):12+9*sin(time*2.6);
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
      const kind=(index+shot)%4;
      place(`veg${kind}`,xpos,ypos,depth,size,size,theta*93,time*96+31*index,66*cos(time*3.5+index));
    }
  }
  if(droplet) {
    const grow=.25+.2*sin(phase*Math.PI)+1.35*ease((phase-.88)/.12);
    place('veg0',.56*cos(age*2),.55*sin(time*3),3.3,grow,grow,age*84,age*61,age*37);
  }
  if(burst) place('veg4',0,-.27,0,zoom,zoom*.85,roll,age*195+40,21*sin(age*3));
  return {time,shot,palette,phase,ring,burst,flash,layers};
}
writeFileSync('build/timeline.json',JSON.stringify(Array.from({length:3300},(_,number)=>frame(number))));
