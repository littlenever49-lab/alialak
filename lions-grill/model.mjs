/** Three.js mesh library shared by the offline spot and the orbit preview. */
import * as THREE from 'three';
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js';
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js';

const {sin,cos,PI} = Math;
const tau = 2*PI;
const vector = (...values)=>new THREE.Vector3(...values);
const rotate = (pitch=0,yaw=0,roll=0)=>new THREE.Euler(pitch,yaw,roll,'YXZ');
const sphere = (width,height,depth,detail=12)=>new THREE.SphereGeometry(1,detail,detail/2).scale(width,height,depth);
const tube = (points,radius,segments=32)=>new THREE.TubeGeometry(new THREE.CatmullRomCurve3(points),segments,radius,7);
const sample = (steps,callback)=>Array.from({length:steps+1},(_,index)=>callback(index/steps));

function deform(geometry,callback) {
  const vertices=geometry.attributes.position;
  for(let index=0;index<vertices.count;index++) {
    const point=vector().fromBufferAttribute(vertices,index);
    vertices.setXYZ(index,...callback(point,geometry.attributes.uv.getX(index),geometry.attributes.uv.getY(index)));
  }
  geometry.computeVertexNormals();
  return geometry;
}

function collection() {
  const parts=[];
  function add(geometry,kind,shade=1,position=vector(),rotation=rotate()) {
    const mesh=geometry.index ? geometry : geometry.setIndex(Array.from({length:geometry.attributes.position.count},(_,index)=>index));
    mesh.applyMatrix4(new THREE.Matrix4().makeRotationFromEuler(rotation));
    mesh.translate(...position);
    const materials=new Float32Array(mesh.attributes.position.count*2);
    for(let index=0;index<materials.length;index+=2) materials.set([kind,shade],index);
    mesh.setAttribute('surface',new THREE.BufferAttribute(materials,2));
    parts.push(mesh);
  }
  return {add,merge:()=>mergeGeometries(parts)};
}

function flatbread() {
  const width=132,height=15;
  const geometry=new THREE.PlaneGeometry(1,1,width,height*2+1);
  return deform(geometry,(_,across,along)=>{
    const row=Math.round(along*(height*2+1));
    const inner=row>height;
    const rise=inner?(2*height+1-row)/height:row/height;
    const angle=(across-.42)*tau*1.078;
    const edge=.883-.177*cos(angle-.34)+.026*sin(angle*4)+.017*sin(angle*9+.4)+.008*sin(19*angle);
    const radial=.46+.015*sin(4*angle+rise)+.008*cos(angle*11-rise)-.034*inner+.049*across-.014*rise;
    return [radial*sin(angle),.19+rise*(edge-.19),radial*cos(angle)];
  });
}

function lettuce(seed) {
  return deform(new THREE.PlaneGeometry(1,1,18,12),(_,across,rise)=>{
    const lateral=across*2-1;
    const wave=sin(across*19+rise*3+seed)+.39*sin(across*37+rise*9+seed);
    return [.185*lateral*(.48+.52*rise),.36*rise+.031*wave*rise-.066*lateral*lateral,
      .128*rise*rise+.039*wave*rise+.032*cos(lateral*4+seed)+.014*sin(rise*23+across*7)];
  });
}

function chicken(seed) {
  const flesh=new THREE.SphereGeometry(1,16,10);
  return deform(flesh,point=>{
    const fold=.87+.102*sin(point.x*7+seed)*cos(point.z*5)+.065*sin(point.y*11+point.x*9+seed);
    const soften=value=>Math.sign(value)*Math.abs(value)**.65*fold;
    return [.136*soften(point.x),.086*soften(point.y),.073*soften(point.z)];
  });
}

function tomato(add,position=vector(),size=1,rotation=rotate()) {
  const orient=point=>point.multiplyScalar(size).applyEuler(rotation).add(position);
  add(deform(sphere(.47,.435,.47,28),point=>{
    const radius=1+.028*cos(6*Math.atan2(point.x,point.z));
    return [radius*point.x,point.y-.078*Math.exp(-36*(point.x**2+point.z**2)),radius*point.z];
  }).scale(size,size,size),5,1,position,rotation);
  for(let leaf=0;leaf<6;leaf++) {
    const angle=leaf*tau/6;
    const shape=deform(new THREE.PlaneGeometry(1,1,4,6),(_,across,along)=>{
      const width=(across-.5)*.124*(1-along**2);
      return [width,.38+.057*sin(PI*along)-.029*along,.316*along];
    });
    shape.rotateY(angle).scale(size,size,size);
    add(shape,6,.63,position,rotation);
  }
  add(tube([orient(vector(0,.36,0)),orient(vector(.01,.47,0)),orient(vector(.086,.56,.01))],.023*size,8),6,.65);
}

export function wrap(seed) {
  let state=131+seed*743;
  const random=()=>((state=state*16807%2147483647)/2147483647);
  const {add,merge}=collection();
  add(new THREE.CylinderGeometry(.537,.445,1.72,100,5,true).rotateY(PI).translate(0,-.495,0),1);
  add(new THREE.CylinderGeometry(.445,.434,.025,84).translate(0,-1.358,0),2);
  for(const [height,radius,thickness] of [[.364,.534,.012],[-1.352,.444,.011],[.308,.536,.003]]) {
    add(new THREE.TorusGeometry(radius,thickness,8,96).rotateX(PI/2).translate(0,height,0),2);
  }
  add(flatbread(),3);
  add(sphere(.46,.254,.46,32).translate(0,.63,0),4,.64);
  for(let index=0;index<15;index++) {
    const angle=index*tau/15;
    const lift=.642-.128*cos(angle)+random()*.101;
    add(lettuce(index+seed),6,.7+random()*.46,vector(.337*sin(angle),lift,.337*cos(angle)),rotate(.08,angle,random()-.5));
  }
  for(let index=0;index<43;index++) {
    const angle=index*2.4+seed;
    const radius=.382*Math.sqrt((index%22)/22);
    const level=.96-.154*cos(angle)*radius/.4+random()*.106-.08*radius+(index<22?-.12:.025);
    const center=vector(radius*sin(angle),level,radius*cos(angle));
    const pose=rotate(random()*1.7,angle,random()-.5);
    if(index%7===2 || index%7===4) {
      const cucumber=index%7===4;
      add(new RoundedBoxGeometry(.137,.256,.098,2,.022),cucumber?7:5,.9+random()*.2,center,pose);
    } else add(chicken(index+seed),4,.74+random()*.4,center,pose);
  }
  for(let index=0;index<6;index++) {
    const angle=index*2.4+seed;
    const height=1.064-.056*cos(angle);
    const arc=sample(14,progress=>vector(.132*cos(4.6*progress),.164*sin(4.6*progress),.023*sin(7*progress)));
    add(tube(arc,.016,20),8,1,vector(.23*sin(angle),height,.23*cos(angle)),rotate(.36+index*.21,angle,.44));
  }
  for(let index=0;index<4;index++) {
    const angle=1.7*index+seed;
    const trail=sample(22,progress=>vector(.118*sin(progress*7.3+index),1.164-.156*progress-.085*cos(angle)*progress,.365*progress));
    add(tube(trail,.025),9,1,vector(),rotate(0,angle));
  }
  for(let index=0;index<135;index++) {
    const angle=(random()-.5)*tau;
    const level=-1.3+1.58*random();
    const distance=.445+(level+1.355)*.0535;
    const size=.003+.015*random()**3;
    add(sphere(size,size*1.19,size,8),10,.7,vector(distance*sin(angle),level,distance*cos(angle)));
  }
  return merge();
}

export function garnish() {
  const fruit=collection();
  tomato(fruit.add);
  const onion=collection();
  for(let index=0;index<3;index++) onion.add(new THREE.TorusGeometry(.44-index*.047,.022,8,48),8,1-.1*index);
  const pepper=collection();
  const pepperBody=deform(new THREE.CylinderGeometry(.09,.003,1,20,18,true),(_,across,rise)=>{
    const radius=.123*Math.pow(sin(rise*2.99),.61)*(.34+.86*rise);
    return [radius*sin(tau*across)-.35*(1-rise)**2,rise-.5,radius*cos(tau*across)];
  });
  pepper.add(pepperBody,5,.94);
  pepper.add(tube([vector(0,.49,0),vector(.023,.58,0),vector(.12,.63,.033)],.027,12),6,.61);
  const leaf=collection();
  leaf.add(lettuce(4).scale(2.1,2.1,2.1).translate(0,-.37,0),6);
  const sauce=collection();
  const path=sample(110,progress=>{
    const angle=progress*5.81;
    const radius=.72+.14*sin(angle*3)+.09*cos(angle*5);
    return vector(radius*sin(angle),-.91+1.54*progress+.13*sin(angle*3),radius*cos(angle));
  });
  sauce.add(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(path),150,.063,12).scale(1,1.34,1),11);
  for(let index=2;index<110;index+=3) {
    const drop=.014+.029*sin(index)**2;
    const center=path[index].clone().multiply(vector(1.21,1.34,1.21));
    center.y+=.185*cos(index*3);
    sauce.add(sphere(drop,drop*1.58,drop,8),11,1,center,rotate(0,index,1.1));
  }
  return [fruit.merge(),onion.merge(),pepper.merge(),leaf.merge(),sauce.merge()];
}
