#version 330
in vec2 uv;
in vec3 localPoint,worldPoint,worldNormal;
in float shade,visibility;
flat in int material;
out vec4 result;
uniform sampler2D artwork;
uniform float clock,phase,flash;
uniform bool ring,burst;
uniform int mode,palette;

const vec3 colors[8]=vec3[8](vec3(.81,.034,.06),vec3(.92,.019,.17),vec3(.55,.038,.58),vec3(.015,.54,.45),vec3(.94,.32,.015),vec3(.95,.035,.053),vec3(.81,.1,.018),vec3(.29,.074,.57));
const vec3 honey=vec3(1.,.59,.20);
float hash(vec2 coord){
    vec3 seed=fract(coord.xyx*.1031);
    seed+=dot(seed,seed.yzx+33.33);
    return fract((seed.x+seed.y)*seed.z);
}
float bell(float offset,float width){
    return exp(-offset*offset/(width*width));
}
float noiseAt(vec2 point){
    vec2 cell=floor(point),part=fract(point);
    part=part*part*(3.-2.*part);
    return mix(mix(hash(cell),hash(cell+vec2(1,0)),part.x),mix(hash(cell+vec2(0,1)),hash(cell+1.),part.x),part.y);
}
vec3 illuminate(){
    vec3 normal=normalize(worldNormal);
    vec3 eye=normalize(vec3(0.,0.,8.)-worldPoint);
    if(dot(normal,eye)<0.) normal=-normal;
    vec2 detail=localPoint.xy+localPoint.z*vec2(.69,.42);
    float grain=noiseAt(detail*304.);
    float mottling=.51*noiseAt(detail*26.)+.31*noiseAt(detail*69.)+.18*grain;
    float gloss=.24;
    vec3 albedo=vec3(.98,.78,.43);
    if(material==1){
        albedo=texture(artwork,uv).rgb;
        gloss=.28+.24*albedo.r;
    }else if(material==2){
        gloss=.96;
    }else if(material==3){
        float mark=sin((uv.x*4.2-uv.y*4.8)*6.28+.22*noiseAt(uv*35.));
        float roast=smoothstep(.54,.74,mottling+.18*smoothstep(.73,1.,mark));
        albedo=mix(vec3(1.,.83,.55),vec3(.32,.099,.026),roast)*(.85+.26*grain);
        gloss=.042;
    }else if(material==4){
        float sear=smoothstep(.27,.73,mottling+.12*sin(uv.x*53.+uv.y*29.));
        albedo=mix(vec3(.99,.63,.286),vec3(.21,.045,.009),sear)*(.68+grain*.52);
        gloss=.2;
    }else if(material==5){
        albedo=vec3(.93,.034,.009)+vec3(.09,.042,.019)*mottling;
        gloss=.62;
    }else if(material==6){
        albedo=mix(vec3(.086,.29,.009),vec3(.65,.91,.086),mottling+.1*uv.y);
        albedo+=.18*bell(uv.x-.5,.018);
    }else if(material==7){
        albedo=mix(vec3(.71,.91,.34),vec3(.079,.35,.024),smoothstep(.66,.74,uv.y));
    }else if(material==8){
        albedo=mix(vec3(.94,.79,.86),vec3(.54,.09,.32),smoothstep(.25,.82,uv.y));
    }else if(material==9){
        albedo=vec3(1.,.94,.76);gloss=.38;
    }else if(material==10){
        albedo=vec3(.28,.073,.057)+pow(1.-max(0.,dot(eye,normal)),2.)*.67;gloss=1.7;
    }else if(material==11){
        albedo=vec3(.92,.087,.016);gloss=.86;
    }
    if(material==3 || material==4) normal=normalize(normal+vec3(grain-.5,mottling-.5,0.)*.44);
    vec3 reflection=reflect(-eye,normal);
    vec3 key=normalize(vec3(-.6+.33*sin(clock*1.8),.84,.64));
    float lighting=.46+.63*max(0.,dot(normal,key))+.18*max(0.,normal.z);
    vec3 light=albedo*shade*lighting*(.29+.76*sqrt(visibility));
    float stripe=bell(reflection.x+.8+.09*sin(clock*2.),.115)*smoothstep(-.36,.25,reflection.z);
    float softbox=pow(max(0.,dot(reflection,key)),26.);
    float edge=pow(1.-max(0.,dot(normal,eye)),2.6);
    light+=gloss*(.62*stripe+softbox+.39*bell(reflection.x-.68,.21)*smoothstep(.22,.48,reflection.z))*vec3(1.,.89,.8);
    light+=edge*mix(vec3(1.,.28,.056),vec3(.63,.75,1.),smoothstep(-.12,.71,normal.x))*.94;
    return light;
}
float sparks(vec2 coord,float scale,float speed){
    vec2 cell=coord*scale-vec2(.38,speed)*clock;
    vec2 base=floor(cell);
    float choice=hash(base);
    vec2 spot=fract(cell)-.22-.56*vec2(choice,hash(base+42.));
    spot.x+=.08*sin(3.*clock+choice*35.);
    spot.y*=.7;
    float radius=length(spot);
    return choice*choice*(bell(radius,.011+.024*choice)+.25*bell(radius,.092));
}
void main(){
    vec2 point=(uv-.5)*vec2(2.,3.55556);
    float radius=length(point);
    vec3 base=colors[palette];
    float grain=hash(gl_FragCoord.xy+floor(clock*60.))-.5;
    if(mode==0){
        vec2 light=point-vec2(.48*sin(clock*2.),.5*cos(clock*1.3));
        vec3 color=vec3(.035,.013,.032)+base*(.84*bell(length(light),1.06)+.28*bell(radius,1.74));
        color+=vec3(.21,.17,.33)*bell(point.x+.76+.36*sin(clock+point.y*.5),.26)*bell(point.y-.46,1.24);
        color+=honey*.37*bell(point.x-.72+.31*sin(clock*1.2+point.y),.22)*bell(point.y+.43,1.24);
        if(palette==5) color=mix(color,vec3(.78,.018,.068),.66*bell(radius,1.68));
        if(ring){
            float size=1.03+.082*sin(clock*3.015)+.1*phase;
            vec3 cream=vec3(.99,.861,.65)-.045*radius;
            if(palette==4 || palette==0 && clock>13.59 && clock<15.17) color=mix(cream,base,smoothstep(-.004,.004,size-radius));
            else if(palette!=5 && clock<10.)color=mix(color,cream,smoothstep(-.005,.005,size-radius));
            color+=honey*(.75*bell(radius-size,.008)+.44*bell(radius-size-.052,.004)+.36*bell(radius-size,.08));
            float angle=atan(point.y,point.x)+clock*.67;
            if(clock>19.&&palette!=5) color+=honey*bell(radius-size-.11,.058)*smoothstep(.971,.997,cos(angle*36.));
        }
        if(burst || palette==6){
            float angle=atan(point.y,point.x);
            float height=.96+.21*cos(angle*6.+clock*4.)+.094*sin(angle*13.-clock*5.)+.11*sin(angle*3.);
            float edge=radius-height;
            color+=vec3(.62,.14,.01)*bell(edge,.16)+vec3(.95,.37,.11)*bell(edge,.018);
            color+=vec3(.45,.105,.02)*bell(edge+.095,.03)*(.55+.45*cos(angle*21.+clock));
        }
        color+=honey*.81*sparks(point,7.,2.1)+vec3(.93,.3,.16)*.62*sparks(point,15.,3.);
        result=vec4(color+grain*.026,1.);
        return;
    }
    if(mode==4){
        float energy=sparks(point,3.9,1.83)*.82;
        vec3 color=vec3(1.,.81,.45);
        float opacity=energy+flash*.29;
        result=vec4(color,opacity);
        return;
    }
    if(material==0){
        result=texture(artwork,uv);
        if(result.a<.24)discard;
    }else{
        result=vec4(illuminate()+grain*.018,1.);
    }
}
