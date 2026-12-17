#version 330
in vec2 uv;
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
        if(burst){
            float arc=point.y+.91-.25*sin(3.4*point.x+clock*3.5)-point.x*.25;
            float width=.19+.103*sin(point.x*3.3-clock*2.);
            float stripe=arc/width;
            if(abs(stripe)<1.){
                color=vec3(.68,.034,.009)+vec3(.27,.076,.01)*stripe;
                color+=honey*(bell(stripe-.78,.1)+bell(stripe+.88,.043)+.4*bell(stripe+.32,.13));
                color+=.5*bell(stripe-.83,.045);
                opacity=.95;
            }
        }
        result=vec4(color,opacity);
        return;
    }
    vec4 sampleColor=texture(artwork,uv);
    if(sampleColor.a<.24)discard;
    vec3 color=sampleColor.rgb;
    if(mode==1){
        if(!gl_FrontFacing)discard;
        float angle=(uv.x-.5)*6.283185;
        float spot=angle+.17*sin(clock*2.3+uv.y*1.1);
        float gold=smoothstep(.2,.78,color.r);
        color*=.59+.57*cos(angle-.18)+.08*sin(uv.y*4.+clock*2.);
        float rim=bell(spot-1.26,.14)+.82*bell(spot+1.31,.17);
        color+=rim*vec3(.99,.36,.081)+bell(spot+.77,.24)*vec3(.14,.11,.125);
        color+=vec3(.13,.087,.065)*bell(spot-.68,.145)+gold*bell(spot+.42,.21)*.23;
        color+=vec3(.23,.16,.13)*bell(uv.y-.988,.005);
        color+=.035*(hash(floor(uv*vec2(1670.,800.)))-.5);
    } else if(mode==2){
        color*=.94+.11*sin(uv.x*3.14)+.048*sin(clock*3.+uv.x*7.);
        color+=vec3(.26,.07,.025)*bell(uv.x-.04,.12);
    }
    result=vec4(color+grain*.016,sampleColor.a);
}
