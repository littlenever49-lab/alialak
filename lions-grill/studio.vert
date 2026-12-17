#version 330
in vec3 position,normal;
in vec2 texcoord,surface;
in float exposure;
out vec2 uv;
out vec3 localPoint,worldPoint,worldNormal;
out float shade,visibility;
flat out int material;
uniform mat4 transform,projection;
uniform int mode;
void main(){
    uv=texcoord;
    localPoint=position;
    worldPoint=(transform*vec4(position,1.)).xyz;
    worldNormal=mat3(transform)*normal;
    material=int(surface.x+.5);
    shade=surface.y;
    visibility=exposure;
    gl_Position=mode==1 ? projection*vec4(worldPoint,1.) : vec4(worldPoint,1.);
}
