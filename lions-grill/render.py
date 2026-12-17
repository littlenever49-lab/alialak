"""Rasterize the baked Three.js shots with EGL, or export a proof sheet."""
import json
from pathlib import Path
import sys
import moderngl as gl
import numpy as np
from PIL import Image

build = Path('build')
timeline = json.loads((build/'timeline.json').read_text())
proof = len(sys.argv) == 1
size = (270,480) if proof else (720,1280)
context = gl.create_standalone_context(backend='egl')
screen = context.simple_framebuffer(size,components=4)
screen.use()
context.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA

vertex = '''#version 330
in vec3 position;
in vec2 texcoord;
out vec2 uv;
uniform mat4 transform;
void main(){
    uv = texcoord;
    gl_Position = transform*vec4(position,1.0);
}
'''
program = context.program(vertex_shader=vertex,fragment_shader=Path('studio.frag').read_text())
meshes={}
for path in build.glob('*.bin'):
    buffer=context.buffer(path.read_bytes())
    meshes[path.stem]=context.vertex_array(program,[(buffer,'3f 2f','position','texcoord')])
textures={}
for path in build.glob('*.png'):
    image=Image.open(path).convert('RGBA').transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    texture=context.texture(image.size,4,image.tobytes())
    texture.build_mipmaps()
    texture.repeat_x=texture.repeat_y=False
    textures[path.stem]=texture

identity=np.diag([2,2,1,1]).astype('f4')
def draw(number):
    scene=timeline[number]
    screen.clear()
    context.disable(gl.DEPTH_TEST|gl.BLEND)
    program['clock'].value=scene['time']
    program['palette'].value=scene['palette']
    program['phase'].value=scene['phase']
    program['flash'].value=scene['flash']
    program['ring'].value=scene['ring']
    program['burst'].value=scene['burst']
    program['mode'].value=0
    program['transform'].write(identity)
    meshes['postcard'].render()
    context.enable(gl.DEPTH_TEST|gl.BLEND)
    for shape,texture,matrix in scene['layers']:
        program['transform'].write(np.array(matrix,dtype='f4'))
        program['mode'].value={'sleeve':1,'filling':2,'postcard':3}[shape]
        textures[texture].use()
        meshes[shape].render()
    context.disable(gl.DEPTH_TEST)
    program['mode'].value=4
    program['transform'].write(identity)
    meshes['postcard'].render()
    return screen.read(components=3)

if proof:
    sheet=Image.new('RGB',(6*size[0],4*size[1]))
    for index,seconds in enumerate([.6,2.6,4.5,7,8.8,10.3,11.9,13.2,14.2,15.9,17.8,20.4,21.4,22.7,26.4,31,34,36.3,40.4,42.5,45.6,47.5,51.7,54]):
        image=Image.frombytes('RGB',size,draw(round(60*seconds))).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        sheet.paste(image,(index%6*size[0],index//6*size[1]))
    sheet.save(build/'proof.jpg',quality=94)
else:
    for frame in range(int(sys.argv[1]),int(sys.argv[2])):
        sys.stdout.buffer.write(draw(frame))
