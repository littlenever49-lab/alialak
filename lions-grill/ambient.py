"""Bake vertex visibility from depth maps around the five assembled wraps."""
from pathlib import Path
import moderngl as gl
import numpy as np

context=gl.create_standalone_context(backend='egl')
program=context.program(vertex_shader='''#version 330
in vec3 position;
uniform mat3 view;
void main(){gl_Position=vec4(view*position,1.);}
''',fragment_shader='''#version 330
void main(){}
''')
resolution=768
depth=context.depth_texture((resolution,resolution))
target=context.framebuffer(depth_attachment=depth)
target.use()
context.enable(gl.DEPTH_TEST)

def visibility(path):
    vertices=np.fromfile(path,np.float32).reshape(-1,10)
    positions=vertices[:,:3].copy()
    normals=vertices[:,3:6].copy()
    result=np.zeros(len(vertices))
    total=np.zeros(len(vertices))
    geometry=context.vertex_array(program,[(context.buffer(positions),'3f','position')],context.buffer(path.with_suffix('.tri').read_bytes()))
    for index in range(48):
        latitude=(index+.5)/24-1
        angle=index*2.39996
        radius=np.sqrt(1-latitude**2)
        forward=np.array([np.sin(angle)*radius,latitude,np.cos(angle)*radius])
        side=np.array([np.cos(angle),0,-np.sin(angle)])
        view=np.array([side,np.cross(forward,side),forward],np.float32)/1.54
        program['view'].write(view.T.copy())
        target.clear()
        geometry.render()
        shadow=np.frombuffer(depth.read(),np.float32).reshape(resolution,resolution)
        projected=(positions@view.T)*.5+.5
        column,row=(projected[:,:2]*resolution).astype(int).T
        weight=np.maximum(.0,-normals@view[2])
        result+=weight*(projected[:,2]<shadow[row,column]+.0026)
        total+=weight
    return np.clip(result/np.maximum(total,.0001),0,1).astype('f4')

for path in Path('build').glob('wrap*.mesh'):
    visibility(path).tofile(path.with_suffix('.ao'))
