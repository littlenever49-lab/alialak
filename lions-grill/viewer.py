"""Pack the hero mesh, exposure and film shaders into an offline WebGL2 viewer."""
from base64 import b64encode
from pathlib import Path

build=Path('build')
page=Path('viewer.html').read_text()
for extension in ('vert','frag'):
    shader=Path('studio.'+extension).read_text().replace('#version 330','#version 300 es\nprecision highp float;\nprecision highp int;')
    page=page.replace('@'+extension+'@',shader)
for extension in ('mesh','tri','ao','png'):
    page=page.replace('@'+extension+'@',b64encode((build/('wrap0.'+extension)).read_bytes()).decode())
(build/'Lions-Grill.html').write_text(page)
