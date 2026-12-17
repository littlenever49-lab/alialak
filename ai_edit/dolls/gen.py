# Run from a work dir: reads poses/skel_*.png, writes gen/<pose>_<seed>.png.
"""Generate suited full-body figures from the hand-authored skeletons."""
import sys, time, torch
from PIL import Image
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, AutoencoderKL, DPMSolverMultistepScheduler
torch.set_num_threads(18)
dt = torch.bfloat16
cn = ControlNetModel.from_pretrained('lllyasviel/control_v11p_sd15_openpose', torch_dtype=dt)
vae = AutoencoderKL.from_pretrained('stabilityai/sd-vae-ft-mse', torch_dtype=dt)
pipe = StableDiffusionControlNetPipeline.from_pretrained('SG161222/Realistic_Vision_V5.1_noVAE', controlnet=cn, vae=vae,
                                                         torch_dtype=dt, safety_checker=None, requires_safety_checker=False)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, algorithm_type='dpmsolver++', use_karras_sigmas=True)
BASE = ('RAW photo, {what}, slim 40 year old man with short messy brown hair, dark charcoal suit, white dress shirt, '
        'light blue tie, black leather shoes, plain light gray studio background, soft light, sharp focus, 8k, dslr')
NEG = ('deformed, disfigured, extra limbs, extra fingers, mutated hands, missing arms, cropped, blurry, cartoon, '
       'drawing, 3d render, text, watermark, two people, multiple people')
WHAT = {
  'point': 'full body photo of a man standing and pointing his finger to the side, head turned to the side',
  'bow': 'full body photo of a man bowing politely, head lowered, right hand on his chest',
  'fly': 'full body photo of a man in a buttoned suit jacket and long trousers, black socks and black shoes, falling horizontally through the air, one arm raised, legs stretched',
  'desk': 'photo of a man sitting at a wooden desk with a laptop, hands resting on the desk, looking at the camera, office',
  'globe': 'photo of a man holding a large crystal ball sphere with both hands in front of his body, looking at the camera',
  'reach': 'close-up photo of a man reaching his open hand towards the camera, fingers spread, dramatic, looking at the camera',
}
name, seeds = sys.argv[1], [int(s) for s in sys.argv[2].split(',')]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 24
skel = Image.open(f'poses/skel_{name}.png').convert('RGB')
for s in seeds:
    t = time.time()
    img = pipe(BASE.format(what=WHAT[name]), negative_prompt=NEG, image=skel, width=skel.width, height=skel.height,
               num_inference_steps=steps, guidance_scale=6.0, controlnet_conditioning_scale=1.0,
               generator=torch.Generator().manual_seed(s)).images[0]
    img.save(f'gen/{name}_{s}.png'); print(name, s, f'{time.time()-t:.0f}s', flush=True)
