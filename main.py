from realesrgan import RealESRGANer;
from basicsr.archs.rrdbnet_arch import RRDBNet;
import torch
import numpy as np;
from PIL import Image;

import warnings
warnings.filterwarnings('ignore')

model_path = 'RealESRGAN_x4plus.pth'

state_dict = torch.load(model_path, map_location=torch.device('cpu')) ['params_ema']

model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4 )
model.load_state_dict(state_dict, strict= True)

torch.set_default_dtype(torch.float32)
model = model.float()

upsampler = RealESRGANer(
    scale= 4,
    model_path=model_path,
    model=model,
    tile=0,
    pre_pad=0,
    half=False
)

Img = Image.open('image.png').convert('RGB')
Img = np.array(Img)

output, _ = upsampler.enhance(Img, outscale=4)

output_img = Image.fromarray(output)
output_img.save('output.jpg')
output_img.show()