ALLOWED_EXT = {'png','jpg','jpeg','bmp'}
from PIL import Image
import numpy as np


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.',1)[1].lower() in ALLOWED_EXT




def pil_to_np(pil_img):
    arr = np.array(pil_img)
    if arr.ndim == 2:
        return arr.astype('float32') / 255.0
    return arr.astype('float32') / 255.0




def np_to_pil(arr):
    arr = (arr*255).clip(0,255).astype('uint8')
    if arr.ndim == 2:
        return Image.fromarray(arr, mode='L')
    return Image.fromarray(arr)