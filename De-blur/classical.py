import numpy as np
from PIL import Image
from skimage.restoration import unsupervised_wiener




def classical_deblur(pil_img):
    arr = np.array(pil_img.convert('RGB')) / 255.0
    deblurred = np.zeros_like(arr)
    init_psf = np.ones((5,5)) / 25.0
    for c in range(3):
        channel = arr[:,:,c]
        deconv, _ = unsupervised_wiener(channel, init_psf)
        deblurred[:,:,c] = np.clip(deconv, 0, 1)
    return Image.fromarray((deblurred*255).astype('uint8'))