try:
    import torch
    import torch.nn as nn
    from torchvision import transforms
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


from PIL import Image
import os


MODEL_PATH = os.path.join('models', 'deblur_model.pth')


# Replace this GenericDeblurNet with the actual architecture you will use.
if TORCH_AVAILABLE:
    class GenericDeblurNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(3, 64, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 3, 3, padding=1),
            )
        def forward(self, x):
            return torch.clamp(self.conv(x) + x, 0, 1)




def load_deep_model(device='cpu'):
    if not TORCH_AVAILABLE or not os.path.exists(MODEL_PATH):
        return None
    model = GenericDeblurNet()
    try:
        state = torch.load(MODEL_PATH, map_location=device)
        if isinstance(state, dict):
            model.load_state_dict(state)
        else:
            model = state
        model.to(device)
        model.eval()
        return model
    except Exception as e:
        print('Failed to load model:', e)
        return None




def run_deep_model_on_pil(pil_img, model, device='cpu'):
    if model is None:
        raise RuntimeError('Model is not loaded')
    img = pil_img.convert('RGB')
    to_tensor = transforms.ToTensor()
    inp = to_tensor(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(inp).clamp(0,1).cpu().squeeze(0)
    to_pil = transforms.ToPILImage()
    return to_pil(out)