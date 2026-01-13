# Deblur Web App


Simple Flask app that accepts an uploaded image, runs a deep deblurring model if provided, or a classical fallback (unsupervised Wiener), and lets the user preview and download the result.


## Quickstart
1. Create a virtualenv and install requirements.
2. (Optional) Place your pretrained PyTorch model at `models/deblur_model.pth` and implement your model class in `model_loader.py`.
3. Run `python app.py` and open `http://127.0.0.1:5000`.