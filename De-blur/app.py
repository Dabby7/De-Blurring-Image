from flask import Flask, request, render_template, send_file, redirect, url_for, flash
from utils import allowed_file, pil_to_np, np_to_pil
from classical import classical_deblur
from model_loader import load_deep_model, run_deep_model_on_pil


UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
ALLOWED_EXT = {'png', 'jpg', 'jpeg', 'bmp'}


os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


app = Flask(__name__)
app.secret_key = 'replace-this-with-a-secret-key'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER


# Load deep model at startup (if available)
DEVICE = 'cpu'
MODEL = load_deep_model(device=DEVICE)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/process', methods=['POST'])
def process():
    if 'file' not in request.files:
        flash('No file part')
        return redirect(url_for('index'))
    file = request.files['file']
    if file.filename == '':
        flash('No selected file')
        return redirect(url_for('index'))
    if file and allowed_file(file.filename):
        fname = secure_filename(file.filename)
        uid = str(uuid.uuid4())
        infile = os.path.join(app.config['UPLOAD_FOLDER'], uid + '_' + fname)
        file.save(infile)


        method = request.form.get('method', 'deep')
        pil = Image.open(infile)


        try:
            if method == 'deep' and MODEL is not None:
                out_pil = run_deep_model_on_pil(pil, MODEL, device=DEVICE)
            else:
                out_pil = classical_deblur(pil)
            except Exception as e:
                # fallback to classical method
                print('Deep model failed, falling back to classical:', e)
                out_pil = classical_deblur(pil)


        outname = uid + '_out_' + fname
        outfile = os.path.join(app.config['OUTPUT_FOLDER'], outname)
        out_pil.save(outfile)


        return render_template('result.html', infile=url_for('uploaded_file', filename=os.path.basename(infile)), outfile=url_for('output_file', filename=outname))
    else:
        flash('File type not allowed')
        return redirect(url_for('index'))


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_file(os.path.join(app.config['UPLOAD_FOLDER'], filename))


@app.route('/outputs/<filename>')
def output_file(filename):
    return send_file(os.path.join(app.config['OUTPUT_FOLDER'], filename))


if __name__ == '__main__':
    app.run(debug=True)