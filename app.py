import os
import sqlite3
import torch
import io
import base64
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, session, send_from_directory, flash, jsonify, make_response
from PIL import Image
from torchvision import transforms, utils
from torchvision.transforms.functional import resize

try:
    from rnn_gan_sketch2face import RNN_Generator
except ImportError:
    class RNN_Generator:
        def __init__(self): pass
        def to(self, device): return self
        def load_state_dict(self, state_dict): pass
        def eval(self): pass
        def __call__(self, x): return torch.zeros(x.size(0), 3, 128, 128)
            
app = Flask(__name__)
app.secret_key = 'your_super_secure_secret_key' 
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

def init_db():
    with sqlite3.connect('app.db') as conn:
        conn.execute('CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, password TEXT)')
init_db()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = RNN_Generator().to(device)
MODEL_LOADED = False
try:
    model_path = "rnn_gan_generator.pth"
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        MODEL_LOADED = True
except Exception as e:
    print(f"Error loading model: {e}. Running in dummy mode.")
    
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

def login_required(f):
    def wrapper(*args, **kwargs):
        if 'user' not in session:
            flash("You need to login to access this page.", "danger")
            return redirect(url_for('index'))
        return f(*args, **kwargs)
    wrapper.__name__ = f.__name__
    return wrapper

@app.route('/', methods=['GET', 'POST'])
def index():
    if 'user' in session:
        return render_template('index.html', title="Home | Generator")
    
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        with sqlite3.connect('app.db') as conn:
            user = conn.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password)).fetchone()
            if user:
                session['user'] = username
                flash("Login successful! Start generating faces.", "success")
                return redirect(url_for('index'))
            flash("Invalid credentials or user not found.", "danger")
            return redirect(url_for('index'))

    return render_template('index.html', title="Login")

@app.route('/register', methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form['username']
        password = request.form['password']
        if not username or not password:
            flash("Username and Password are required.", "danger")
            return render_template('register.html', title="Register")

        try:
            with sqlite3.connect('app.db') as conn:
                conn.execute("INSERT INTO users VALUES (?, ?)", (username, password))
                conn.commit()
            flash("Registration successful! Please login.", "success")
            return redirect(url_for('index'))
        except sqlite3.IntegrityError:
            flash("Username already exists.", "danger")
            return render_template('register.html', title="Register")

    return render_template('register.html', title="Register")

@app.route('/generate', methods=["POST"])
@login_required
def generate_face():
    file = request.files.get('sketch')
    username = session['user']

    if not file:
        return jsonify({"error": "No sketch file uploaded."}), 400
    
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    sketch_filename = f"{username}_{timestamp_str}_sketch.png"
    output_filename = f"{username}_{timestamp_str}_output.png"
    sketch_path = os.path.join(app.config['UPLOAD_FOLDER'], sketch_filename)
    output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
    
    try:
        sketch_img = Image.open(file.stream).convert("L")
        sketch_img.save(sketch_path)

        img_tensor = transform(sketch_img).unsqueeze(0).to(device)
        
        if MODEL_LOADED:
            with torch.no_grad():
                result_tensor = model(img_tensor) 
            
            resized_result = resize(result_tensor[0], [300, 300]) 
            utils.save_image((resized_result + 1) / 2, output_path)
        else:
            dummy_img = Image.new("RGB", (300, 300), color=(100, 150, 200))
            dummy_img.save(output_path)

        result_img = Image.open(output_path).convert("RGB")
        buffered = io.BytesIO()
        result_img.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
        response = {"image": img_str, "output_filename": output_filename, "success": True}
        
        if not MODEL_LOADED:
            return jsonify({"image": img_str, "output_filename": output_filename, "error": "Model not loaded. Using placeholder output."}), 503

        return jsonify(response)
    
    except Exception as e:
        print(f"Generation error: {e}")
        return jsonify({"error": f"Internal server error during generation: {e}"}), 500

@app.route('/result')
@login_required
def show_result():
    flash("This page is for direct download after generation. Please use the Home page.", "danger")
    return redirect(url_for('index'))


@app.route('/download/<filename>')
@login_required
def download_file(filename):
    """Allows user to download the generated file directly from the output folder."""
    try:
        return send_from_directory(
            app.config["OUTPUT_FOLDER"], 
            filename, 
            as_attachment=True, 
            download_name=f"3D_Face_Generated.png"
        )
    except FileNotFoundError:
        flash("Generated file not found.", "danger")
        return redirect(url_for('index'))


@app.route('/manual')
def manual():
    return render_template('manual.html', title="User Manual")

@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        flash("Thank you for your message! We will get back to you shortly.", "success")
        return redirect(url_for('contact'))
    
    return render_template('contact.html', title="Contact Us")


@app.route('/about')
def about():
    return render_template('about.html', title="About")

@app.route('/simulation')
def simulation():
    return render_template('simulation.html', title="Simulation")


@app.route('/uploads/<filename>')
@login_required
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

@app.route('/outputs/<filename>')
@login_required
def output_file(filename):
    return send_from_directory(app.config["OUTPUT_FOLDER"], filename)

@app.route('/logout')
def logout():
    session.pop('user', None)
    flash("You have been logged out.", "success")
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True, port=5000)