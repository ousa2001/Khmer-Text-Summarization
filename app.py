from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
import torch
import warnings
from transformers import MBartForConditionalGeneration, MBart50Tokenizer
# from transformers import MT5ForConditionalGeneration, T5Tokenizer
import logging
import time

# Disable transformers info/warning messages
logging.getLogger("transformers").setLevel(logging.ERROR)

# ================== Config ==================
load_dotenv()
app = Flask(__name__)

# ================== Suppress warnings ==================
warnings.filterwarnings("ignore", category=FutureWarning)
# warnings.filterwarnings("ignore", message=".*legacy behaviour.*")

# ================== Model ==================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_name = "facebook/mbart-large-50"
# model_name = "google/mt5-small"
tokenizer = MBart50Tokenizer.from_pretrained(model_name, src_lang="km_KH", tgt_lang="km_KH")
# tokenizer = T5Tokenizer.from_pretrained(model_name)

model_path = r"D:\ITC File\Year4\Internship document\Text_Generation\Web_interface_KhmerTextSummarization\Project\model\best_model_mbart_headlinegeneration.pth"
model = MBartForConditionalGeneration.from_pretrained(model_name)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()
print(f"Model loaded successfully on {device}.")

# ================== Summarization ==================
def summarize_text(input_text):
    if not input_text.strip():
        return ""
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=1024, )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        summary_ids = model.generate(inputs["input_ids"], max_length=150, num_beams=5, length_penalty=2.0, early_stopping=True)
        summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

    return summary.strip() or "មិនអាចសង្ខេបបានទេ។"

def clean_text(summary):
    last_index = summary.rfind("។")
    if last_index != -1:
        summary = summary[:last_index + 1]
    return summary.strip() or "មិនអាចសង្ខេបបានទេ។"

# ================== Routes ==================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/how_to_use')
def how_to_use():
    return render_template('how_to_use.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/summarize', methods=['POST'])
def summarize():
    data = request.get_json()
    input_text = data.get("text", "").strip()

    output_text = summarize_text(input_text)
    cleaned_summary = clean_text(output_text)
    return jsonify({"summary": cleaned_summary})

# ================== Run server ==================
if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)

