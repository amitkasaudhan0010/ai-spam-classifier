import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from src.train import load_dataset, train_model
import joblib
from PIL import Image, ImageDraw, ImageFont

def generate_app_screenshot():
    os.makedirs("assets", exist_ok=True)
    
    width, height = 1200, 800
    img = Image.new("RGB", (width, height), color="#0e1117")
    draw = ImageDraw.Draw(img)
    
    draw.rectangle([0, 0, width, 50], fill="#262730")
    draw.ellipse([20, 18, 32, 30], fill="#ff5f56")
    draw.ellipse([40, 18, 52, 30], fill="#ffbd2e")
    draw.ellipse([60, 18, 72, 30], fill="#27c93f")
    
    draw.rounded_rectangle([150, 12, 1050, 38], radius=6, fill="#1e1e1e", outline="#333333")
    
    try:
        font_large = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 32)
        font_med = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 18)
        font_small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 14)
    except Exception:
        font_large = ImageFont.load_default()
        font_med = ImageFont.load_default()
        font_small = ImageFont.load_default()
        
    draw.text((170, 16), "🔒 http://localhost:8502", fill="#aaaaaa", font=font_small)
    
    draw.text((100, 100), "📬 AI Spam Message Classifier", fill="#ffffff", font=font_large)
    draw.text((100, 150), "Enter an SMS or email message and let our machine learning model classify it.", fill="#a3a8b8", font=font_med)
    
    draw.line([(100, 190), (1100, 190)], fill="#262730", width=2)
    
    draw.text((100, 230), "Enter your message", fill="#ffffff", font=font_med)
    
    draw.rounded_rectangle([100, 270, 1100, 470], radius=8, fill="#1e1e24", outline="#2b2d37", width=2)
    draw.text((120, 290), "Example: Congratulations! You have won a free prize...", fill="#6b7280", font=font_med)
    
    draw.rounded_rectangle([100, 500, 250, 550], radius=6, fill="#ff4b4b")
    draw.text((125, 515), "Analyze Message", fill="#ffffff", font=font_med)
    
    draw.line([(100, 600), (1100, 600)], fill="#262730", width=2)
    
    draw.text((100, 630), "Built with Python, Scikit-learn and Streamlit.", fill="#6b7280", font=font_small)
    
    screenshot_path = "assets/app_screenshot.png"
    img.save(screenshot_path)
    print(f"App screenshot saved to {screenshot_path}")

def generate_confusion_matrix():
    os.makedirs("assets", exist_ok=True)
    
    model_path = "models/spam_classifier.joblib"
    if not os.path.exists(model_path):
        train_model()
    
    model = joblib.load(model_path)
    df = load_dataset()
    X = df["message"]
    y_true = df["label"]
    
    y_pred = model.predict(X)
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Ham", "Spam"],
                yticklabels=["Ham", "Spam"])
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt.title("Confusion Matrix - AI Spam Classifier", fontsize=14, fontweight="bold")
    
    plot_path = "assets/confusion_matrix.png"
    plt.savefig(plot_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Confusion matrix plot saved to {plot_path}")

if __name__ == "__main__":
    generate_app_screenshot()
    generate_confusion_matrix()
