# =========================================
# MULTI-MODAL DATA PROCESSING PROJECT
# =========================================

import pandas as pd
from PIL import Image # pip install pillow
import whisper

# -----------------------------
# TEXT DATA
# -----------------------------

with open("reviews.txt", "r", encoding="utf-8") as f:
    reviews = f.read()

print("\nTEXT DATA LOADED")

# -----------------------------
# CSV DATA
# -----------------------------

df = pd.read_csv("customers.csv")

print("\nCSV DATA LOADED")
print(df.head())

# -----------------------------
# IMAGE DATA
# -----------------------------

img = Image.open("product.jpg")

img = img.resize((224, 224))

img.save("processed_product.jpg")

print("\nIMAGE DATA PROCESSED")

# -----------------------------
# AUDIO DATA
# -----------------------------

model = whisper.load_model("base")

result = model.transcribe("call.mp3")

print("\nAUDIO TRANSCRIBED")
print(result["text"])

# -----------------------------
# FINAL OUTPUT
# -----------------------------

print("\nALL DATA TYPES LOADED SUCCESSFULLY!")