# Vedic Horoscope Chatbot (GPT-2 + LoRA)

A personalized horoscope generator powered by a fine-tuned GPT-2 model and real-time Vedic astrology calculations.

## 🌟 Features
- **Scientific Accuracy**: Uses `skyfield` and `pyswisseph` logic to calculate real-time planetary positions (Sun, Moon, Rahu, Ketu, etc.) and Panchanga (Tithi, Nakshatra).
- **AI Generation**: A GPT-2 model fine-tuned on thousands of horoscopes to generate styled predictions based on the astronomical data.
- **Optimized for Consumer Hardware**: Uses **4-bit Quantization (QLoRA)** to run on GPUs with low VRAM (e.g., RTX 3050 4GB).

## 🚀 Installation

### 1. Prerequisites
- **Python 3.10** (Required for PyTorch CUDA support on Windows).
- **NVIDIA GPU** (RTX series recommended for 4-bit quantization).

### 2. Setup
Run the following commands in PowerShell:

```powershell
# 1. Create a virtual environment
py -3.10 -m venv venv

# 2. Activate the environment
.\venv\Scripts\activate

# 3. Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers bitsandbytes peft accelerate skyfield protobuf
```

## 🧠 Training the Model
If you want to retrain the model from scratch:

1. **Fetch Data**:
   ```powershell
   python data_loader.py
   python preprocess.py
   ```
2. **Download Base Model**:
   ```powershell
   python download_snapshot.py
   ```
3. **Train (GPU)**:
   ```powershell
   python train_model_gpu.py
   ```
   *Training takes approx. 10-15 minutes on an RTX 3050.*

## 🔮 Running the Chatbot
To generate horoscopes:

```powershell
python chatbot_gpu.py
```

**Usage**:
1. Enter your **Sun Sign** (e.g., `Aries`, `Libra`).
2. Enter the **Date** (YYYY-MM-DD) or press **Enter** to use today's date.
3. The AI will calculate the planetary alignment for that specific day and generate your forecast.

## 📂 Project Structure
- `chatbot_gpu.py`: Main application for inference.
- `astro_engine.py`: Astrology calculation engine.
- `train_model_gpu.py`: Training script with QLoRA/4-bit config.
- `manual_tokenizer/`: Local backup of tokenizer files.
- `horoscope_model/`: Directory containing the fine-tuned adapter weights.
