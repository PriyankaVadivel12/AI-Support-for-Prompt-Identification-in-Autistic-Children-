# AI Support for Prompt Identification in Autistic Children

> A deep learning system that reconstructs full-word audio from fragmented speech inputs to support language development in children with Autism Spectrum Disorder (ASD).

📄 **Published:** IEEE Conference, May 2024

---

## 📌 Problem Statement

Children with Autism Spectrum Disorder (ASD) often struggle with partial or fragmented speech — producing incomplete words or sounds that are difficult for caregivers and therapists to interpret. Traditional speech therapy tools lack the ability to automatically identify and reconstruct these partial prompts in real time.

This project addresses that gap by building an AI-powered pipeline that:
- Accepts **fragmented or partial word audio** as input
- Predicts and reconstructs the **most likely intended full word**
- Supports therapists with **data-driven prompt identification**

---

## 🧠 Model Architecture

The system uses a **hybrid GAN-RNN deep learning framework**:

```
Fragmented Audio Input
        ↓
Voice Tokenization & Feature Extraction (Python Pipeline)
        ↓
Noise Reduction (30% noise reduction achieved)
        ↓
RNN — Sequential Pattern Recognition
        ↓
GAN — Audio Reconstruction & Generation
        ↓
Full-Word Audio Output
```

| Component | Role |
|---|---|
| **RNN (Recurrent Neural Network)** | Captures temporal sequence patterns in speech |
| **GAN (Generative Adversarial Network)** | Reconstructs complete audio from partial inputs |
| **Feature Extraction Pipeline** | Tokenizes voice input and extracts acoustic features |

---

## 📊 Results & Performance

| Metric | Score |
|---|---|
| Reconstruction Accuracy | **92%** |
| F1-Score | **0.89** |
| ROC-AUC | **0.94** |
| Noise Reduction | **30%** |

> Validated in collaboration with **speech therapists** to ensure clinical relevance and practical usability.

---

## 📁 Repository Structure

```
├── partial_word_prediction.py           # Core prediction pipeline
├── Partial word prediction.ipynb        # Jupyter Notebook (Colaboratory)
├── Partial word recognition output.mp4  # Demo video output
├── README.md
├── LICENSE
└── .gitignore
```

---

## 🛠️ Tech Stack

- **Language:** Python
- **Deep Learning:** GANs, RNNs
- **Libraries:** TensorFlow / Keras, NumPy, Librosa, Matplotlib
- **Environment:** Google Colaboratory
- **Evaluation:** Scikit-learn (F1, ROC-AUC)

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install tensorflow numpy librosa matplotlib scikit-learn
```

### Run the Prediction Pipeline

```bash
python partial_word_prediction.py
```

### Or open the Notebook

Open `Partial word prediction.ipynb` in [Google Colab](https://colab.research.google.com/) and run all cells.

---

## 🎥 Demo

A sample output video (`Partial word recognition output.mp4`) is included in the repository demonstrating the model reconstructing partial speech inputs into full-word audio predictions.

---

## 📚 Publication

> **AI Support for Prompt Identification in Autistic Children**
> *IEEE Conference — May 2024*
> Priyanka Vadivel

---

## 🤝 Acknowledgements

Special thanks to the **speech therapists** who contributed domain expertise in validating the model's clinical applicability and the children and families who inspired this research.

---

## 👩‍💻 Author

**Priyanka Vadivel**
📧 vadivel.p@northeastern.edu
🐱 [github.com/PriyankaVadivel12](https://github.com/PriyankaVadivel12)
💼 [linkedin.com/in/priyankavadivel](https://linkedin.com/in/priyankavadivel)
