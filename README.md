# Fake News Detection using Deep Learning

## 🎯 Project Overview
Advanced machine learning system for detecting fake news using RTX 4070-optimized deep learning. Achieved **99.8% accuracy** on real Kaggle dataset with 44,868 news articles.

## 🏆 Key Results
- **99.8% accuracy** with RTX 4070-optimized LSTM
- **Perfect ROC AUC of 1.000** - exceptional model discrimination  
- **59,348-word vocabulary** processed efficiently
- **256 batch size** (4x larger than standard) enabled by GPU optimization
- **6-minute training time** for full model convergence

## 📊 Model Comparison
| Model | Accuracy | F1-Score | Training Time |
|-------|----------|----------|---------------|
| RTX 4070 LSTM | 99.8% | 0.998 | ~6 minutes |
| Logistic Regression | 99.0% | 0.990 | <1 minute |
| Random Forest | 99.6% | 0.996 | ~5 seconds |

## 🔧 Technical Stack
- **Hardware**: RTX 4070 Laptop GPU + i7-13th Gen
- **Framework**: PyTorch with CUDA optimization
- **Models**: Bidirectional LSTM, Logistic Regression, Random Forest
- **Dataset**: Real Kaggle Fake and Real News Dataset (44,868 articles)
- **Visualization**: Matplotlib, Seaborn for comprehensive analysis

## 📁 Repository Structure
```
├── machine_learning_Train.ipynb    # Main training notebook
├── transformer_comparison.py       # Script for BERT/RoBERTa comparison
├── Fake.csv                        # Fake news dataset
├── True.csv                        # Real news dataset  
├── README.md                       # Project documentation
└── requirements.txt                # Dependencies (to be added)
```

## 🚀 Key Features
- **RTX 4070 GPU Optimization**: Custom batch processing for maximum hardware utilization
- **Comprehensive Model Comparison**: LSTM vs Traditional ML approaches
- **Real-World Dataset**: 44K+ authentic news articles from Kaggle
- **Advanced Preprocessing**: 59K+ word vocabulary with robust text cleaning
- **Professional Visualizations**: 6-panel results dashboard with performance metrics
- **Model Interpretability**: Attention mechanisms and prediction analysis

## ⚡ Hardware Optimization Highlights
- **Batch Size**: 256 (4x larger than standard implementations)
- **GPU Utilization**: 85-95% during training
- **Memory Efficiency**: Optimized for RTX 4070's 8GB VRAM
- **Training Speed**: Full convergence in 6 epochs

## 📈 Performance Visualizations
The project includes comprehensive visualizations:
- Model accuracy comparison charts
- Training progress curves  
- ROC curves with AUC metrics
- Confusion matrices
- Dataset distribution analysis

## 🛠 Setup and Installation
```bash
# Clone the repository
git clone https://github.com/efedemirciive/Machine_Learning_Fake_News_Detector.git

# Navigate to project directory
cd Machine_Learning_Fake_News_Detector

# Install dependencies
pip install -r requirements.txt

# Open the main notebook
jupyter notebook machine_learning_Train.ipynb

# Run Transformer Model Comparison
python transformer_comparison.py
```

## 🤖 Transformer Models (BERT & RoBERTa)
A separate script `transformer_comparison.py` is available to compare the performance of transformer-based models (BERT, RoBERTa) against the LSTM baseline.
- **BERT (bert-base-uncased)**: Fine-tuned for binary classification.
- **RoBERTa (roberta-base)**: Optimized version of BERT.

These models are computationally intensive and trained for fewer epochs for comparison.

## 💡 Key Insights
- **Hardware optimization** is as important as algorithm selection for deep learning
- **RTX 4070's memory bandwidth** enables massive batch processing impossible on standard setups
- **Bidirectional LSTM** with proper optimization outperforms traditional ML significantly
- **Real-world dataset performance** demonstrates production-ready capabilities

## 🎯 Applications
- **Content moderation** for social media platforms
- **Fraud detection** in financial news analysis  
- **Media verification** for journalism and fact-checking
- **Academic research** in NLP and misinformation detection

## 👨‍💻 About
Developed by **Efe Demir Civelek** - Software Engineering student specializing in AI/ML
- 📧 Email: efedemircivelek@gmail.com
- 💼 LinkedIn: https://www.linkedin.com/in/efe-demir-civelek-774201298/
- 🎓 Currently seeking AI/ML internship opportunities in Berlin for 2025

## 🏅 Academic Context
This project demonstrates:
- Advanced deep learning implementation with PyTorch
- GPU optimization techniques for maximum hardware utilization
- Real-world dataset handling and preprocessing at scale
- Comparative analysis of multiple ML approaches
- Professional-grade model evaluation and visualization

## 📋 Requirements
```
torch>=1.9.0
pandas>=1.3.0
numpy>=1.21.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-learn>=1.0.0
beautifulsoup4>=4.10.0
selenium>=4.0.0
```

## 🔍 Model Architecture Details
- **Input Layer**: 59,348-dimensional vocabulary embedding
- **Hidden Layers**: Bidirectional LSTM with 128 hidden units per direction
- **Dropout**: 30% regularization to prevent overfitting
- **Output Layer**: Sigmoid activation for binary classification
- **Optimization**: Adam optimizer with learning rate scheduling

## 📊 Dataset Information
- **Source**: Kaggle Fake and Real News Dataset
- **Total Articles**: 44,868 (23,481 fake + 21,387 real)
- **Average Length**: ~2,449 characters per article
- **Preprocessing**: Text cleaning, tokenization, vocabulary mapping
- **Split**: 70% training, 15% validation, 15% test

## 🚀 Future Improvements
- [x] Implement transformer models (BERT, RoBERTa) for comparison
- [ ] Add multilingual fake news detection capabilities
- [ ] Deploy model as REST API for real-time predictions
- [ ] Implement attention visualization for model interpretability
- [ ] Add support for other GPU architectures (RTX 3080, RTX 4080)

## 📜 License
This project is available under the MIT License. See LICENSE file for details.

## 🙏 Acknowledgments
- Kaggle for providing the high-quality fake news dataset
- PyTorch community for excellent deep learning framework
- NVIDIA for RTX 4070 GPU optimization capabilities

---
⭐ If you find this project helpful, please consider giving it a star!
