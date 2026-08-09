# 📊 Fundamental of Data Science - Sentiment Analysis & Recommendation System

A comprehensive data science project demonstrating the complete workflow from **Exploratory Data Analysis (EDA)** to **Advanced Machine Learning Models** using the Amazon Fine Food Reviews dataset. This project includes sentiment analysis with multiple NLP approaches and a content-based food recommendation system.

## 🌟 Project Overview

This repository showcases core data science concepts including:

- **Data Cleaning & Exploration**: Descriptive analysis and EDA
- **Text Analysis**: WordCloud visualization and text preprocessing
- **Sentiment Analysis**: Multiple approaches (VADER, BERT, RoBERTa)
- **Recommendation Engine**: Content-based filtering with TF-IDF and cosine similarity
- **Interactive Dashboard**: Streamlit-based web interface for exploration
- **Synthetic Data Generation**: CTGAN for augmenting datasets

## 📚 Technical Stack

### **Languages & Core Libraries**
- **Python 3.7+** - Primary language
- **Pandas & NumPy** - Data manipulation and analysis
- **Scikit-learn** - Machine learning and vectorization (TF-IDF, cosine similarity)

### **NLP & Sentiment Analysis**
- **VADER (Valence Aware Dictionary and sEntiment Reasoner)** - Rule-based sentiment analysis
- **BERT** (DistilBERT fine-tuned on SST-2) - Bidirectional transformer model
- **RoBERTa** (Twitter-RoBERTa) - Robustly optimized BERT trained on social media
- **Transformers (HuggingFace)** - Pre-trained models and tokenization
- **NLTK** - Natural Language Toolkit for text processing
- **WordCloud** - Text visualization

### **Visualization & Web Framework**
- **Streamlit ≥1.28.0** - Interactive web interface
- **Plotly ≥5.0.0** - Advanced visualizations (gauges, histograms, scatter plots)
- **Matplotlib & Seaborn** - Static visualizations for notebooks

### **Deep Learning**
- **PyTorch ≥1.12.0** - Deep learning framework
- **TensorFlow ≥2.15.0** - Neural network model training (for CNN experiments)

### **Data Augmentation**
- **CTGAN** - Conditional Tabular GAN for synthetic data generation

## 📁 Repository Structure

```
FundamentalOfDataScience/
├── README.md                                    # This file
├── requirements.txt                             # Python dependencies
│
├── 📓 Core Analysis Notebooks (Phase 1-4)
├── File 1 Descriptive and EDA.ipynb            # Data loading, cleaning, descriptive stats
├── File 2 Perform wordcloud.ipynb              # Text visualization and topic analysis
├── File 3 VADERS approach.ipynb                # Rule-based sentiment analysis
│
├── 🤖 Advanced NLP Models (Phase 5)
├── BERT analysis.ipynb                         # BERT sentiment classification
├── RobertaPretainedModel.ipynb                 # RoBERTa model implementation
├── Sentiment_Model_Comparison.ipynb            # Comparison of VADER, BERT, RoBERTa
│
├── 🔧 Data Generation
├── CTGAN_Synthetic_Data_Generation.ipynb       # Synthetic data creation
├── CTGAN_Output.ipynb                          # Generated data analysis
│
├── 💼 Recommendation System
├── food_recommendation_system.py               # Core recommendation engine (TF-IDF + cosine similarity)
├── demo_recommendation.py                      # Command-line demo
├── streamlit_app.py                            # Interactive web application
│
├── 🎨 CNN Experiments
├── CNN/                                         # Convolutional Neural Network experiments
│   └── requirements.txt                        # CNN-specific dependencies
│
├── 📊 Presentations & Documentation
├── Sentiment Analysis.pptx                     # Presentation slides
├── Sentiment-Analysis_FDS_PT1.pptx             # Extended presentation (Part 1)
├── Sentiment_PPT.ipynb                         # Interactive presentation notebook
├── Presentation_Roadmap.txt                    # Detailed slide-by-slide breakdown
├── Presentation_Roadmap_old.txt                # Legacy roadmap
│
└── 🛠️ Utility Scripts
    ├── fix_notebook.py                         # Notebook repair utility
    └── .gitignore                              # Git ignore rules
```

## 🚀 Quick Start

### Prerequisites
- Python 3.7 or higher
- Amazon Fine Food Reviews dataset (`Reviews.csv`)

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/Aayush14Shah/FundamentalOfDataScience.git
cd FundamentalOfDataScience

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Dataset

Download the [Amazon Fine Food Reviews dataset](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) and place `Reviews.csv` in the repository root.

**Dataset columns required:**
- `ProductId` - Unique product identifier
- `UserId` - User identifier
- `Score` - Rating (1-5 stars)
- `Summary` - Review title
- `Text` - Full review text
- `HelpfulnessNumerator/Denominator` - Review helpfulness score

### 3. Run Analysis Notebooks (Sequential)

Follow the phases in order for best understanding:

**Phase 1-2: Data Exploration**
```bash
jupyter notebook "File 1 Descriptive and EDA.ipynb"
```

**Phase 3: Text Visualization**
```bash
jupyter notebook "File 2 Perform wordcloud.ipynb"
```

**Phase 4: VADER Sentiment Analysis**
```bash
jupyter notebook "File 3 VADERS approach.ipynb"
```

**Phase 5: Advanced Models**
```bash
jupyter notebook BERT\ analysis.ipynb
jupyter notebook RobertaPretainedModel.ipynb
jupyter notebook Sentiment_Model_Comparison.ipynb
```

### 4. Run Demo Script

```bash
python demo_recommendation.py
```

This will demonstrate the recommendation system with example outputs.

### 5. Launch Interactive Dashboard

```bash
streamlit run streamlit_app.py
```

The application will open at `http://localhost:8501`

## 📊 Project Phases

### **Phase 1: Descriptive Analysis & EDA** 📈
- Load and inspect dataset (568,454 Amazon reviews)
- Perform deduplication and handle missing values
- Generate descriptive statistics
- Create distribution visualizations

### **Phase 2: Visual EDA**
- Rating distribution analysis
- Correlation analysis (helpfulness vs. score)
- Outlier detection (IQR method, boxplots)
- Statistical insights

### **Phase 3: Topic Modeling** ☁️
- Generate WordCloud from review summaries
- Identify prominent food-related keywords
- Visualize topic frequency
- Analyze customer language patterns

### **Phase 4: Baseline Sentiment Analysis** 🎯
- Implement VADER (Valence Aware Dictionary and sEntiment Reasoner)
- Compare sentiment scores with star ratings
- Analyze performance on various review types
- Test on sarcastic and mixed reviews

### **Phase 5: Advanced NLP Models** 🤖
- **BERT Analysis**: Bidirectional transformer-based classification
- **RoBERTa**: Twitter-trained model for informal language
- **Model Comparison**: VADER vs. BERT vs. RoBERTa
- **Accuracy & Trade-offs**: Speed vs. accuracy analysis
- **Insights**: Context understanding and nuance detection

## 🍕 Food Recommendation System

### Features
- **Content-Based Filtering**: TF-IDF vectorization + cosine similarity
- **Positive Review Focus**: Uses only reviews with score ≥ 4
- **Three Recommendation Types**:
  1. 🏆 Top-Rated Products
  2. 🔍 Keyword-Based Search
  3. 🔗 Similar Product Recommendations

### Architecture

```
Input (Reviews.csv)
    ↓
Data Loading & Cleaning
    ↓
Create Product Profiles (group by ProductId)
    ↓
TF-IDF Vectorization (extract features)
    ↓
Build Similarity Matrix (cosine similarity)
    ↓
Generate Recommendations (top-N products)
    ↓
Interactive Streamlit Dashboard
```

### Python API Usage

```python
from food_recommendation_system import FoodRecommendationSystem

# Initialize
recommender = FoodRecommendationSystem("Reviews.csv")
recommender.initialize_system(sample_size=5000)

# Get top-rated products
top_products = recommender.get_recommendations(top_n=5)

# Search by keywords
results = recommender.get_recommendations(
    user_query="chocolate cookies organic", 
    top_n=5
)

# Find similar products
similar = recommender.get_recommendations(
    product_id="B001E4KFG0", 
    top_n=5
)

# Get product details
details = recommender.get_product_details("B001E4KFG0")
```

### Web Interface

The Streamlit app provides:

- **Dashboard** with dataset statistics
- **Three recommendation modes** (selectable via sidebar)
- **Rating distribution chart** and metrics
- **Interactive product cards** with scores and similarity
- **Search suggestions** (popular keywords)
- **Real-time gauge visualizations** for product ratings

## ⚙️ Configuration

### TF-IDF Parameters
Edit `food_recommendation_system.py`:

```python
self.tfidf_vectorizer = TfidfVectorizer(
    max_features=5000,      # Maximum number of features
    stop_words='english',   # Remove common English words
    ngram_range=(1, 2),     # Use 1-2 word combinations
    min_df=2                # Minimum document frequency
)
```

### Sample Size
```python
# Smaller sample for testing
recommender.initialize_system(sample_size=1000)

# Larger sample for better recommendations
recommender.initialize_system(sample_size=10000)
```

## 🔍 Key Algorithms & Concepts

### TF-IDF (Term Frequency-Inverse Document Frequency)
- **TF** = (word frequency in doc) / (total words in doc)
- **IDF** = log(total docs / docs containing word)
- **TF-IDF** = TF × IDF (measures word importance)

### Cosine Similarity
- Measures angle between vectors in feature space
- Range: -1 to 1 (typically 0 to 1 for positive values)
- Formula: `cos(θ) = (A·B) / (|A| × |B|)`
- Higher similarity = more related documents

### Sentiment Analysis Models
| Model | Type | Speed | Accuracy | Best For |
|-------|------|-------|----------|----------|
| **VADER** | Rule-based | ⚡⚡⚡ Fast | ~85% | Quick analysis, explicit sentiment |
| **BERT** | Deep Learning | ⚡ Slow | ~90% | Context understanding |
| **RoBERTa** | Deep Learning | ⚡ Slow | ~92% | Informal text, social media |

## 📊 Visualizations Included

- Rating distribution histograms
- Wordcloud of review summaries
- VADER sentiment score distributions
- BERT/RoBERTa probability curves
- Model comparison plots
- Interactive gauge charts (Streamlit)
- Correlation heatmaps

## 🔧 Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| `FileNotFoundError: Reviews.csv` | Ensure `Reviews.csv` is in repository root |
| `MemoryError` | Reduce `sample_size` parameter (start with 1000) |
| `Slow performance` | Increase `min_df` in TF-IDF or reduce dataset size |
| `No recommendations found` | Check if dataset has products with Score ≥ 4 |
| `Module not found` | Run `pip install -r requirements.txt` again |

### Performance Tips

- Start with `sample_size=1000-3000` for testing
- Gradually increase based on available memory
- For notebooks, run Phase 1 first to understand data
- Use VADER for quick sentiment checks, BERT/RoBERTa for accuracy

## 📈 Future Enhancements

- **Collaborative Filtering**: User-based recommendations
- **Hybrid Approach**: Combine content and collaborative filtering
- **Real-time Updates**: Support new reviews and products
- **Advanced NLP**: GPT-based embeddings for better similarity
- **User Profiles**: Personalized recommendations per user
- **Aspect-Based Sentiment**: Rate taste, packaging, delivery separately
- **A/B Testing**: Compare recommendation algorithms
- **API Deployment**: REST API for production use

## 📚 Learning Outcomes

By working through this project, you'll learn:

✅ Data loading, cleaning, and preprocessing workflows
✅ Exploratory Data Analysis (EDA) techniques
✅ Text preprocessing and vectorization (TF-IDF)
✅ Rule-based sentiment analysis (VADER)
✅ Transformer models (BERT, RoBERTa) from HuggingFace
✅ Content-based recommendation systems
✅ Similarity metrics and distance calculations
✅ Interactive visualization with Streamlit
✅ Jupyter notebooks best practices
✅ Handling large datasets efficiently

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Make your changes and test thoroughly
4. Commit with clear messages (`git commit -m "Add feature: ..."`)
5. Push to your branch (`git push origin feature/improvement`)
6. Open a Pull Request

## 📄 License

This project is open source and available under the MIT License. See LICENSE file for details.

## 📖 Resources & References

- [Amazon Fine Food Reviews Dataset](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)
- [Scikit-learn TF-IDF Documentation](https://scikit-learn.org/stable/modules/feature_extraction.html#tfidf-term-weighting)
- [VADER Sentiment Analysis](https://github.com/cjhutto/vaderSentiment)
- [HuggingFace Transformers](https://huggingface.co/transformers/)
- [BERT Paper](https://arxiv.org/abs/1810.04805)
- [RoBERTa Paper](https://arxiv.org/abs/1907.11692)
- [Streamlit Documentation](https://docs.streamlit.io/)

## 🙏 Acknowledgments

- Amazon Fine Food Reviews Dataset contributors
- Scikit-learn team for ML tools
- HuggingFace for pre-trained models
- Streamlit for the web framework
- Plotly for interactive visualizations
- NLTK and VADER teams for NLP tools

---

## 📞 Project Information

- **Course**: Fundamental of Data Science
- **Repository**: Aayush14Shah/FundamentalOfDataScience
- **Language**: Python 3.7+
- **Status**: Active Development
- **Last Updated**: 2026-04-21

**Happy Learning! 📚✨** | *Explore data. Understand patterns. Build solutions.* 🎯
