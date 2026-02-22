# 🍕 Food Recommendation System

A simple and effective food recommendation system built using Amazon Fine Food Reviews dataset with sentiment analysis integration.

## 🌟 Features

- **Content-Based Filtering**: Recommends products based on review text similarity
- **Sentiment Analysis Integration**: Uses positive reviews (Score ≥ 4) for better recommendations
- **Multiple Recommendation Types**:
  - Top-rated products
  - Keyword-based search
  - Similar product recommendations
- **Interactive Web Interface**: Built with Streamlit
- **Fast Processing**: Uses TF-IDF vectorization and cosine similarity

## 📋 Requirements

- Python 3.7+
- Reviews.csv (Amazon Fine Food Reviews dataset)
- Required packages (see requirements.txt)

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Dataset

Make sure your `Reviews.csv` file is in the same directory. The dataset should have columns:
- `ProductId`: Unique product identifier
- `UserId`: User identifier  
- `Score`: Rating (1-5)
- `Summary`: Review summary
- `Text`: Full review text

### 3. Run Demo Script

```bash
python demo_recommendation.py
```

### 4. Launch Web App

```bash
streamlit run streamlit_app.py
```

The web app will open in your browser at `http://localhost:8501`

## 🎯 How It Works

### 1. Data Processing
- Loads Amazon food reviews dataset
- Filters positive reviews (Score ≥ 4) for recommendations
- Combines review summary and text for better content analysis
- Groups reviews by product to create product profiles

### 2. Feature Extraction
- Uses TF-IDF (Term Frequency-Inverse Document Frequency) vectorization
- Extracts important keywords and phrases from reviews
- Creates numerical representations of product descriptions

### 3. Similarity Calculation
- Computes cosine similarity between products
- Builds similarity matrix for fast recommendations
- Supports both product-to-product and query-to-product matching

### 4. Recommendation Generation
- **Top-Rated**: Returns highest-scoring products
- **Search**: Finds products matching user keywords
- **Similar**: Recommends products similar to a given product

## 🖥️ Web Interface Features

### Dashboard
- Dataset statistics and metrics
- Score distribution visualization
- Interactive recommendation controls

### Recommendation Types
1. **🏆 Top-Rated Products**: Best products by average rating
2. **🔍 Search by Keywords**: Find products matching your interests
3. **🔗 Similar Products**: Discover products similar to ones you like

### Visualizations
- Rating gauge charts for each product
- Score distribution histograms
- Interactive product cards with detailed information

## 📊 Example Usage

### Python API

```python
from food_recommendation_system import FoodRecommendationSystem

# Initialize system
recommender = FoodRecommendationSystem("Reviews.csv")
recommender.initialize_system(sample_size=5000)

# Get top-rated products
top_products = recommender.get_recommendations(top_n=5)

# Search by keywords
chocolate_products = recommender.get_recommendations(
    user_query="chocolate cookies", 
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
1. Open the Streamlit app
2. Choose recommendation type from sidebar
3. Enter search terms or select products
4. View recommendations with scores and similarity metrics

## ⚙️ Configuration

### Sample Size
Adjust the sample size for faster processing:

```python
# Smaller sample for testing
recommender.initialize_system(sample_size=1000)

# Larger sample for better recommendations
recommender.initialize_system(sample_size=10000)
```

### TF-IDF Parameters
Modify in `food_recommendation_system.py`:

```python
self.tfidf_vectorizer = TfidfVectorizer(
    max_features=5000,      # Maximum number of features
    stop_words='english',   # Remove common English words
    ngram_range=(1, 2),     # Use 1-2 word combinations
    min_df=2               # Minimum document frequency
)
```

## 🔧 Troubleshooting

### Common Issues

1. **File Not Found**: Ensure `Reviews.csv` is in the correct directory
2. **Memory Error**: Reduce sample_size parameter
3. **Slow Performance**: Use smaller dataset or increase min_df in TF-IDF
4. **No Recommendations**: Check if dataset has products with Score ≥ 4

### Performance Tips

- Use sample_size=1000-5000 for testing
- Increase sample_size gradually based on your system's memory
- Filter products with minimum review count for better quality

## 📈 Future Enhancements

- **Collaborative Filtering**: Add user-based recommendations
- **Hybrid Approach**: Combine content and collaborative filtering
- **Real-time Updates**: Support for new reviews and products
- **Advanced NLP**: Use BERT/RoBERTa embeddings for better similarity
- **User Profiles**: Personalized recommendations based on user history
- **A/B Testing**: Compare different recommendation algorithms

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Amazon Fine Food Reviews Dataset
- Scikit-learn for machine learning tools
- Streamlit for the web interface
- Plotly for interactive visualizations

---

**Happy Food Discovery! 🍕🎉**