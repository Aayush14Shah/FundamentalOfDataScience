import streamlit as st
import pandas as pd
import numpy as np
if not hasattr(np, 'unicode_'):
    np.unicode_ = np.str_
import plotly.express as px
import plotly.graph_objects as go
from food_recommendation_system import FoodRecommendationSystem
import time

# Page configuration
st.set_page_config(
    page_title="🍕 Food Recommendation System",
    page_icon="🍕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced Custom CSS
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    
    /* Global Styles */
    .main {
        font-family: 'Poppins', sans-serif;
    }
    
    .main-header {
        font-size: 3.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    .subtitle {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 3rem;
        font-weight: 300;
    }
    
    .recommendation-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        border: 1px solid #e0e6ed;
        margin: 1.5rem 0;
        box-shadow: 0 8px 32px rgba(31, 38, 135, 0.15);
        backdrop-filter: blur(4px);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .recommendation-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 40px rgba(31, 38, 135, 0.25);
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: scale(1.05);
    }
    
    .metric-card h3 {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .metric-card p {
        font-size: 1rem;
        margin: 0.5rem 0 0 0;
        opacity: 0.9;
    }
    
    .product-title {
        color: #2c3e50;
        font-weight: 600;
        font-size: 1.3rem;
        margin-bottom: 0.5rem;
    }
    
    .product-summary {
        color: #34495e;
        font-size: 1rem;
        line-height: 1.6;
        margin-bottom: 1rem;
    }
    
    .product-stats {
        display: flex;
        gap: 1rem;
        flex-wrap: wrap;
        margin-top: 1rem;
    }
    
    .stat-badge {
        background: linear-gradient(135deg, #ff9a9e 0%, #fecfef 100%);
        color: #2c3e50;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.9rem;
        font-weight: 500;
        box-shadow: 0 2px 8px rgba(255, 154, 158, 0.3);
    }
    
    /* Sidebar Styling */
    .css-1d391kg {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Button Styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    /* Section Headers */
    .section-header {
        color: #2c3e50;
        font-weight: 600;
        font-size: 1.8rem;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #667eea;
    }
    
    /* Footer */
    .footer {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin-top: 3rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_recommendation_system():
    """Load and initialize the recommendation system (cached)"""
    recommender = FoodRecommendationSystem(r"C:\Reviews.csv")
    
    # Try different sample sizes if the file is too large
    for sample_size in [5000, 3000, 1000]:
        try:
            if recommender.initialize_system(sample_size=sample_size):
                return recommender, sample_size
        except Exception as e:
            st.warning(f"Failed with sample size {sample_size}: {e}")
            continue
    
    return None, 0

def display_recommendations(recommendations, title):
    """Display recommendations in a nice format"""
    st.markdown(f'<h2 class="section-header">{title}</h2>', unsafe_allow_html=True)
    
    if not recommendations:
        st.warning("🔍 No recommendations found. Try different keywords or check your dataset.")
        return
    
    for i, rec in enumerate(recommendations, 1):
        with st.container():
            col1, col2 = st.columns([3, 1])
            
            with col1:
                st.markdown(f"""
                <div class="recommendation-card">
                    <div class="product-title">#{i} Product ID: {rec['ProductId']}</div>
                    <div class="product-summary">{rec['Summary'][:200]}...</div>
                    <div class="product-stats">
                        <span class="stat-badge">⭐ {rec['AvgScore']}/5.0</span>
                        <span class="stat-badge">📊 {rec['ReviewCount']} reviews</span>
                        {f'<span class="stat-badge">🎯 Similarity: {rec["Similarity"]}</span>' if rec['Similarity'] != 'N/A (Top Rated)' else '<span class="stat-badge">🏆 Top Rated</span>'}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                # Score gauge with unique key
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = rec['AvgScore'],
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Rating", 'font': {'size': 16, 'color': '#2c3e50'}},
                    gauge = {
                        'axis': {'range': [None, 5], 'tickcolor': '#2c3e50'},
                        'bar': {'color': "#667eea"},
                        'steps': [
                            {'range': [0, 2.5], 'color': "#ffebee"},
                            {'range': [2.5, 4], 'color': "#fff3e0"},
                            {'range': [4, 5], 'color': "#e8f5e8"}
                        ],
                        'threshold': {
                            'line': {'color': "#e74c3c", 'width': 4},
                            'thickness': 0.75,
                            'value': 4.5
                        }
                    }
                ))
                fig.update_layout(
                    height=200, 
                    margin=dict(l=20, r=20, t=40, b=20),
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)'
                )
                # Use unique key for each chart
                st.plotly_chart(fig, use_container_width=True, key=f"gauge_{rec['ProductId']}_{i}")

def main():
    # Header
    st.markdown('<h1 class="main-header">🍕 Food Recommendation System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Discover amazing food products based on Amazon reviews and advanced sentiment analysis!</p>', unsafe_allow_html=True)
    
    # Load the recommendation system
    with st.spinner("🔄 Loading recommendation system..."):
        recommender, sample_size = load_recommendation_system()
    
    if recommender is None:
        st.error("❌ Failed to load the recommendation system. Please check if Reviews.csv exists in the current directory.")
        st.info("💡 Make sure your Reviews.csv file is in the same folder as this app.")
        return
    
    st.success(f"✅ Recommendation system loaded successfully! (Using {sample_size:,} reviews)")
    
    # Sidebar
    st.sidebar.markdown("## 🎯 Recommendation Options")
    st.sidebar.markdown("---")
    
    recommendation_type = st.sidebar.selectbox(
        "Choose recommendation type:",
        ["🏆 Top-Rated Products", "🔍 Search by Keywords", "🔗 Similar Products"],
        help="Select how you want to discover food products"
    )
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col2:
        # Statistics
        st.markdown('<h3 class="section-header">📊 Dataset Statistics</h3>', unsafe_allow_html=True)
        
        total_products = len(recommender.product_features)
        avg_score = recommender.df['Score'].mean()
        total_reviews = len(recommender.df)
        
        st.markdown(f"""
        <div class="metric-card">
            <h3>{total_products:,}</h3>
            <p>Products Available</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class="metric-card">
            <h3>{avg_score:.2f}/5.0</h3>
            <p>Average Rating</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class="metric-card">
            <h3>{total_reviews:,}</h3>
            <p>Total Reviews</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Score distribution chart
        st.markdown('<h4 class="section-header">📈 Rating Distribution</h4>', unsafe_allow_html=True)
        score_counts = recommender.df['Score'].value_counts().sort_index()
        
        fig = px.bar(
            x=score_counts.index, 
            y=score_counts.values,
            labels={'x': 'Rating', 'y': 'Number of Reviews'},
            title="Distribution of Review Ratings",
            color=score_counts.values,
            color_continuous_scale='Viridis'
        )
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#2c3e50'),
            title_font_size=16,
            showlegend=False
        )
        fig.update_traces(marker_line_color='rgb(8,48,107)', marker_line_width=1.5)
        st.plotly_chart(fig, use_container_width=True, key="score_distribution_chart")
    
    with col1:
        if recommendation_type == "🏆 Top-Rated Products":
            st.markdown('<h3 class="section-header">🏆 Top-Rated Food Products</h3>', unsafe_allow_html=True)
            st.markdown("Discover the highest-rated food products based on customer reviews!")
            
            num_recommendations = st.slider("Number of recommendations:", 1, 10, 5, key="top_rated_slider")
            
            if st.button("🚀 Get Top-Rated Products", type="primary", key="top_rated_button"):
                with st.spinner("🔍 Finding top-rated products..."):
                    recommendations = recommender.get_recommendations(top_n=num_recommendations)
                    display_recommendations(recommendations, f"🏆 Top {num_recommendations} Rated Products")
        
        elif recommendation_type == "🔍 Search by Keywords":
            st.markdown('<h3 class="section-header">🔍 Search Food Products</h3>', unsafe_allow_html=True)
            st.markdown("Enter keywords to find products that match your taste preferences!")
            
            # Initialize session state for search query if not exists
            if 'current_search_query' not in st.session_state:
                st.session_state.current_search_query = ""
            
            # Suggestion chips
            st.markdown("**💡 Popular searches:**")
            col_a, col_b, col_c, col_d = st.columns(4)
            
            with col_a:
                if st.button("🍫 Chocolate", key="chocolate_chip"):
                    st.session_state.current_search_query = "chocolate"
            with col_b:
                if st.button("☕ Coffee", key="coffee_chip"):
                    st.session_state.current_search_query = "coffee"
            with col_c:
                if st.button("🌱 Organic", key="organic_chip"):
                    st.session_state.current_search_query = "organic"
            with col_d:
                if st.button("🍪 Cookies", key="cookies_chip"):
                    st.session_state.current_search_query = "cookies"
            
            # Text input with current search query as default value
            user_query = st.text_input(
                "Enter keywords:",
                value=st.session_state.current_search_query,
                placeholder="e.g., chocolate cookies, organic tea, spicy sauce, gluten free",
                help="Try terms like: chocolate, organic, cookies, coffee, tea, sauce, etc.",
                key="search_input"
            )
            
            # Update session state when user types
            if user_query != st.session_state.current_search_query:
                st.session_state.current_search_query = user_query
            
            num_recommendations = st.slider("Number of recommendations:", 1, 10, 5, key="search_slider")
            
            if st.button("🔍 Search Products", type="primary", key="search_button") and user_query:
                with st.spinner(f"🔍 Searching for '{user_query}'..."):
                    recommendations = recommender.get_recommendations(
                        user_query=user_query, 
                        top_n=num_recommendations
                    )
                    display_recommendations(recommendations, f"🔍 Search Results for '{user_query}'")
            
            elif st.button("🔍 Search Products", type="primary", key="search_button_empty") and not user_query:
                st.warning("⚠️ Please enter some keywords to search!")
        
        elif recommendation_type == "🔗 Similar Products":
            st.markdown('<h3 class="section-header">🔗 Find Similar Products</h3>', unsafe_allow_html=True)
            st.markdown("Select a product to discover similar food items you might enjoy!")
            
            # Let user select a product ID
            available_products = recommender.product_features['ProductId'].tolist()
            
            if available_products:
                selected_product = st.selectbox(
                    "Select a product to find similar items:",
                    options=available_products[:100],  # Show first 100 for performance
                    help="Choose a product to find similar food items",
                    key="product_selector"
                )
                
                num_recommendations = st.slider("Number of similar products:", 1, 10, 5, key="similar_slider")
                
                if st.button("🔗 Find Similar Products", type="primary", key="similar_button"):
                    with st.spinner("🔍 Finding similar products..."):
                        # Show details of selected product first
                        product_details = recommender.get_product_details(selected_product)
                        if product_details:
                            st.info(f"**🎯 Selected Product:** {selected_product} | **⭐ Score:** {product_details['AvgScore']}/5.0 | **📊 Reviews:** {product_details['TotalReviews']}")
                        
                        # Get similar products
                        recommendations = recommender.get_recommendations(
                            product_id=selected_product, 
                            top_n=num_recommendations
                        )
                        display_recommendations(recommendations, f"🔗 Products Similar to {selected_product}")
            else:
                st.warning("⚠️ No products available for similarity search.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div class="footer">
        <h3>🤖 Powered by Machine Learning & Sentiment Analysis</h3>
        <p>Built with ❤️ using Streamlit | 📊 Based on Amazon Fine Food Reviews Dataset</p>
        <p>🔬 Features: TF-IDF Vectorization • Cosine Similarity • Content-Based Filtering</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()