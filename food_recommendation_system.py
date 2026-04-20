import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

class FoodRecommendationSystem:
    def __init__(self, csv_path="Reviews.csv"):
        """
        Initialize the recommendation system with the reviews dataset
        """
        self.csv_path = csv_path
        self.df = None
        self.product_features = None
        self.tfidf_vectorizer = None
        self.similarity_matrix = None
        
    def load_and_preprocess_data(self, sample_size=10000):
        """
        Load and preprocess the reviews data
        """
        try:
            print("Loading dataset...")
            # Load the dataset
            self.df = pd.read_csv(self.csv_path)
            
            # Take a sample for faster processing (you can increase this)
            if len(self.df) > sample_size:
                self.df = self.df.sample(n=sample_size, random_state=42)
            
            print(f"Dataset loaded with {len(self.df)} reviews")
            
            # Basic preprocessing
            self.df = self.df.dropna(subset=['Text', 'Summary', 'Score'])
            
            # Create combined text for better recommendations
            self.df['combined_text'] = self.df['Summary'].fillna('') + ' ' + self.df['Text'].fillna('')
            
            # Filter for positive reviews (Score >= 4) for recommendations
            self.df_positive = self.df[self.df['Score'] >= 4].copy()
            
            print(f"Positive reviews for recommendations: {len(self.df_positive)}")
            
            return True
            
        except Exception as e:
            print(f"Error loading data: {e}")
            return False
    
    def create_product_profiles(self):
        """
        Create product profiles based on positive reviews
        """
        try:
            # Group by ProductId and aggregate reviews
            product_profiles = self.df_positive.groupby('ProductId').agg({
                'combined_text': ' '.join,
                'Score': 'mean',
                'Summary': lambda x: x.iloc[0] if len(x) > 0 else 'No summary',
                'UserId': 'count'  # Number of reviews
            }).reset_index()
            
            # Rename columns for clarity
            product_profiles.columns = ['ProductId', 'all_reviews_text', 'avg_score', 'sample_summary', 'review_count']
            
            # Filter products with at least 2 reviews
            product_profiles = product_profiles[product_profiles['review_count'] >= 2]
            
            self.product_features = product_profiles
            print(f"Created profiles for {len(self.product_features)} products")
            
            return True
            
        except Exception as e:
            print(f"Error creating product profiles: {e}")
            return False
    
    def build_similarity_matrix(self):
        """
        Build similarity matrix using TF-IDF and cosine similarity
        """
        try:
            # Create TF-IDF vectors
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=5000,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=2
            )
            
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.product_features['all_reviews_text'])
            
            # Calculate cosine similarity
            self.similarity_matrix = cosine_similarity(tfidf_matrix)
            
            print("Similarity matrix created successfully")
            return True
            
        except Exception as e:
            print(f"Error building similarity matrix: {e}")
            return False
    
    def get_recommendations(self, product_id=None, user_query=None, top_n=5):
        """
        Get food recommendations based on product ID or user query
        """
        try:
            if product_id:
                return self._recommend_by_product(product_id, top_n)
            elif user_query:
                return self._recommend_by_query(user_query, top_n)
            else:
                return self._get_top_rated_products(top_n)
                
        except Exception as e:
            print(f"Error getting recommendations: {e}")
            return []
    
    def _recommend_by_product(self, product_id, top_n):
        """
        Recommend products similar to a given product
        """
        if product_id not in self.product_features['ProductId'].values:
            return self._get_top_rated_products(top_n)
        
        # Find the index of the product
        product_idx = self.product_features[self.product_features['ProductId'] == product_id].index[0]
        
        # Get similarity scores
        sim_scores = list(enumerate(self.similarity_matrix[product_idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get top similar products (excluding the input product)
        similar_indices = [i[0] for i in sim_scores[1:top_n+1]]
        
        recommendations = []
        for idx in similar_indices:
            product = self.product_features.iloc[idx]
            recommendations.append({
                'ProductId': product['ProductId'],
                'Summary': product['sample_summary'],
                'AvgScore': round(product['avg_score'], 2),
                'ReviewCount': product['review_count'],
                'Similarity': round(sim_scores[idx+1][1], 3)
            })
        
        return recommendations
    
    def _recommend_by_query(self, user_query, top_n):
        """
        Recommend products based on user text query
        """
        # Transform user query using the same TF-IDF vectorizer
        query_vector = self.tfidf_vectorizer.transform([user_query])
        
        # Calculate similarity with all products
        query_similarities = cosine_similarity(query_vector, 
                                             self.tfidf_vectorizer.transform(self.product_features['all_reviews_text']))
        
        # Get top similar products
        sim_scores = list(enumerate(query_similarities[0]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        recommendations = []
        for i, (idx, score) in enumerate(sim_scores[:top_n]):
            product = self.product_features.iloc[idx]
            recommendations.append({
                'ProductId': product['ProductId'],
                'Summary': product['sample_summary'],
                'AvgScore': round(product['avg_score'], 2),
                'ReviewCount': product['review_count'],
                'Similarity': round(score, 3)
            })
        
        return recommendations
    
    def _get_top_rated_products(self, top_n):
        """
        Get top-rated products as fallback recommendations
        """
        top_products = self.product_features.nlargest(top_n, 'avg_score')
        
        recommendations = []
        for _, product in top_products.iterrows():
            recommendations.append({
                'ProductId': product['ProductId'],
                'Summary': product['sample_summary'],
                'AvgScore': round(product['avg_score'], 2),
                'ReviewCount': product['review_count'],
                'Similarity': 'N/A (Top Rated)'
            })
        
        return recommendations
    
    def get_product_details(self, product_id):
        """
        Get detailed information about a specific product
        """
        product_reviews = self.df[self.df['ProductId'] == product_id]
        
        if len(product_reviews) == 0:
            return None
        
        details = {
            'ProductId': product_id,
            'TotalReviews': len(product_reviews),
            'AvgScore': round(product_reviews['Score'].mean(), 2),
            'ScoreDistribution': product_reviews['Score'].value_counts().to_dict(),
            'SampleReviews': product_reviews[['Summary', 'Text', 'Score']].head(3).to_dict('records')
        }
        
        return details
    
    def initialize_system(self, sample_size=10000):
        """
        Initialize the complete recommendation system
        """
        print("Initializing Food Recommendation System...")
        
        if not self.load_and_preprocess_data(sample_size):
            return False
        
        if not self.create_product_profiles():
            return False
        
        if not self.build_similarity_matrix():
            return False
        
        print("✅ Recommendation system initialized successfully!")
        return True

# Example usage
if __name__ == "__main__":
    # Initialize the system
    recommender = FoodRecommendationSystem("Reviews.csv")
    
    if recommender.initialize_system(sample_size=5000):  # Using smaller sample for demo
        
        # Example 1: Get top-rated products
        print("\n🏆 Top-Rated Food Products:")
        top_products = recommender.get_recommendations(top_n=5)
        for i, product in enumerate(top_products, 1):
            print(f"{i}. Product ID: {product['ProductId']}")
            print(f"   Summary: {product['Summary'][:100]}...")
            print(f"   Avg Score: {product['AvgScore']} ({product['ReviewCount']} reviews)")
            print()
        
        # Example 2: Search by query
        print("\n🔍 Recommendations for 'chocolate cookies':")
        query_recs = recommender.get_recommendations(user_query="chocolate cookies", top_n=3)
        for i, product in enumerate(query_recs, 1):
            print(f"{i}. Product ID: {product['ProductId']}")
            print(f"   Summary: {product['Summary'][:100]}...")
            print(f"   Similarity: {product['Similarity']}")
            print()
        
        # Example 3: Similar products
        if len(recommender.product_features) > 0:
            sample_product_id = recommender.product_features.iloc[0]['ProductId']
            print(f"\n🔗 Products similar to {sample_product_id}:")
            similar_recs = recommender.get_recommendations(product_id=sample_product_id, top_n=3)
            for i, product in enumerate(similar_recs, 1):
                print(f"{i}. Product ID: {product['ProductId']}")
                print(f"   Summary: {product['Summary'][:100]}...")
                print(f"   Similarity: {product['Similarity']}")
                print()

"""
Term Frequency (TF)
Formula:- No. of repetition of a words in a sentence / Total number of words in a sentence
"""

"""
Inverse Document Frequency (IDF)
Formula:- log(Total number of sentences / No. of sentences containing words)
"""

"""
Cosine similarity(ranges between -1 to 1) and cosine distance
Suppose there are 2 points:- p1 & p2
-> If the distance between the 2 points increases the similarity descreases
-> If the distance between the 2 points decreases the similarity increases

cosineDistance = 1 - cosineSimilarity
-> Cosine-similarity can be represented as ---> cos-sim = cos theta(angle between p1 & p2)

"""