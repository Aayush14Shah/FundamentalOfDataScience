"""
Simple demo script to test the food recommendation system
"""

from food_recommendation_system import FoodRecommendationSystem
import pandas as pd

def main():
    print("🍕 Food Recommendation System Demo")
    print("=" * 50)
    
    # Initialize the system
    recommender = FoodRecommendationSystem("Reviews.csv")
    
    print("Initializing recommendation system...")
    if not recommender.initialize_system(sample_size=3000):  # Smaller sample for demo
        print("❌ Failed to initialize system. Make sure Reviews.csv exists.")
        return
    
    print("\n✅ System initialized successfully!")
    print(f"📊 Loaded {len(recommender.df)} reviews")
    print(f"🏪 Found {len(recommender.product_features)} products with good reviews")
    
    # Demo 1: Top-rated products
    print("\n" + "="*50)
    print("🏆 TOP-RATED FOOD PRODUCTS")
    print("="*50)
    
    top_products = recommender.get_recommendations(top_n=5)
    for i, product in enumerate(top_products, 1):
        print(f"\n{i}. Product ID: {product['ProductId']}")
        print(f"   📝 Summary: {product['Summary'][:80]}...")
        print(f"   ⭐ Average Score: {product['AvgScore']}/5.0")
        print(f"   📊 Reviews: {product['ReviewCount']}")
    
    # Demo 2: Search by keywords
    print("\n" + "="*50)
    print("🔍 SEARCH RECOMMENDATIONS")
    print("="*50)
    
    search_queries = ["chocolate", "coffee", "organic", "cookies"]
    
    for query in search_queries:
        print(f"\n🔍 Searching for '{query}':")
        results = recommender.get_recommendations(user_query=query, top_n=3)
        
        for i, product in enumerate(results, 1):
            print(f"  {i}. {product['ProductId']} - Score: {product['AvgScore']} - Similarity: {product['Similarity']}")
            print(f"     {product['Summary'][:60]}...")
    
    # Demo 3: Similar products
    print("\n" + "="*50)
    print("🔗 SIMILAR PRODUCTS")
    print("="*50)
    
    if len(recommender.product_features) > 0:
        # Get a random product for demo
        sample_product = recommender.product_features.sample(1).iloc[0]
        product_id = sample_product['ProductId']
        
        print(f"\n🎯 Finding products similar to: {product_id}")
        print(f"📝 Original product summary: {sample_product['sample_summary'][:80]}...")
        
        similar_products = recommender.get_recommendations(product_id=product_id, top_n=3)
        
        for i, product in enumerate(similar_products, 1):
            print(f"\n  {i}. Product ID: {product['ProductId']}")
            print(f"     📝 Summary: {product['Summary'][:60]}...")
            print(f"     🎯 Similarity: {product['Similarity']}")
            print(f"     ⭐ Score: {product['AvgScore']}/5.0")
    
    # Demo 4: Product details
    print("\n" + "="*50)
    print("📋 PRODUCT DETAILS EXAMPLE")
    print("="*50)
    
    if len(recommender.product_features) > 0:
        sample_product_id = recommender.product_features.iloc[0]['ProductId']
        details = recommender.get_product_details(sample_product_id)
        
        if details:
            print(f"\n📦 Product ID: {details['ProductId']}")
            print(f"📊 Total Reviews: {details['TotalReviews']}")
            print(f"⭐ Average Score: {details['AvgScore']}/5.0")
            print(f"📈 Score Distribution: {details['ScoreDistribution']}")
            
            print("\n📝 Sample Reviews:")
            for i, review in enumerate(details['SampleReviews'][:2], 1):
                print(f"  {i}. Score: {review['Score']}/5")
                print(f"     Summary: {review['Summary'][:50]}...")
                print(f"     Review: {review['Text'][:80]}...")
    
    print("\n" + "="*50)
    print("✅ Demo completed successfully!")
    print("💡 To run the web app, use: streamlit run streamlit_app.py")
    print("="*50)

if __name__ == "__main__":
    main()