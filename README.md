# FDS
Subject:- Fundamental of Data Science
nltk.download('vader_lexicon')

Amazon Fine Food Reviews – VADER Sentiment Analysis

This project performs sentiment analysis on the Amazon Fine Food Reviews dataset using the VADER (Valence Aware Dictionary and sEntiment Reasoner) model from NLTK. The analysis is conducted on the first 100,000 reviews and visualized using Seaborn.

Dataset
Source: Kaggle – Amazon Fine Food Reviews
Link: https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews

Columns used:
Id – Review ID
Text – Review content
Score – Star rating (1–5)

Features Implemented:
Sentiment analysis using VADER
Text preprocessing and cleaning
Sentiment scoring using VADER (neg, neu, pos, compound)
Efficient batch processing using Pandas .apply()
Aggregation of sentiment scores by star rating
Visualization using Seaborn bar plots