# import os

# print("Current folder:", os.getcwd())
# print("Files:", os.listdir())
import re
import emoji
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import BernoulliNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from train_model import clean_data , vectorizer, best_model

while True:
    user_comment = input("enter your comment:")

    clean_text = clean_data(user_comment)
    print("Cleaned text:", clean_text)
    tfidf_text = vectorizer.transform([clean_text])

    prediction = best_model.predict(tfidf_text)


    if prediction == 1:
        print("Positve")
    elif prediction == 0:
        print("Negative")
    else:
        print("Neutral")
