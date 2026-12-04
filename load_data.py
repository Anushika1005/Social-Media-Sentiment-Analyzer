import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(BASE_DIR / "insta_sentiment_data.csv")
#df = pd.read_csv("/Users/anushka8657gmail.com/Desktop/Social_media_analyser/insta_sentiment_data.csv")
print(df)
print("-------head-------------")
# print(df.head())
# print(df.info())
print(df.head())
print("----------Shape----------")
print(df.shape)
print("--------columns------------")
print(df.columns)
print("--------sentiments------------")
print(df['sentiment_label'].value_counts())
print("----------Null----------")
print(df.isnull().sum())
