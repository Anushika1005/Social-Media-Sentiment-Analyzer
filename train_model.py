import re
import emoji
import nltk
nltk.download('stopwords')
from pathlib import Path
from nltk.corpus import stopwords
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import BernoulliNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = Path(__file__).resolve().parent


stop_words = set(stopwords.words('english'))

# if __name__ == "__main__":
    # training code here

df = pd.read_csv(BASE_DIR / "instagram_sentiment.csv")

#text = '/Users/anushka8657gmail.com/Desktop/Social_media_analyser/instagram_sentiment.csv'

def clean_data(text):
    text = str(text)
    text = text.lower()
    text = emoji.demojize(text)


    text = re.sub(r'http\S+|www\S+', '', text)

    text = re.sub(r'[^a-z\s]' , '' , text)

    text = re.sub(r'#', '' , text )

    text = re.sub(r'@\w+', '' , text )

    words = text.split()
    words = [ w for w in words if w not in stop_words]

    return ' '.join(words)

df['clean_comment'] = df['comment'].apply(clean_data)
print(df[['comment','clean_comment']].head(10))

#Convert words → numbers for labels

df['label'] = df['sentiment'].map({'Positive':1 , 'Negative':0 , 'Neutral':2 })
print(df['label'].isna().sum())
df = df.dropna(subset=['label'])
print(df)

# #test_train

X= df['clean_comment']
y = df['label']

X_train , X_test , y_train , y_test = train_test_split( X ,y , test_size=0.25 , random_state=42 )

print( "Training sample:" , len(X_train ))
print( "Testing samples:" , len(X_test))

# print(df.shape)
# print(len(df))
# print(X_train.head())
# print(len(X_train))
# print(X_train.sample(10))
# print(df[['Comments', 'clean_comment']].head(20))
# print(df.shape)

# print(df['sentiment'].value_counts())
# print(df['sentiment'].unique())
#______________________
# print("DF Shape:", df.shape)

# print("\nFirst 5 cleaned comments:")
# print(df['clean_comment'].head())

# print("\nUnique labels:")
# print(df['label'].value_counts())

# print("\nX_train size:")
# print(len(X_train))

#---TF-IDF-----------------------
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))

X_train_tfidf=vectorizer.fit_transform(X_train)
X_test_tfidf=vectorizer.transform(X_test)

print("shape:" , X_train_tfidf.shape)

#---MODEL-----------------------
# --- Model 1: Bernoulli Naive Bayes ---
bnb = BernoulliNB()
bnb.fit(X_train_tfidf , y_train )
bnb_pred = bnb.predict(X_test_tfidf)

print("----Bernoulli Naive Bayes-----")
print("Accuracy:", accuracy_score(y_test, bnb_pred))
print(classification_report(y_test, bnb_pred))

# --- Model 2: Support Vector Machine ---
svm = LinearSVC(max_iter=1000)
svm.fit(X_train_tfidf, y_train)
svm_pred = svm.predict(X_test_tfidf)

print("---SVM-----")
print("Accuracy:", accuracy_score(y_test, svm_pred))
print(classification_report(y_test, svm_pred))

# --- Model 3: Logistic Regression ---
logreg = LogisticRegression(max_iter=100)
logreg.fit(X_train_tfidf, y_train)
logreg_pred = logreg.predict(X_test_tfidf)

print("----Logistic Regression-----")
print("Accuracy:", accuracy_score(y_test, logreg_pred))
print(classification_report(y_test, logreg_pred))

#comparison 
results= {
    'Bernoulli NB': accuracy_score(y_test, bnb_pred),
    'SVM':          accuracy_score(y_test, svm_pred),
    'Logistic Reg': accuracy_score(y_test, logreg_pred)
}
print("\n Model Comparison:")
for model, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
    print(f"  {model}: {acc:.4f}")

# print(y_train.value_counts())
# print(y_test.value_counts())
#-------teasting----
# sample_comments = [
#     "Absolutely love this post! 😍 So beautiful!",
#     "This is the worst content I've ever seen 😤",
#     "meh, it's okay nothing special",
#     "omg can't stop watching this 🔥🔥🔥",
#     "@user this is so fake and cringe"
# ]

# clean_sample = [clean_data(c) for c in sample_comments]
# sample_tfidf=vectorizer.transform(clean_sample)

# print("\n prediction:")
# for comment , pred in zip(sample_comments , logreg.predict(sample_tfidf)):
#     if pred == 1:
#         label = "Positive"
#     elif pred == 0:
#         label = "Negative"
#     else:
#         label = "Neutral"
#     print(f"  {label} → {comment}")

# print(pred)

best_model = logreg

print("Total rows in dataset:", len(df))
print(df['clean_comment'].duplicated().sum(), "duplicate comments exist")
print(df[['comment', 'clean_comment', 'label']].head(10))
print(df['label'].value_counts())
