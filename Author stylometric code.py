import pandas as pd
import numpy as np
import re
import string
import nltk
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Bidirectional, LSTM, Dense, Dropout
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()


df = pd.read_csv('email_data.csv')  # Format: 'Category', 'Message'
print("Initial Shape:", df.shape)


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", '', text, flags=re.MULTILINE)  # remove links
    text = re.sub(r'\@w+|\#','', text) 
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)  # remove punctuation
    text = re.sub(r'\d+', '', text)  
    text = ' '.join([stemmer.stem(w) for w in text.split() if w not in stop_words])  # remove stopwords
    return text

df['Clean_Message'] = df['Message'].apply(clean_text)


le = LabelEncoder()
df['Label'] = le.fit_transform(df['Category'])  # ham=0, spam=1


tokenizer = Tokenizer(num_words=5000, oov_token="<OOV>")
tokenizer.fit_on_texts(df['Clean_Message'])
sequences = tokenizer.texts_to_sequences(df['Clean_Message'])
padded = pad_sequences(sequences, maxlen=100, padding='post', truncating='post')


X = padded
y = df['Label']


X_df = pd.DataFrame(X)
selector = SelectKBest(score_func=chi2, k=100)
X_selected = selector.fit_transform(X_df, y)


X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.25, random_state=42)
print(f"Data Split: Total={len(X)}, Train={len(X_train)}, Test={len(X_test)}")


model = Sequential([
    Embedding(input_dim=5000, output_dim=64, input_length=100),
    SimpleRNN(32, return_sequences=True),
    Bidirectional(LSTM(32)),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()


history = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=5, batch_size=32)


y_pred_probs = model.predict(X_test).ravel()
y_pred = (y_pred_probs > 0.5).astype(int)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


fpr, tpr, thresholds = roc_curve(y_test, y_pred_probs)
roc_auc = roc_auc_score(y_test, y_pred_probs)
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(True)
plt.show()


def add_typo_noise(text):
    if len(text) < 4:
        return text
    return text.replace('e', '3').replace('a', '@')

df_noise = df.copy()
df_noise['Noisy_Message'] = df_noise['Clean_Message'].apply(add_typo_noise)


noisy_seq = tokenizer.texts_to_sequences(df_noise['Noisy_Message'])
noisy_pad = pad_sequences(noisy_seq, maxlen=100, padding='post', truncating='post')
noisy_sel = selector.transform(pd.DataFrame(noisy_pad))


noisy_pred_probs = model.predict(noisy_sel).ravel()
noisy_pred = (noisy_pred_probs > 0.5).astype(int)
print("\nNoise Simulation Accuracy:", np.mean(noisy_pred == y))


