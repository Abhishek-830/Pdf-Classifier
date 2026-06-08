import os
import re
import pdfplumber
import pandas as pd
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')

# PDF folder path
pdf_folder = "PDF"

# Check folder exists
if not os.path.exists(pdf_folder):
    print(f"Folder not found: {pdf_folder}")
    exit()

# PDF Text Extraction
def extract_text(pdf_path):
    try:
        text = ""

        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()

                if page_text:
                    text += page_text + " "

        return text

    except Exception as e:
        return f"ERROR: {str(e)}"


# Text Preprocessing
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]

    return " ".join(tokens)


# Training Data
train_data = {
    "text": [

        # Finance
        "bank account transaction payment",
        "invoice tax payment bank",
        "insurance claim reimbursement payment",
        "claim settlement approved reimbursement",
        "policyholder insurance claim processing",
        "financial reimbursement account transfer",
        "insurance policy payment settlement",
        "claim approval bank account transfer",
        "insurance coverage reimbursement claim",
        "policy settlement financial transaction",

        # Medical
        "doctor patient hospital treatment",
        "medical report blood test",
        "laboratory diagnosis patient report",
        "healthcare treatment medical examination",
        "clinical test hospital diagnosis",
        "medical prescription patient treatment",
        "hospital laboratory blood analysis",
        "doctor healthcare medical report",
        "patient diagnosis clinical examination",
        "medical laboratory test results",

        # Education
        "student university examination",
        "college workshop training",
        "academic learning education program",
        "student training workshop certificate",
        "university academic project",
        "college student educational activity",
        "workshop participation learning session",
        "academic assessment university course",
        "student skill development training",
        "educational workshop certificate program"
    ],

    "category": [

        # Finance (10)
        "Finance","Finance","Finance","Finance","Finance",
        "Finance","Finance","Finance","Finance","Finance",

        # Medical (10)
        "Medical","Medical","Medical","Medical","Medical",
        "Medical","Medical","Medical","Medical","Medical",

        # Education (10)
        "Education","Education","Education","Education","Education",
        "Education","Education","Education","Education","Education"
    ]
}


df_train = pd.DataFrame(train_data)

# TF-IDF
vectorizer = TfidfVectorizer(
    ngram_range=(1,2), stop_words='english'
)

X = vectorizer.fit_transform(df_train["text"])

y = df_train["category"]

# Train Model
model = MultinomialNB()
model.fit(X, y)


# Classification
results = []

for file in os.listdir(pdf_folder):

    if file.endswith(".pdf"):

        file_path = os.path.join(pdf_folder, file)

        text = extract_text(file_path)
        print("\n====================")
        print("FILE:", file)
        print(text[:500])
        print("====================")

        if text.startswith("ERROR"):

            results.append({
                "File Name": file,
                "Category": "Error",
                "Confidence": 0
            })

            continue

        if len(text.strip()) == 0:

            results.append({
                "File Name": file,
                "Category": "Empty PDF",
                "Confidence": 0
            })

            continue

        clean_text = preprocess_text(text)

        pdf_vector = vectorizer.transform([clean_text])

        category = model.predict(pdf_vector)[0]

        confidence = max(model.predict_proba(pdf_vector)[0])

        results.append({
            "File Name": file,
            "Category": category,
            "Confidence": round(confidence, 2)
        })

# Save Output
# Save Output as JSON
df = pd.DataFrame(results)

print(df)

# Convert DataFrame to JSON
output_file = "classified_pdfs.json"

df.to_json(output_file, orient="records", indent=4)

print("\nClassification completed!")
print(f"Output saved as {output_file}")