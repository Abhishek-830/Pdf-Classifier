#  PDF Classification using Machine Learning

## Project Overview
This project is an AI-based system that automatically classifies PDF documents into different categories using Natural Language Processing (NLP) and Machine Learning.

It extracts text from PDFs, processes it, and predicts the category of the document.

---

##  Categories Supported
-  Finance  
-  Medical  
-  Education  

---

##  Tech Stack
- Python   
- pdfplumber (PDF text extraction)  
- NLTK (Text preprocessing)  
- Scikit-learn (TF-IDF + Naive Bayes)  
- Pandas (Data handling)  

---

##  Workflow
1. Load PDF files from folder  
2. Extract text using pdfplumber  
3. Clean and preprocess text (stopwords removal, regex)  
4. Convert text into TF-IDF features  
5. Train Naive Bayes classifier  
6. Predict category of each PDF  
7. Save output in JSON format  

---

##  Project Structure