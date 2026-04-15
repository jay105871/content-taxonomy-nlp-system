# 🧠 Content Taxonomy & NLP Intelligence System

## 🚀 Overview
End-to-end Natural Language Processing (NLP) system that automatically classifies content, extracts key terms, and identifies underlying topics using machine learning and topic modeling.

This project simulates real-world enterprise use cases such as content management systems (CMS), taxonomy design, and content intelligence platforms.

---

## 🎯 Business Problem
Organizations manage large volumes of unstructured content (articles, blogs, product descriptions).

This system answers:
- How can content be automatically categorized?
- What keywords define each category?
- What hidden topics exist across content?
- How can we structure content for search and personalization?

---

## 🧱 System Workflow

Text Data → Cleaning → TF-IDF Vectorization →  
Classification Model (Logistic Regression) →  
Topic Modeling (LDA) →  
Interactive Dashboard (Streamlit)

---

## 📊 Features

- Content classification using NLP
- Keyword extraction via TF-IDF
- Topic modeling with Latent Dirichlet Allocation (LDA)
- Interactive dashboard with filters and tabs
- Category distribution visualizations
- User input prediction tool

---

## 🛠️ Tech Stack

- Python  
- Streamlit  
- Pandas / NumPy  
- Scikit-learn  
- Matplotlib  

---

## 📸 Dashboard Preview

![Dashboard](screenshots/dashboard.png)

---

## 📦 How to Run

```bash
pip install -r requirements.txt
python -m streamlit run app.py