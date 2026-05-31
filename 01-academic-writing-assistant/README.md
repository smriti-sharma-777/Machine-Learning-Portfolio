# Interactive Academic Writing Assistant with Citation RAG

## 📌 Project Overview
An interactive NLP pipeline designed to act as an end-to-end research writing companion. The system optimizes the literature review phase and copyediting workflow by introducing dense semantic context matching and algorithmic token validations.

## ⚙️ Core Architecture & Features
* **Dual-Ranking Literature Engine:** Fuses sparse text vectorization (**TF-IDF**) with dense, transformer-based embeddings (**SentenceTransformers**) to cross-validate query semantic vectors against target databases.
* **Vector Search Acceleration:** Deploys **FAISS** (Facebook AI Similarity Search) to map approximate nearest neighbors, ensuring sub-second document retrieval scales.
* **Style & Anomalies Engine:** Operates at the sentence-token level via **NLTK** and regex rules to extract and flag stylistic weaknesses like structural passivity.

## 🛠️ Tech Stack
* **Core:** Python, NLTK, Scikit-Learn
* **Vector Ops:** FAISS, SentenceTransformers, Cosine Similarity