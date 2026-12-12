
# NewsBot Intelligence System 2.0

## ITAI 2373 | Natural Language Processing Final Project

**Student:** Ashton Smith  
**Institution:** Houston Community College  
**Semester:** Fall 2026  
**Project Type:** Individual

## Project Overview

NewsBot 2.0 expands upon the concepts developed during the midterm
project by integrating advanced natural language processing techniques
into a unified text analysis system.

## Core Features

- Text classification with confidence scoring
- LDA and NMF topic modeling
- Sentiment analysis and temporal tracking
- Named entity recognition and relationship mapping
- Intelligent text summarization
- Semantic search using transformer embeddings
- Multilingual detection and translation
- Conversational query processing
- System integration, testing, and evaluation

## Technologies Used

- Python
- Google Colab
- Pandas and NumPy
- Scikit-learn
- NLTK
- spaCy
- Hugging Face Transformers
- Sentence Transformers
- NetworkX
- Matplotlib and Plotly

## Dataset

The system uses 1,500 documents from the 20 Newsgroups dataset.

- Training documents: 1,200
- Testing documents: 300
- Training and testing split: 80/20

This dataset contains newsgroup discussions rather than traditional
news articles and serves as a substitute for the midterm dataset.

## System Performance

| Metric | Result |
|---|---:|
| Classification Accuracy | 90.67% |
| Weighted Precision | 90.84% |
| Weighted Recall | 90.67% |
| Weighted F1 Score | 90.65% |
| Conversational Intent Accuracy | 100% (5 queries) |

## Installation and Usage

1. Download the completed NewsBot 2.0 notebook.
2. Open the notebook in Google Colab.
3. Connect to a Python runtime.
4. Execute all code cells sequentially.
5. Review the testing results and evaluation charts.

An internet connection is required for initial dataset and model downloads.

## Limitations

The system uses extractive summarization, rule-based intent
classification, and entity co-occurrence relationships.
Translation is limited to supported English, Spanish, and French
language pairs. Additional testing would be necessary before
production deployment.

## Individual Contributions and AI Assistance

This project was completed as an individual assignment.
ChatGPT was used to assist with code development, troubleshooting,
system organization, and documentation. The notebook was executed
and evaluated in Google Colab by the student.

## References

- ITAI 2373 course materials
- Scikit-learn documentation
- NLTK documentation
- spaCy documentation
- Hugging Face documentation
- Sentence Transformers documentation
- OpenAI ChatGPT
