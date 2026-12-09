# Graph Neural Networks for Context-Aware Contract Risk Identification

## Overview
Contract analysis is a critical task in legal and business domains, where identifying risky clauses is essential for mitigating financial, legal, and compliance risks. Traditional text-based approaches often process clauses independently and fail to capture the contextual dependencies that exist across contract documents.

This project introduces a **graph-based learning framework** that represents contracts as structured graphs and applies **Graph Neural Networks (GNNs)** to perform context-aware contractual risk identification.

## Live Interactive Demo

[![Live Demo](https://img.shields.io/badge/Live_Demo-Contract_Risk_Intelligence-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://contract-risk-intelligence.streamlit.app/)

Explore an interactive contract analysis application powered by Graph Attention Networks (GAT) and natural language processing.

### Application Features

- PDF contract upload and clause extraction
- Semantic, structural and referential graph construction
- GNN-based clause-level risk classification
- Interactive contract graph visualization
- Model performance and confusion matrix
- Training loss and dataset distribution analytics
- Downloadable clause-level analysis

### Model Performance

| Metric | Result |
|---|---:|
| Contracts processed | 242 |
| Total graph nodes | 29,677 |
| Training epochs | 50 |
| Test accuracy | 85.69% |
| High-risk recall | 87.50% |
| High-risk precision | 9.72% |
| Weighted F1-score | 90.82% |
| Macro F1-score | 46.10% |

**Research Disclaimer:** This application uses weakly supervised
risk labels generated from a keyword lexicon. Predictions may
contain false positives and false negatives and should not be
interpreted as professional legal advice. Only upload public
or synthetic contracts.
---

## Problem Statement
Contractual risk frequently arises from interactions between multiple clauses rather than isolated statements. Dependencies between clauses such as termination conditions, liability limitations, and indemnity provisions are often distributed across different sections of a contract.

**Objective:**  
To develop a graph-based machine learning approach that captures inter-clause relationships and accurately identifies high-risk contractual components.

---

## Methodology
- Modeled contracts as graphs where nodes represent individual clauses and edges encode structural and semantic relationships.  
- Generated clause-level feature representations from textual content.  
- Applied Graph Neural Networks to learn context-aware embeddings for risk classification.  
- Evaluated model performance using standard classification metrics and qualitative analysis of predicted risk patterns.

---

## Tools & Technologies
- **Programming Language:** Python  
- **Libraries & Frameworks:** PyTorch, PyTorch Geometric, NetworkX  
- **Techniques:** Graph Neural Networks, Graph Representation Learning, NLP-based Feature Engineering  

---

## Results
- Demonstrated improved contract risk identification by incorporating clause-level contextual dependencies.  
- Showed the effectiveness of graph-based modeling compared to clause-independent text classification approaches.

---

## Skills Demonstrated
Graph Modeling • Graph Neural Networks • NLP + Graph Learning • Research-Oriented Machine Learning
