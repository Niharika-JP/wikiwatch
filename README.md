# WikiWatch — Automated Wikipedia Content Quality Detection Pipeline

## Overview
WikiWatch is an end-to-end data pipeline that automatically ingests Wikipedia article data, processes and structures it, engineers predictive features, and trains a machine learning model to detect pages at risk of poor metadata quality.

The system generates a ranked report of high-risk pages to help prioritize content improvements.

---

## Problem

Wikipedia contains millions of articles, but many lack structured descriptions or sufficient metadata.  
Manually identifying these pages is inefficient.

WikiWatch automatically flags pages that may require attention using a reproducible machine learning pipeline.

---

## Pipeline Architecture

Wikipedia API  
↓  
Raw JSON ingestion  
↓  
Data cleaning & transformation  
↓  
Feature engineering  
↓  
Model training  
↓  
Automated risk prediction output  

---

## Tech Stack

- Python
- Pandas
- Scikit-learn
- REST API ingestion
- Parquet data storage

---

## How To Run

Clone repository and run:

python run_pipeline.py


This executes the full pipeline:

1. Fetch Wikipedia data  
2. Clean and transform dataset  
3. Build predictive features  
4. Train classification model  
5. Generate ranked risk report  

---

## Example Output

The system produces:



outputs/risk_candidates.csv


Containing ranked pages with highest metadata risk probability.

---

## Why This Project Matters

This project demonstrates:

- End-to-end data pipeline engineering
- Automated ML workflow orchestration
- Feature engineering for real-world datasets
- Reproducible model training and inference