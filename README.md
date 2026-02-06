# Name Matching System

A Python-based name matching system that finds the most similar names from a dataset of 50+ names using fuzzy string matching.

## Features
- **Dataset**: Over 50 names including common variations (e.g., Geetha, Gita, Geeta).
- **Vector Search Engine**: Uses **TF-IDF Vectorization** with Character N-grams and **FAISS (Facebook AI Similarity Search)** for high-performance retrieval.
- **Robust Matching**: Handles typos, phonetic variations, and sub-string matches using high-dimensional Euclidean space.
- **Ranked Results**: Provides the best match and a list of alternative matches with similarity scores.

## Installation
1. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
Run the script interactively:
```bash
python matcher.py
```

## Example
**Input**: `Gita`
**Output**: 
- **Best Match**: `Gita` (Score: 100)
- **Top Matches**: `Geeta` (80), `Gitu` (75), etc.
