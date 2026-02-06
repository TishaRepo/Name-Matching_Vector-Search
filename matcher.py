import numpy as np
import faiss
from sklearn.feature_extraction.text import TfidfVectorizer

# 1. Data Preparation (50+ names)
names_dataset = [
    "Geetha", "Gita", "Gitu", "Sita", "Geeta", "Githika", "Gith", 
    "John", "Jon", "Johnny", "Shaun", "Sean", "Catherine", "Katharine",
    "Robert", "Bob", "Rob", "Robby", "Vijay", "Ajay", "Sanjay",
    "Priyanka", "Prinka", "Riya", "Diya", "Jiya", "Amit", "Amitabh", "Aman", "Amandeep",
    "Sandeep", "Sandip", "Sandeepak", "Ramesh", "Suresh", "Naresh",
    "Anjali", "Anju", "Anjila", "Vikram", "Vickram", "Vikky",
    "Megha", "Meghana", "Meghna", "Rajesh", "Raju", "Raj",
    "Kavita", "Kavitha", "Kavi", "Manoj", "Monoj", "Manu",
    "Priya", "Priyanshi", "Priyanka", "Deepak", "Deepika", "Deepu"
]
names = sorted(list(set(names_dataset)))

print("--- Vector Search System (TF-IDF) Initialization ---")
print(f"Dataset: {len(names)} names.")

# 2. Vectorization (Character N-grams)
# This converts names into vectors based on character sequences (e.g., 'Gita' -> ['Gi', 'it', 'ta'])
# This is a very robust form of vector search for names/typos.
vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 3))
name_vectors = vectorizer.fit_transform(names).toarray().astype('float32')

# 3. Build FAISS Index
dimension = name_vectors.shape[1]
index = faiss.IndexFlatIP(dimension)  # Inner Product for Cosine Similarity
faiss.normalize_L2(name_vectors)      # Normalizing to unit vectors
index.add(name_vectors)

def find_matches(user_input, top_k=5):
    # Vectorize and normalize user input
    query_vec = vectorizer.transform([user_input]).toarray().astype('float32')
    faiss.normalize_L2(query_vec)
    
    # Search the index
    scores, indices = index.search(query_vec, min(top_k, len(names)))
    
    print("\n" + "="*40)
    print(f" VECTOR SEARCH RESULTS FOR: '{user_input}'")
    print("="*40)
    
    best_idx = indices[0][0]
    best_score = scores[0][0]
    
    print(f"--- Best Match ---")
    print(f"Name  : {names[best_idx]}")
    print(f"Score : {best_score:.4f} (Similarity)")
    
    print(f"\n--- List of Matches (Top {top_k-1}) ---")
    for i in range(1, min(top_k, len(names))):
        idx = indices[0][i]
        score = scores[0][i]
        # Ignore very low similarity matches
        if score > 0:
            print(f"{i}. {names[idx]} (Score: {score:.4f})")
    print("="*40)

if __name__ == "__main__":
    print("System ready!")
    while True:
        try:
            user_name = input("\nEnter a name (or 'exit' to quit): ").strip()
            if user_name.lower() in ['exit', 'quit', 'q']:
                break
            if not user_name:
                continue
            find_matches(user_name)
        except EOFError:
            break
        except Exception as e:
            print(f"An error occurred: {e}")
