from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import numpy as np
import os

# ==========================================
# STEP 1: Read Local PDF File
# ==========================================

FILE_PATH = "moviewiki.pdf"

if not os.path.exists(FILE_PATH):
    raise FileNotFoundError(f"{FILE_PATH} not found")

# Extract text from PDF
pdf_reader = PdfReader(FILE_PATH)
wiki_text = ""

for page in pdf_reader.pages:
    wiki_text += page.extract_text()

print("PDF file loaded successfully")
print(f"Total characters: {len(wiki_text)}")


# ==========================================
# STEP 2: Split Text into Chunks
# ==========================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_text(wiki_text)

print(f"Total chunks created: {len(chunks)}")


# ==========================================
# STEP 3: Load Hugging Face Embedding Model
# ==========================================

# Recommended lightweight embedding model
model_name = "sentence-transformers/all-MiniLM-L6-v2"

embedding_model = SentenceTransformer(model_name)

print("Embedding model loaded successfully")


# ==========================================
# STEP 4: Convert Chunks into Embeddings
# ==========================================

embeddings = embedding_model.encode(chunks)

print(f"Total embeddings generated: {len(embeddings)}")
print(f"Embedding vector dimension: {len(embeddings[0])}")


# ==========================================
# STEP 5: Store Embeddings
# ==========================================

# Convert to NumPy array
embedding_array = np.array(embeddings)

# Save embeddings locally
np.save("wiki_embeddings.npy", embedding_array)

print("Embeddings saved successfully")


# ==========================================
# STEP 6: Display Sample Output
# ==========================================

print("\nSample Chunk:\n")
print(chunks[0])

print("\nSample Embedding Vector:\n")
print(embeddings[0][:10])  # first 10 values