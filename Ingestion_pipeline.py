import os
import faiss
import numpy as np

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# =====================================================
# STEP 1: READ PDF
# =====================================================

PDF_PATH = "moviewiki.pdf"

if not os.path.exists(PDF_PATH):
    raise FileNotFoundError(f"{PDF_PATH} not found")


reader = PdfReader(PDF_PATH)

pdf_text = ""

for page in reader.pages:
    text = page.extract_text()

    if text:
        pdf_text += text + "\n"


print("PDF loaded successfully")
print(f"Total extracted characters: {len(pdf_text)}")


# =====================================================
# STEP 2: CHUNK THE TEXT
# =====================================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_text(pdf_text)

print(f"Total chunks created: {len(chunks)}")


# =====================================================
# STEP 3: LOAD EMBEDDING MODEL
# =====================================================

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded")


# =====================================================
# STEP 4: GENERATE EMBEDDINGS
# =====================================================

embeddings = embedding_model.encode(chunks)

embedding_array = np.array(embeddings).astype("float32")

print("Embeddings generated successfully")


# =====================================================
# STEP 5: CREATE FAISS INDEX
# =====================================================

dimension = embedding_array.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embedding_array)

print("Embeddings stored in FAISS")


# =====================================================
# STEP 6: SAVE FAISS INDEX
# =====================================================

faiss.write_index(index, "pdf_index.faiss")

print("FAISS index saved")


# =====================================================
# STEP 7: SAVE CHUNKS
# =====================================================

np.save("chunks.npy", np.array(chunks))

print("Chunks saved successfully")


print("\n============================")
print("INGESTION PIPELINE COMPLETED")
print("============================")