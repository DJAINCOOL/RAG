import os
import faiss
import numpy as np

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from langchain_text_splitters import RecursiveCharacterTextSplitter

# =====================================================
# STEP 1: READ PDF FILE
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
# STEP 2: SPLIT TEXT INTO CHUNKS
# =====================================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_text(pdf_text)

print(f"Total chunks created: {len(chunks)}")


# =====================================================
# STEP 3: LOAD HUGGING FACE EMBEDDING MODEL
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
# STEP 5: STORE EMBEDDINGS IN FAISS
# =====================================================

dimension = embedding_array.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embedding_array)

print("Embeddings stored in FAISS")


# =====================================================
# OPTIONAL: SAVE FAISS INDEX
# =====================================================

faiss.write_index(index, "pdf_index.faiss")

print("FAISS index saved")


# =====================================================
# STEP 6: LOAD HUGGING FACE LLM
# =====================================================

print("Loading Hugging Face LLM...")

llm = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    max_length=512
)

print("LLM loaded successfully")


# =====================================================
# STEP 7: USER QUERY
# =====================================================

user_query = input("\nAsk your question from PDF: ")

print(f"\nUser Query: {user_query}")


# =====================================================
# STEP 8: CONVERT QUERY TO EMBEDDING
# =====================================================

query_embedding = embedding_model.encode([user_query])

query_embedding = np.array(query_embedding).astype("float32")


# =====================================================
# STEP 9: PERFORM SIMILARITY SEARCH
# =====================================================

top_k = 3

distances, indices = index.search(query_embedding, top_k)

print("\nTop matching chunks found")


# =====================================================
# STEP 10: RETRIEVE RELEVANT CHUNKS
# =====================================================

retrieved_chunks = []

for idx in indices[0]:
    retrieved_chunks.append(chunks[idx])

context = "\n\n".join(retrieved_chunks)

print("\n============================")
print("RETRIEVED CONTEXT")
print("============================\n")

print(context)


# =====================================================
# STEP 11: CREATE FINAL PROMPT
# =====================================================

prompt = f"""
Answer the question using ONLY the provided context.

If the answer is not present in the context,
say:
'I could not find the answer in the PDF.'

Context:
{context}

Question:
{user_query}

Answer:
"""


# =====================================================
# STEP 12: GENERATE FINAL ANSWER
# =====================================================

response = llm(prompt)

final_answer = response[0]["generated_text"]

print("\n============================")
print("FINAL AI ANSWER")
print("============================\n")

print(final_answer)