import faiss
import numpy as np

from sentence_transformers import SentenceTransformer
from transformers import pipeline


# =====================================================
# STEP 1: LOAD FAISS INDEX
# =====================================================

index = faiss.read_index("pdf_index.faiss")

print("FAISS index loaded")


# =====================================================
# STEP 2: LOAD CHUNKS
# =====================================================

chunks = np.load(
    "chunks.npy",
    allow_pickle=True
)

print("Chunks loaded")


# =====================================================
# STEP 3: LOAD EMBEDDING MODEL
# =====================================================

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded")


# =====================================================
# STEP 4: LOAD HUGGING FACE LLM
# =====================================================

print("Loading Hugging Face LLM...")

llm = pipeline(
    "text-generation",
    model="google/flan-t5-base",
    max_length=512,
    do_sample=False,
    return_full_text=False
)

print("LLM loaded successfully")


# =====================================================
# STEP 5: USER QUERY LOOP
# =====================================================

while True:

    user_query = input(
        "\nAsk your question (or type exit): "
    )

    if user_query.lower() == "exit":
        break


    # =================================================
    # STEP 6: QUERY EMBEDDING
    # =================================================

    query_embedding = embedding_model.encode(
        [user_query]
    )

    query_embedding = np.array(
        query_embedding
    ).astype("float32")


    # =================================================
    # STEP 7: SIMILARITY SEARCH
    # =================================================

    top_k = 3

    distances, indices = index.search(
        query_embedding,
        top_k
    )


    # =================================================
    # STEP 8: RETRIEVE CHUNKS
    # =================================================

    retrieved_chunks = []

    for idx in indices[0]:
        retrieved_chunks.append(chunks[idx])


    context = "\n\n".join(retrieved_chunks)


    print("\n============================")
    print("RETRIEVED CONTEXT")
    print("============================\n")

    print(context)


    # =================================================
    # STEP 9: CREATE PROMPT
    # =================================================

    prompt = f"""
    Answer the question using ONLY the provided context.

    If answer is not found in context,
    say:
    'I could not find the answer in the PDF.'

    Context:
    {context}

    Question:
    {user_query}

    Answer:
    """


    # =================================================
    # STEP 10: GENERATE ANSWER
    # =================================================

    response = llm(prompt)

    final_answer = response[0]["generated_text"]


    print("\n============================")
    print("FINAL AI ANSWER")
    print("============================\n")

    print(final_answer)