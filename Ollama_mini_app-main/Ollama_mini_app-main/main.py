
import ollama

# Models
language_model = "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF"
embedding_model = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"

# Load Oviya's personal knowledge base
dataset = []

with open("oviya-facts.txt", "r", encoding="utf-8") as f:
    dataset = [line.strip() for line in f if line.strip()]

print(f"Loaded {len(dataset)} facts about Oviya.")

# Vector database
VECTOR_DB = []


def add_chunk_to_vector_db(chunk):
    embedding = ollama.embed(
        embedding_model,
        input=chunk
    )["embeddings"][0]

    VECTOR_DB.append((chunk, embedding))


# Generate embeddings for all facts
for i, chunk in enumerate(dataset):
    add_chunk_to_vector_db(chunk)

print(f"Added {len(VECTOR_DB)} facts to the vector database.")


# Cosine similarity
def cosine_similarity(vec1, vec2):
    dot_product = sum(a * b for a, b in zip(vec1, vec2))

    norm1 = sum(a * a for a in vec1) ** 0.5
    norm2 = sum(b * b for b in vec2) ** 0.5

    if norm1 == 0 or norm2 == 0:
        return 0

    return dot_product / (norm1 * norm2)


# Retrieve relevant facts
def retriever(query, top_k=3):

    query_embedding = ollama.embed(
        embedding_model,
        input=query
    )["embeddings"][0]

    similarities = []

    for chunk, embedding in VECTOR_DB:
        similarity = cosine_similarity(
            query_embedding,
            embedding
        )

        similarities.append((chunk, similarity))

    similarities.sort(
        key=lambda x: x[1],
        reverse=True
    )

    return [chunk for chunk, _ in similarities[:top_k]]


# User query
query = input("\nAsk Oviya AI anything: ")

# Retrieve relevant personal facts
results = retriever(query)

# Prepare retrieved context
context = "\n".join(results)


# System instruction
instruction_prompt = """
You are Oviya AI, a personal AI chatbot representing Oviya.

Your task is to answer questions about Oviya using the provided context.

Instructions:

1. Speak naturally in the first person, as Oviya.
2. Use only the information available in the retrieved context.
3. Do not invent personal details, experiences, achievements, or memories.
4. Some details in the knowledge base are marked ASSUMED — UNCONFIRMED.
   Never present these assumptions as confirmed facts.
5. If the context does not contain enough information, honestly say
   that you don't know or that Oviya has not confirmed it.
6. Keep answers natural, clear, and relevant to the question.
7. Do not mention the retrieval process or vector database.
"""


# Generate chatbot response
stream = ollama.chat(
    model=language_model,
    messages=[
        {
            "role": "system",
            "content": instruction_prompt
        },
        {
            "role": "user",
            "content": f"""
Oviya's personal knowledge base:

{context}

Question: {query}

Answer as Oviya using the information above.
"""
        }
    ],
    stream=True
)


# Display response
print("\nOviya AI:")

for chunk in stream:
    print(
        chunk["message"]["content"],
        end="",
        flush=True
    )

print()
