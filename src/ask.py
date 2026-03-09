import pickle
import faiss

from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)

index = faiss.read_index("vectorstore/index.faiss")

with open("vectorstore/metadata.pkl", "rb") as f:
    store = pickle.load(f)

documents = store["documents"]
metadata = store["metadata"]


def search(question: str, top_k: int = 3):

    query_vector = model.encode([question], convert_to_numpy=True)

    distances, indices = index.search(query_vector, top_k)

    results = []

    for idx in indices[0]:

        results.append({

            "text": documents[idx],
            "meta": metadata[idx]

        })

    return results


if __name__ == "__main__":

    question = input("Pergunta: ")

    results = search(question)

    for r in results:

        print("\nFonte:", r["meta"])

        print(r["text"][:800])
