import pickle
import faiss
import streamlit as st

from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"


@st.cache_resource
def load_resources():

    model = SentenceTransformer(MODEL_NAME)

    index = faiss.read_index("vectorstore/index.faiss")

    with open("vectorstore/metadata.pkl", "rb") as f:
        store = pickle.load(f)

    return model, index, store["documents"], store["metadata"]


def search(question, top_k, model, index, documents, metadata):

    query_vector = model.encode([question], convert_to_numpy=True)

    distances, indices = index.search(query_vector, top_k)

    results = []

    for idx in indices[0]:

        results.append({
            "text": documents[idx],
            "meta": metadata[idx]
        })

    return results


st.set_page_config(page_title="Chatbot PDF", layout="wide")

st.title("Chatbot baseado em PDFs")

st.write("Faça perguntas baseadas nos documentos carregados.")


try:

    model, index, documents, metadata = load_resources()

except:

    st.warning("Base vetorial não encontrada. Rode primeiro:")

    st.code("python src/index_documents.py")

    st.stop()


question = st.text_input("Digite sua pergunta")

top_k = st.slider("Quantidade de trechos recuperados", 1, 5, 3)


if question:

    results = search(question, top_k, model, index, documents, metadata)

    st.subheader("Trechos encontrados")

    for i, r in enumerate(results):

        st.markdown(f"### Resultado {i+1}")

        st.write("Fonte:", r["meta"]["source"])

        st.write(r["text"][:1000])

        st.divider()
