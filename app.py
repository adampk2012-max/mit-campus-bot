import os
import streamlit as st
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.readers.file import PyMuPDFReader
from llama_index.llms.groq import Groq
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

st.set_page_config(page_title="MIT Melbourne Admin AI", page_icon="🎓")
st.title("🎓 MIT Melbourne 24/7 Enrollment & Student Assistant")
st.caption("Ask about enrollment deadlines, visa rules, or course policies.")

os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
Settings.llm = Groq(model="openai/gpt-oss-120b", temperature=0.1)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

@st.cache_resource
def load_index():
    file_extractor = {".pdf": PyMuPDFReader()}
        documents = SimpleDirectoryReader(".", required_exts=[".pdf"], file_extractor=file_extractor).load_data()

    return VectorStoreIndex.from_documents(documents)

index = load_index()
query_engine = index.as_query_engine(similarity_top_k=4)

mode = st.radio("Select Mode:", ["Student Chat", "Staff Email Reply Drafter"], horizontal=True)
user_input = st.text_area("Enter student question or paste an incoming student email:")

if st.button("Generate Response") and user_input:
    with st.spinner("Checking official university policies..."):
        if mode == "Staff Email Reply Drafter":
            prompt = (
                "You are an official MIT Melbourne Admissions Officer. Draft a polite, helpful email reply "
                "to this student inquiry using the retrieved university documents. Always cite the exact "
                f"document name and page number. Student email:\n\n{user_input}"
            )
        else:
            prompt = (
                "You are an official MIT Melbourne Admissions Assistant. Answer the student's question "
                "clearly and thoroughly using the retrieved university documents. Always cite the exact "
                f"document name and page number. Student question:\n\n{user_input}"
            )
        
        response = query_engine.query(prompt)
        st.markdown("### Official Response")
        st.write(response.response)
        
        with st.expander("View Cited Policy Sources"):
            for node in response.source_nodes:
                file_name = node.metadata.get("file_name", "Unknown Document")
                page = node.metadata.get("page_label", node.metadata.get("source", "N/A"))
                st.write(f"**{file_name}** (Page {page}): {node.text[:300]}...")
