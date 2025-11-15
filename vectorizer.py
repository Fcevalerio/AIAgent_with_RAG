import os
import glob
import pandas as pd
from langchain_community.document_loaders import PyPDFLoader, UnstructuredPowerPointLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document

# -------------------------
# CONFIG
# -------------------------
FOLDER = "documents"
DB_LOCATION = "./chrome_langchain_db"
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# -------------------------
# LOAD CHROMA
# -------------------------
vector_store = Chroma(
    collection_name="documents",
    persist_directory=DB_LOCATION,
    embedding_function=embeddings
)

existing_ids = set(vector_store.get()['ids'])

# -------------------------
# FIND FILES (PDF + PPT + PPTX)
# -------------------------
file_patterns = ["*.pdf", "*.ppt", "*.pptx"]

files = []
for pattern in file_patterns:
    files.extend(glob.glob(os.path.join(FOLDER, pattern)))

print(f"Found {len(files)} documents (PDFs + PPTs).")

documents_to_add = []
ids_to_add = []

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)

# -------------------------
# PROCESS EACH FILE
# -------------------------
for file_path in files:

    if file_path.lower().endswith(".pdf"):
        loader = PyPDFLoader(file_path)

    elif file_path.lower().endswith((".ppt", ".pptx")):
        loader = UnstructuredPowerPointLoader(file_path)

    else:
        continue

    pages = loader.load()
    chunks = splitter.split_documents(pages)

    base = os.path.basename(file_path)

    for i, chunk in enumerate(chunks):
        doc_id = f"{base}-{i}"

        if doc_id in existing_ids:
            continue

        doc = Document(
            page_content=chunk.page_content,
            metadata={"source": file_path, "chunk": i},
            id=doc_id
        )

        documents_to_add.append(doc)
        ids_to_add.append(doc_id)

# -------------------------
# ADD TO VECTORSTORE
# -------------------------
if documents_to_add:
    print(f"Adding {len(documents_to_add)} new chunks.")
    vector_store.add_documents(documents_to_add, ids=ids_to_add)
    vector_store.persist()
else:
    print("No new documents to add.")

# -------------------------
# RETRIEVER
# -------------------------
retriever = vector_store.as_retriever(search_kwargs={"k": 5})
print("Retriever ready.")