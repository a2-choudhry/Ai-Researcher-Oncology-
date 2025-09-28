import os

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder
from langchain_community.vectorstores import FAISS
from langchain import hub
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

from dotenv import load_dotenv, find_dotenv
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# Step 1: Setup GROQ LLM
#HF_TOKEN=os.environ.get("GROQ_API_KEY")
GROQ_MODEL_NAME="llama-3.1-8b-instant" #or any groq model


llm=ChatGroq(
    model=GROQ_MODEL_NAME,
    temperature=0.5,
    max_tokens=512,
    api_key=GROQ_API_KEY,

)
# Step 2: Connect LLM with FAISS and Create chain

# Load Database
DB_FAISS_PATH="vectorstore/db_faiss"
embedding_model=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db=FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)

# Step 3: Build RAG chain
retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
# Document combiner chain (stuff documents into prompt)
combine_docs_chain = create_stuff_documents_chain(llm, retrieval_qa_chat_prompt)
# Retrieval chain (retriever + doc combiner)
#rag_chain = create_retrieval_chain(db.as_retriever(search_kwargs={'k': 3}), combine_docs_chain)
retriever = db.as_retriever(search_kwargs={'k': 10})  # wider recall
# single query
user_query=input("Write Query Here: ")
initial_docs = retriever.get_relevant_documents(user_query)
cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
pairs = [(user_query, doc.page_content) for doc in initial_docs]
scores = cross_encoder.predict(pairs)
# Sort by score
reranked_docs = [doc for _, doc in sorted(zip(scores, initial_docs), key=lambda x: x[0], reverse=True)]
top_docs = reranked_docs[:3]
rag_chain = create_retrieval_chain(retriever, combine_docs_chain)
response=rag_chain.invoke({'input': user_query})

print("RESULT: ", response["answer"])
for doc in response["context"]:
    print(f"- {doc.metadata} -> {doc.page_content[:200]}...")

print("\n--- RESULT (with APA in-text citations) ---\n")

# Build citation map
citation_map = {}
for i, doc in enumerate(response["context"], 1):
    meta = doc.metadata
    source = meta.get("source", "Unknown source")
    page = meta.get("page_label", meta.get("page", "n.d."))
    author = meta.get("author", "Unknown Author")
    year = meta.get("creationdate", "n.d.")[:4] if meta.get("creationdate") else "n.d."
    title = os.path.basename(source).replace("_", " ").replace(".pdf", "")

    key = f"({title}, {year}, p. {page})"
    citation_map[i] = key

# Print answer with in-text citations injected
answer_text = response["answer"]

# For demo, just append all citations at end of answer.
# (Advanced: you could align specific chunks of text with their source.)
citations_str = " ".join(citation_map.values())
print(f"{answer_text} {citations_str}")

print("\n--- REFERENCES (APA Style) ---\n")

# Print full APA-style references
for i, doc in enumerate(response["context"], 1):
    meta = doc.metadata
    source = meta.get("source", "Unknown source")
    page = meta.get("page_label", meta.get("page", "n.d."))
    author = meta.get("author", "Unknown Author")
    year = meta.get("creationdate", "n.d.")[:4] if meta.get("creationdate") else "n.d."
    title = os.path.basename(source).replace("_", " ").replace(".pdf", "")

    citation = f"{author}. ({year}). *{title}*. (p. {page})."
    print(f"{i}. {citation}")