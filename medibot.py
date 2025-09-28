import os
import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

from langchain import hub
from langchain.chains.combine_documents import create_stuff_documents_chain

from langchain.chains import create_retrieval_chain
from sentence_transformers import CrossEncoder

from dotenv import load_dotenv
load_dotenv()


DB_FAISS_PATH="vectorstore/db_faiss"
@st.cache_resource
def get_vectorstore():
    embedding_model=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    db=FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
    return db


def set_custom_prompt(custom_prompt_template):
    prompt=PromptTemplate(template=custom_prompt_template, input_variables=["input", "context"])
    return prompt



def main():
    st.title("AI Research Assistant")
    st.markdown("Your AI-powered medical assistant. Ask questions, and I will give my best answer with references.")


    if 'messages' not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        st.chat_message(message['role']).markdown(message['content'])

    prompt=st.chat_input("Just ask:")

    if prompt:
        st.chat_message('user').markdown(prompt)
        st.session_state.messages.append({'role':'user', 'content': prompt})

        custom_prompt_template = """
                
                    You are an AI Research Assistant. Use the information provided in the context to answer the user's question concise, accurately and concisely.
                    - Answer based on the context provided. Even if it is not based on the context find connection to it.
                    - Provide detailed explanations or references when requested.
                    - If the answer is not known from the context, clearly state that you do not know. Do not fabricate information.
                    - Some questions may not have explicit answers in the context (e.g., summarizing a broad topic like oncology). In such cases, provide a clear, well-informed answer based on general knowledge without stating that it was not explicitly listed.

                Question: {input}
                Context: {context}
                

                Start the answer directly, keep the answers short and concise. No small talk please. Provide a disclaimer to consult a professional.
                """
        
        #HUGGINGFACE_REPO_ID="mistralai/Mistral-7B-Instruct-v0.3"
        #HF_TOKEN=os.environ.get("HF_TOKEN")  

        #TODO: Create a Groq API key and add it to .env file
        
        try: 
            vectorstore=get_vectorstore()
            if vectorstore is None:
                st.error("Failed to load the vector store")

            GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
            GROQ_MODEL_NAME = "llama-3.1-8b-instant"  # Change to any supported Groq model
            llm = ChatGroq(
                model=GROQ_MODEL_NAME,
                temperature=0.5,
                max_tokens=512,
                api_key=GROQ_API_KEY,
            )
            
            # Use your custom prompt template
# Document combiner chain uses the custom prompt

            retrieval_qa_chat_prompt = set_custom_prompt(custom_prompt_template)
            # retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")

            # #Document combiner chain (stuff documents into prompt)
            combine_docs_chain = create_stuff_documents_chain(llm, retrieval_qa_chat_prompt)

            #Retrieval chain (retriever + doc combiner)
            rag_chain = create_retrieval_chain(vectorstore.as_retriever(search_kwargs={'k': 3}), combine_docs_chain)

            response=rag_chain.invoke({'input': prompt})
            # Build APA style citations
        
            citation_map = {}
            references = []
            for i, doc in enumerate(response["context"], 1):
                meta = doc.metadata
                source = meta.get("source", "Unknown source")
                page = meta.get("page_label", meta.get("page", "n.d."))
                author = meta.get("author", "Unknown Author")
                year = (
                    meta.get("creationdate", "n.d.")[:4]
                    if meta.get("creationdate")
                    else "n.d."
                )
                title = os.path.basename(source).replace("_", " ").replace(".pdf", "")

                # Build in-text citation
                key = f"({title}, {year}, p. {page})"
                citation_map[i] = key

                # Build reference entry
                citation = f"{author}. ({year}). *{title}*. (p. {page})."
                references.append(citation)

            # Append all in-text citations at end of answer
            citations_str = " ".join(citation_map.values())
            result = f"{response['answer']} {citations_str}"

            # Format references section
            references_str = "\n\n**References (APA Style):**\n" + "\n".join(
                [f"{i+1}. {ref}" for i, ref in enumerate(references)]
            )

            full_output = result + "\n\n" + references_str


            #result=response["answer"]
            st.chat_message('assistant').markdown(full_output)
            st.session_state.messages.append({'role':'assistant', 'content': result})

        except Exception as e:
            st.error(f"Error: {str(e)}")

if __name__ == "__main__":
    main()




