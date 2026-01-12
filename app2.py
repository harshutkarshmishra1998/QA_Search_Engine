"""
Streamlit App: Multi-Tool Research Assistant

This app uses:
- Wikipedia tool
- Arxiv tool
- Custom Web-RAG tool (LangSmith docs)
- Groq LLM (llama-3.1-8b-instant)

The agent decides automatically which tool to use
based on the user's question.
"""

# This app uses create_openai_functions_agent so it fails with non-OpenAI llms

# -------------------- ENV / API KEYS --------------------
import api_keys

# -------------------- UI --------------------
import streamlit as st

st.set_page_config(page_title="Research Agent", layout="wide")
st.title("🔎 Research Assistant (Wikipedia + Arxiv + RAG)")
st.write("Ask questions about research papers, Wikipedia topics, or LangChain docs.")

# -------------------- WIKIPEDIA TOOL --------------------
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

wiki_api = WikipediaAPIWrapper(
    wiki_client=None,          # use default client
    top_k_results=1,
    doc_content_chars_max=250
)
wiki_tool = WikipediaQueryRun(api_wrapper=wiki_api)

# -------------------- ARXIV TOOL --------------------
from langchain_community.tools import ArxivQueryRun
from langchain_community.utilities import ArxivAPIWrapper

arxiv_api = ArxivAPIWrapper(
    arxiv_search=None,
    arxiv_exceptions=None,
    top_k_results=1,
    doc_content_chars_max=250
)
arxiv_tool = ArxivQueryRun(api_wrapper=arxiv_api)

# -------------------- CUSTOM RAG TOOL (WEB DATA) --------------------
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings

@st.cache_resource(show_spinner="Building vector database...")
def build_vectorstore():
    """
    Loads LangSmith documentation,
    splits it into chunks,
    embeds it,
    and stores it in FAISS.
    """
    loader = WebBaseLoader("https://docs.langchain.com/langsmith/home")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    documents = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectordb = FAISS.from_documents(documents, embeddings)

    return vectordb

vectordb = build_vectorstore()
retriever = vectordb.as_retriever()

# Turn retriever into a tool usable by the agent
from langchain.tools.retriever import create_retriever_tool

retriever_tool = create_retriever_tool(
    retriever,
    name="langsmith-search",
    description="Search information about LangSmith and LangChain docs"
)

# -------------------- TOOL LIST --------------------
tools = [
    wiki_tool,
    arxiv_tool,
    retriever_tool
]

# -------------------- LLM --------------------
# from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

# llm = ChatGroq(model="llama-3.1-8b-instant")
llm = ChatOpenAI(
    model="gpt-4o-mini",   # fast + cheap + good
    temperature=0.3
)

# -------------------- AGENT PROMPT --------------------
from langchain import hub

prompt = hub.pull("hwchase17/openai-functions-agent")

# -------------------- CREATE AGENT --------------------
from langchain.agents import create_openai_functions_agent
from langchain.agents import AgentExecutor

agent = create_openai_functions_agent(
    llm=llm,
    tools=tools,
    prompt=prompt
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True
)

# -------------------- USER INPUT --------------------
user_query = st.text_input("Ask your question:")

if user_query:
    with st.spinner("Thinking..."):
        response = agent_executor.invoke({"input": user_query})

    st.subheader("Answer")

    if isinstance(response, dict):
        st.write(response.get("output") or response.get("result") or response)
    else:
        st.write(response)
