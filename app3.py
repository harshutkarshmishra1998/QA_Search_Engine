"""
Streamlit ReAct Research Assistant

Capabilities:
- Wikipedia search
- arXiv paper lookup
- Custom RAG over LangSmith docs
- ReAct-style agent (Groq-compatible)
- Debug trace visible inside Streamlit
"""

# ============================================================
# ENVIRONMENT
# ============================================================
import api_keys  # loads API keys into environment variables

# ============================================================
# UI
# ============================================================
import streamlit as st

st.set_page_config(page_title="ReAct Research Agent", layout="wide")
st.title("🔎 ReAct Research Assistant")

st.write(
    "Ask about:\n"
    "- 📄 Research papers (arXiv)\n"
    "- 📚 General topics (Wikipedia)\n"
    "- 🧠 LangChain / LangSmith documentation\n"
)

# ============================================================
# TOOLS
# ============================================================

# ---------- Wikipedia ----------
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

wiki_tool = WikipediaQueryRun(
    api_wrapper=WikipediaAPIWrapper(
        wiki_client=None,
        top_k_results=1,
        doc_content_chars_max=250
    )
)

# ---------- arXiv ----------
from langchain_community.tools import ArxivQueryRun
from langchain_community.utilities import ArxivAPIWrapper

arxiv_tool = ArxivQueryRun(
    api_wrapper=ArxivAPIWrapper(
        arxiv_search=None,
        arxiv_exceptions=None,
        top_k_results=1,
        doc_content_chars_max=250
    )
)

# ---------- Custom RAG (LangSmith docs) ----------
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain.tools.retriever import create_retriever_tool

@st.cache_resource(show_spinner="Building LangSmith knowledge base...")
def build_vectorstore():
    loader = WebBaseLoader("https://docs.langchain.com/langsmith/home")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    return FAISS.from_documents(chunks, embeddings)

vectordb = build_vectorstore()
retriever_tool = create_retriever_tool(
    vectordb.as_retriever(),
    name="langsmith_search",
    description="Search LangChain and LangSmith documentation"
)

tools = [wiki_tool, arxiv_tool, retriever_tool]

# ============================================================
# LLM
# ============================================================
from langchain_groq import ChatGroq

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
)

# ============================================================
# REACT AGENT
# ============================================================
from langchain import hub
from langchain.agents import create_react_agent, AgentExecutor

react_prompt = hub.pull("hwchase17/react")

agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=react_prompt
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,               # prints ReAct trace to stdout
    handle_parsing_errors=True,
    max_iterations=50,
    max_execution_time=15,
)

# ============================================================
# STDOUT CAPTURE (THIS IS THE KEY)
# ============================================================
import sys
import io
from contextlib import contextmanager

@contextmanager
def capture_stdout():
    old_stdout = sys.stdout
    sys.stdout = buffer = io.StringIO()
    try:
        yield buffer
    finally:
        sys.stdout = old_stdout

# ============================================================
# USER INPUT
# ============================================================
user_query = st.text_input("Ask your question:")

if user_query:
    with st.spinner("Thinking..."):
        with capture_stdout() as stdout_buffer:
            response = agent_executor.invoke({"input": user_query})

    react_logs = stdout_buffer.getvalue()

    # ---------------- Answer ----------------
    st.subheader("Answer")
    if "Agent stopped" in response["output"]:
        fallback_answer = llm.invoke(f"Summarize this information in full detail using everything except action, action input and thoughts:\n\n{react_logs.strip()}")
        st.success(fallback_answer.content)
    else:
        st.write(response["output"])


    # ---------------- Debug Trace ----------------
    with st.expander("🧠 Agent Debug (Thought / Action / Observation)"):
        if react_logs.strip():
            st.code(react_logs)
        else:
            st.info("No debug logs captured.")