# This app uses create_openai_functions_agent so it fails with non-OpenAI llms

import api_keys

import streamlit as st
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper

api_wrapper_wiki = WikipediaAPIWrapper(wiki_client=None, top_k_results=1, doc_content_chars_max=250)
wiki=WikipediaQueryRun(api_wrapper=api_wrapper_wiki)

api_wrapper_arxvix = ArxivAPIWrapper(arxiv_search=None, arxiv_exceptions=None, top_k_results=1, doc_content_chars_max=250)
arxiv=ArxivQueryRun(api_wrapper=api_wrapper_arxvix)

# Custom Tools {RAG Tool}
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = WebBaseLoader("https://docs.langchain.com/langsmith/home")
docs = loader.load()
documents = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
vectordb = FAISS.from_documents(documents, OllamaEmbeddings())
retriever = vectordb.as_retriever()

from langchain.tools.retriever import create_retriever_tool
retriever_tool = create_retriever_tool(retriever, "langsmith-search", "Search any information about Langchain")
# retriever_tool.name

tools = [wiki, arxiv, retriever_tool]

from langchain_groq import ChatGroq
llm = ChatGroq(model="llama-3.1-8b-instant")

# Create Agent
from langchain import hub
prompt = hub.pull("hwchase17/openai-functions-agent")
# prompt.messages

from langchain.agents import create_openai_functions_agent
agent = create_openai_functions_agent(llm, tools, prompt)

from langchain.agents import AgentExecutor
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

agent_executor.invoke({"input": "Tell me about Langsmith"})
agent_executor.invoke({"input": "What's the paper 1706.03762 about?"})