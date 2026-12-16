from typing import TypedDict, List

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from langgraph.graph import StateGraph, END

from mcp_client import fetch_mcp_docs


# ========= Config =========
SEED_QUERY = "deploy Python Azure Function"   # bootstraps the vector store at startup


# ========= State schema =========
class RAGState(TypedDict):
    question: str
    docs: List[Document]
    context: str
    answer: str


# ========= Module-level singletons (built once at startup) =========
_vector_store = None
_graph = None


def _build_vector_store():
    """Fetch seed docs from MCP, chunk, embed, and store in Chroma."""
    global _vector_store

    mcp_docs = fetch_mcp_docs(SEED_QUERY)
    if not mcp_docs:
        raise RuntimeError("No docs returned from MCP. Cannot build vector store.")

    docs = [
        Document(
            page_content=d["content"],
            metadata={"title": d["title"], "url": d["url"]},
        )
        for d in mcp_docs
    ]

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    _vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="azure_docs_demo",
    )
    print(f"[RAG] vector store built with {_vector_store._collection.count()} embeddings")


def _build_graph():
    """Define nodes and edges, compile the LangGraph."""
    global _graph

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = ChatPromptTemplate.from_template(
        "You are a helpful technical assistant.\n"
        "Answer the question using ONLY the context below.\n"
        "If the context doesn't contain the answer, say 'I don't know'.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    )

    def retrieve_node(state):
        print(f"[retrieve] query: {state['question']}")
        return {"docs": _vector_store.similarity_search(state["question"], k=3)}

    def format_node(state):
        return {"context": "\n\n".join(d.page_content for d in state["docs"])}

    def generate_node(state):
        chain = prompt | llm | StrOutputParser()
        return {
            "answer": chain.invoke({
                "context": state["context"],
                "question": state["question"],
            })
        }

    builder = StateGraph(RAGState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("format",   format_node)
    builder.add_node("generate", generate_node)

    builder.set_entry_point("retrieve")
    builder.add_edge("retrieve", "format")
    builder.add_edge("format",   "generate")
    builder.add_edge("generate", END)

    _graph = builder.compile()
    print("[RAG] graph compiled")


def initialize():
    """Call once at app startup. Builds vector store and compiles the graph."""
    _build_vector_store()
    _build_graph()


def answer_question(question: str) -> dict:
    """Public API. Runs the graph for a single question and returns the result."""
    if _graph is None:
        raise RuntimeError("Call initialize() before answer_question().")

    result = _graph.invoke({"question": question})
    return {
        "question": result["question"],
        "answer":   result["answer"],
        "sources": [
            {"title": d.metadata.get("title"), "url": d.metadata.get("url")}
            for d in result["docs"]
        ],
    }