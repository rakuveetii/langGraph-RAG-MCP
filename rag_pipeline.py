from typing import TypedDict, List

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from langgraph.graph import StateGraph, END

from mcp_client import fetch_mcp_docs


# ========= State schema =========
class RAGState(TypedDict):
    question: str
    docs: List[Document]
    context: str
    answer: str


# ========= Module-level singletons =========
_graph = None
_llm = None
_embeddings = None
_splitter = None


def _build_vector_store_for_query(query: str) -> Chroma:
    """Fetch fresh MCP docs for THIS query, chunk, embed, store."""
    print(f"[MCP] fetching docs for: {query}")
    mcp_docs = fetch_mcp_docs(query)
    if not mcp_docs:
        return None

    docs = [
        Document(
            page_content=d["content"],
            metadata={"title": d["title"], "url": d["url"]},
        )
        for d in mcp_docs
    ]

    chunks = _splitter.split_documents(docs)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=_embeddings,
        collection_name=f"request_{abs(hash(query))}",
    )
    print(f"[RAG] built fresh vector store with {vector_store._collection.count()} embeddings")
    return vector_store


def _build_graph():
    """Build the LangGraph ONCE. Linear flow: retrieve -> format -> generate -> END."""
    global _graph, _llm, _embeddings, _splitter

    _llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0)
    _embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    _splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

    answer_prompt = ChatPromptTemplate.from_template(
        "You are a helpful Microsoft learn technical assistant.\n"
        "Answer the question using ONLY the context below.\n"
        "If the context doesn't contain the answer related to Question,strictly say 'I don't know'.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    )

    # ------- Nodes -------
    def retrieve_node(state):
        print(f"[retrieve] query: {state['question']}")
        vector_store = _build_vector_store_for_query(state["question"])
        if vector_store is None:
            return {"docs": []}
        docs = vector_store.similarity_search(state["question"], k=3)
        return {"docs": docs}

    def format_node(state):
        return {"context": "\n\n".join(d.page_content for d in state["docs"])}

    def generate_node(state):
        if not state["context"]:
            return {
                "answer": "I couldn't find relevant information in the Microsoft Learn "
                          "documentation to answer that question."
            }
        chain = answer_prompt | _llm | StrOutputParser()
        answer = chain.invoke({
            "context": state["context"],
            "question": state["question"],
        })
        return {"answer": answer}

    # ------- Graph wiring -------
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
    """Call once at app startup. Only compiles the graph; no MCP fetch here."""
    _build_graph()


def answer_question(question: str) -> dict:
    if _graph is None:
        raise RuntimeError("Call initialize() before answer_question().")

    result = _graph.invoke({"question": question})
    return {
        "question": result["question"],
        "answer":   result["answer"],
        "sources": [
            {"title": d.metadata.get("title"), "url": d.metadata.get("url")}
            for d in result.get("docs", [])
        ],
    }