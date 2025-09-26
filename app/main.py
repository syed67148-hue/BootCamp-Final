from fastapi import FastAPI
from pydantic import BaseModel
from agent_graph import run_agent

# Create FastAPI app
app = FastAPI(
    title="FMM Course Chatbot",
    description="A simple chatbot using Gemini + RAG on multiple university PDFs",
    version="1.0.0"
)

# Pydantic models
class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    answer: str
    source_tool: str
    retrieved_context: list


# --- Routes ---
@app.get("/")
def root():
    return {"message": "Welcome to FMM Chatbot API. Use POST /chat to ask questions."}


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/chat", response_model=QueryResponse)
def chat(req: QueryRequest):
    result = run_agent(req.query)
    return QueryResponse(**result)
