import os
from dotenv import load_dotenv
import google.generativeai as genai
from milestone1_index_and_query import query_index

load_dotenv()

# --- Gemini setup ---
API_KEY = os.getenv("GEMINI_API_KEY")
if API_KEY:
    genai.configure(api_key=API_KEY)
    GEMINI_AVAILABLE = True
else:
    GEMINI_AVAILABLE = False


def call_gemini(prompt: str) -> str:
    if not GEMINI_AVAILABLE:
        return "[Gemini unavailable] " + prompt
    model = genai.GenerativeModel("gemini-pro")
    response = model.generate_content(prompt)
    return response.text


def router(query: str) -> str:
    """Decide if query is about courses or general knowledge"""
    course_keywords = ["course", "class", "credit", "semester", "department", "faculty", "university"]
    if any(kw in query.lower() for kw in course_keywords):
        return "retriever"
    return "web"


def run_agent(query: str) -> dict:
    tool = router(query)

    if tool == "retriever":
        context_pairs = query_index(query, k=3)
        context_text = "\n\n".join([f"({src}) {chunk}" for chunk, src in context_pairs])
        answer = call_gemini(f"Answer using this context:\n{context_text}\n\nQ: {query}\nA:")
        return {
            "answer": answer,
            "source_tool": "retriever",
            "retrieved_context": [{"source": src, "chunk": chunk} for chunk, src in context_pairs]
        }

    elif tool == "web":
        answer = call_gemini(f"General knowledge query:\nQ: {query}\nA:")
        return {"answer": answer, "source_tool": "web", "retrieved_context": []}
