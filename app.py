from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from llm_utils import load_csv_context, ask_llm

app = FastAPI(title="IBM HR Attrition Chatbot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

df_context = load_csv_context()
templates = Jinja2Templates(directory="templates")

class QuestionRequest(BaseModel):
    question: str

@app.get("/")
def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/ask")
def ask_question(req: QuestionRequest):
    answer = ask_llm(req.question, df_context)
    return {"answer": answer}
