# recipes_data.py
import uvicorn
from fastapi import FastAPI, Request, Form
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import numpy as np
from typing import List
from recipes_data import RECIPES

app = FastAPI(title="Local Recipe Chatbot API")

# Try to import sentence-transformers and transformers
try:
    from sentence_transformers import SentenceTransformer
    sbert = SentenceTransformer('all-MiniLM-L6-v2')  # small and fast
except Exception as e:
    sbert = None
    print("Warning: sentence-transformers not available:", e)

# Optional: small generator for nicer textual answers
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    # We'll try to use distilgpt2 (small) for local generation
    gen_tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
    gen_model = AutoModelForCausalLM.from_pretrained("distilgpt2")
    generator = pipeline("text-generation", model=gen_model, tokenizer=gen_tokenizer, device=-1)
except Exception as e:
    generator = None
    print("Warning: text-generation pipeline not available:", e)

# Precompute embeddings for recipes (title + ingredients + steps)
if sbert is not None:
    recipe_texts = [r["title"] + " . Ingredients: " + ", ".join(r["ingredients"]) + " . Steps: " + r["steps"] for r in RECIPES]
    recipe_embeddings = sbert.encode(recipe_texts, convert_to_tensor=False)
else:
    recipe_texts = [r["title"] + " . Ingredients: " + ", ".join(r["ingredients"]) for r in RECIPES]
    recipe_embeddings = None

def cosine(a, b):
    a = np.array(a); b = np.array(b)
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b)/denom)

class QueryIn(BaseModel):
    ingredients: str
    top_k: int = 3

@app.get("/", response_class=HTMLResponse)
def root():
    # Serve the static chat UI
    return FileResponse("static/index.html")

@app.post("/api/query")
async def query_api(payload: QueryIn):
    ingredients = payload.ingredients.strip()
    top_k = payload.top_k or 3
    # Build query string
    if sbert is not None:
        q_emb = sbert.encode([ingredients], convert_to_tensor=False)[0]
        scores = []
        for rec, emb in zip(RECIPES, recipe_embeddings):
            sc = cosine(q_emb, emb)
            scores.append((rec, sc))
        scores_sorted = sorted(scores, key=lambda x: x[1], reverse=True)[:top_k]
        results = []
        for rec, score in scores_sorted:
            results.append({
                "id": rec["id"],
                "title": rec["title"],
                "ingredients": rec["ingredients"],
                "steps": rec["steps"],
                "score": float(score)
            })
    else:
        # Fallback: simple ingredient match count
        q_tokens = set([t.strip().lower() for t in ingredients.split(",") if t.strip()])
        results = []
        for rec in RECIPES:
            rec_ing = set([i.lower() for i in rec["ingredients"]])
            match_count = len(q_tokens & rec_ing)
            # normalize by total rec ingredients
            score = match_count / (len(rec_ing) + 1e-9)
            results.append((rec, score))
        results = sorted(results, key=lambda x: x[1], reverse=True)[:top_k]
        results = [{
            "id": r[0]["id"],
            "title": r[0]["title"],
            "ingredients": r[0]["ingredients"],
            "steps": r[0]["steps"],
            "score": float(r[1])
        } for r in results]

    # Optionally generate a friendly text using generator + the top recipe
    generated_text = None
    if generator is not None and len(results) > 0:
        top = results[0]
        prompt = f"User ingredients: {ingredients}\nRecommend recipe: {top['title']}. Ingredients: {', '.join(top['ingredients'])}. Steps: {top['steps']}\nNow provide a friendly short reply as a cooking assistant:"
        try:
            gen = generator(prompt, max_length=150, num_return_sequences=1)
            generated_text = gen[0]["generated_text"].split("Now provide a friendly short reply as a cooking assistant:")[-1].strip()
        except Exception as e:
            generated_text = None

    return JSONResponse({"query": ingredients, "results": results, "generated_text": generated_text})

# Mount static files for index.html and assets
app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    uvicorn.run("recipes_api:app", host="0.0.0.0", port=8000, reload=False)


def RECIPES():
    return None