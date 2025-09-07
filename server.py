from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, util

app = FastAPI()

# Ngarko modelin vetëm një herë
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

class InputData(BaseModel):
    source_sentence: str
    sentences: list[str]

@app.post("/similarity")
def get_similarity(data: InputData):
    # Merr embeddings
    source_emb = model.encode(data.source_sentence, convert_to_tensor=True)
    targets_emb = model.encode(data.sentences, convert_to_tensor=True)

    # Llogarit cosine similarity
    scores = util.cos_sim(source_emb, targets_emb).cpu().tolist()[0]

    return {"scores": scores}


