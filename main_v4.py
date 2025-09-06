import os
import argparse
import logging
import time
import numpy as np
import faiss
import subprocess
import pickle
import time
from tqdm import tqdm
from pypdf import PdfReader
from llama_cpp import Llama
import gradio as gr
from deep_translator import GoogleTranslator

# ---------------- Logging ----------------
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
# ---------------- Document Loading ----------------


def load_documents(folder):
    docs = []
    for root, _, files in os.walk(folder):
        author = os.path.basename(root)
        logging.info(f"Loading documents for {author}...")
        for file in files:
            path = os.path.join(root, file)
            if file.endswith(".pdf"):
                try:
                    reader = PdfReader(path)
                    text = ""
                    if reader.pages:  # ✅ ensure pages exist
                        for page in reader.pages:
                            try:
                                text += page.extract_text() or ""
                            except Exception as e:
                                logging.warning(f"Failed to extract text from page in {file}: {e}")
                    if text.strip():
                        docs.append((file, text, author))
                    else:
                        logging.warning(f"No extractable text in {file}, skipping.")
                except Exception as e:
                    logging.error(f"Could not read PDF {file}: {e}")
            elif file.endswith(".txt"):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        docs.append((file, f.read(), author))
                except Exception as e:
                    logging.error(f"Could not read TXT {file}: {e}")
    logging.info(f"Loaded {len(docs)} documents from {folder} for {author}")
    return docs

# ---------------- Embeddings ----------------
class LlamaEmbedder:
    def __init__(self, model_path, n_threads=4, n_ctx=2048):
        logging.info(f"Initializing embedding model from {model_path}...")
        self.client = Llama(
            model_path=model_path,
            embedding=True,
            n_threads=n_threads,
            n_ctx=n_ctx,
            n_gpu_layers=60  # Use full GPU for embeddings
        )
    def embed(self, texts):
        vecs = []
        for t in texts:
            out = self.client.embed([t])
            if isinstance(out, dict):
                # Old OpenAI-style format
                if "data" in out and isinstance(out["data"], list):
                    vecs.append(np.array(out["data"][0]["embedding"], dtype="float32"))
                elif "embedding" in out:
                    vecs.append(np.array(out["embedding"], dtype="float32"))
                else:
                    raise ValueError(f"Unexpected embedding dict format: {out}")
            elif isinstance(out, list):
                # New llama-cpp-python format
                vecs.append(np.array(out[0], dtype="float32"))
            else:
                raise TypeError(f"Unexpected embedding output type: {type(out)}")
                # ✅ Return as 2D NumPy array instead of list
        return np.vstack(vecs).astype("float32")
    # ---------------- LLM Answer Generation ----------------
def build_or_load_index(docs, embedder, cache_path="faiss_store.pkl", chunk_size=500, overlap=50):
    if os.path.exists(cache_path):
        logging.info("Loading cached FAISS index...")
        with open(cache_path, "rb") as f:
            index, meta, texts = pickle.load(f)
        return index, meta, texts
    logging.info("Building new FAISS index...")
    texts, meta = [], []
    for name, doc, author in docs:
        words = doc.split()
        for i in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[i:i + chunk_size])
            texts.append(chunk)
            # ✅ Metadata includes author (from folder) + source file
            meta.append({"author": author, "source": name})
    embs = embedder.embed(texts)
    faiss.normalize_L2(embs)
    index = faiss.IndexFlatL2(embs.shape[1])
    index.add(embs)
    with open(cache_path, "wb") as f:
        pickle.dump((index, meta, texts), f)
    return index, meta, texts



def gradio_answer(question, author, history):
    if history is None:
        history = []

    # Add user question
    history.append([question, "Answering based on books by "])

    # Refine question
    prompt_question = (
            question

    )

    # Embed
    q_emb = embedder.embed([prompt_question])
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, k=10)

    # Collect sources
    sources = []
    for i in I[0]:
        if author == "ALL" or (author and meta[i]["author"].lower() == author.lower()):
            sources.append(meta[i]["author"])
    if sources:
        history[-1][1] += author + "\n"
        logging.info("Found matches")
    else:
        history[-1][1] = f"No text found for author: {author}. Using general context.\n\n"
        #history[-1][1] += "\n".join([f"Source={meta[i]['source']}" for i in I[0]]) + "\n"

    yield history, history  # return chatbot + state

    # Build context
   # context = f"  Question: {prompt_question}\nContext: {str([texts[i] for i in I[0]])[:2048]}\nAnswer:"
    context = f"""
You are a wise and compassionate spiritual guide. 
Your role is to answer the user’s question based on the provided context from sacred or philosophical texts.

Instructions for your response:
1. Ground your answer in the given context, integrating its wisdom naturally.  
2. Provide a complete, well-rounded explanation, around 200 words.  
3. If the context is about compassion, respond warmly and empathetically.  
   If the context is about knowledge, respond with clarity and depth.  
4. Always inspire the reader — leave them with hope, strength, or a deeper perspective.  
5. Use simple, graceful language that is easy to follow.  
6. Do not merely summarize the context; weave it into a meaningful, life-affirming answer.   

Context: {str([texts[i] for i in I[0]])[:2048]}

Question: {prompt_question}

Answer:
"""

    start_time = time.time()

    buffer = ""   # temporary buffer for collected tokens
    word_count = 0

    # Stream tokens
    for output in llm(context, max_tokens=512, stop=["</s>", "###"], stream=True):
        token = output["choices"][0]["text"]
        history[-1][1] += token
        yield history, history

        # Yield only when buffer has >= 5 words
        if word_count >= 5:
            history[-1][1] += buffer
            yield history, history
            buffer = ""  # reset buffer

    if buffer.strip():
        history[-1][1] += buffer
    yield history, history

    elapsed = time.time() - start_time
    history[-1][1] += f"\n\n⏱️ Time taken: {elapsed:.2f} sec"



    yield history, history






def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", type=str, required=True)
    parser.add_argument("--llm_model", default ="/home/namaskaram/IdeaProjects/text-generation-webui/user_data/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf", type=str,  help="Path to LLM GGUF model")
    parser.add_argument("--embed_model", default ="/home/namaskaram/IdeaProjects/text-generation-webui/user_data/models/nomic-embed-text-v1.5.Q4_0.gguf", type=str,  help="Path to embedding GGUF model")
    parser.add_argument("--gpu_count", default =60, type=int,  help="count of gpus")
    args = parser.parse_args()
    global embedder, index, texts, llm , meta
    if not os.path.exists("faiss_store.pkl"):
        docs = load_documents(args.docs)
    else:
        docs = None
    t1 = time.time()
    embedder = LlamaEmbedder(args.embed_model)
    index, meta, texts = build_or_load_index(docs, embedder)
    # ✅ Generate author list from cached metadata
    authors = sorted(set(m["author"] for m in meta))
    logging.info(f"Index built/loaded in {time.time() - t1:.2f}s")
    logging.info("Initializing main LLM...")
    llm = Llama(
        model_path=args.llm_model,
        n_ctx=2048,# smaller context saves VRAM
        n_gpu_layers=args.gpu_count,
        n_batch=2048,  # ✅ bigger batch speeds up inference
        use_mlock=True,  # lock into RAM, faster
        use_mmap=True # memory map model file
    )
    with gr.Blocks() as demo:
        chatbot = gr.Chatbot(label="Conversation", height=400)
        with gr.Row():
            question = gr.Textbox(label="Question", scale=4)
            author = gr.Dropdown(choices=["ALL"] + authors, label="Author", value="ALL", scale=1)
        state = gr.State([])

        submit = gr.Button("Ask", variant="primary")
        clear = gr.Button("Clear Chat")

        submit.click(
           fn=gradio_answer,
           inputs=[question, author, state],
           outputs=[chatbot, state]
       )

        clear.click(lambda: ([], []), None, [chatbot, state])

    demo.launch()

if __name__ == "__main__":
    main()
