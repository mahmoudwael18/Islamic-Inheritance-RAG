
# Imports

import os
import cohere
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import gradio as gr


# COHERE API KEY

# ⚠️ في الإنتاج لا يُفضّل كتابة المفتاح مباشرة

os.environ["COHERE_API_KEY"] = "HhnA5URrqLawoB9Y6KdeJ0NLyvEDzC372PGG7vKb"

COHERE_API_KEY = os.getenv("COHERE_API_KEY")
if COHERE_API_KEY is None:
    raise ValueError("❌ COHERE_API_KEY not found")

co = cohere.Client(COHERE_API_KEY)


# Load Inheritance Data (Excel Files)

DATASET_PATH = "inheritance_data"

dfs = []

for i in range(1, 6):
    file_path = os.path.join(DATASET_PATH, f"{i}.xlsx")
    df = pd.read_excel(file_path)
    dfs.append(df)

    # Debug: التأكد من الأعمدة
    print(f"✅ Loaded {i}.xlsx | Columns:", list(df.columns))


# Prepare Texts for RAG

# دمج السؤال مع الإجابة في نص واحد
texts = []

for df in dfs:
    combined_texts = (
        df["Questions"].astype(str)
        + "\nAnswer:\n"
        + df["Answers"].astype(str)
    ).tolist()

    texts.extend(combined_texts)

print("✅ Total Q&A pairs loaded:", len(texts))
print("\n📝 Sample Text:\n", texts[0])



# Embeddings Model

# نموذج خفيف وسريع للـ Semantic Search
embedder = SentenceTransformer("paraphrase-MiniLM-L3-v2")

embeddings = embedder.encode(
    texts,
    convert_to_numpy=True,
    show_progress_bar=True
)

dimension = embeddings.shape[1]



# FAISS Vector Index

index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

print("✅ FAISS index created with", index.ntotal, "vectors")



# Retrieval Function

def retrieve_context(question, k=3):
    """
    Retrieves top-k most relevant Q&A texts
    based on semantic similarity
    """
    question_embedding = embedder.encode(
        [question],
        convert_to_numpy=True
    )

    distances, indices = index.search(question_embedding, k)

    retrieved_texts = [texts[i] for i in indices[0]]
    return "\n\n".join(retrieved_texts)



# Generation Function (LLM)

def generate_answer(question, context):
    """
    Generates a final answer using Cohere LLM
    constrained by retrieved context only
    """
    response = co.chat(
        model="command-a-03-2025",
        message=f"""
أنت خبير فقهي وحاسب متخصص في علم الفرائض والمواريث (Fara'id).

التزم بما يلي:
- اعتمد فقط على النص المرفق.
- اذكر أصحاب الفروض إن وجدوا.
- اذكر أصل المسألة إن أمكن.
- وضّح القسمة الحسابية بوضوح.
- استخدم العربية الفصحى الواضحة.

النص الفقهي:
{context}

السؤال:
{question}

الإجابة:
""",
        temperature=0.3,
        max_tokens=600
    )

    return response.text.strip()


# RAG Pipeline

def rag_pipeline(question):
    """
    Full RAG pipeline:
    Question -> Retrieval -> Generation
    """
    context = retrieve_context(question, k=3)
    answer = generate_answer(question, context)
    return answer



# Test the System

test_question = "A man dies leaving a wife and two sons. How is the inheritance divided?"

print("\n🧪 Test Question:")
print(test_question)

print("\n📌 Model Answer:")
print(rag_pipeline(test_question))


# Gradio Interface

interface = gr.Interface(
    fn=rag_pipeline,
    inputs=gr.Textbox(
        lines=2,
        placeholder="Enter your inheritance question here...",
        label="Inheritance Question"
    ),
    outputs=gr.Textbox(
        lines=12,
        label="Answer"
    ),
    title="Islamic Inheritance RAG System",
    description=(
        "This system answers Islamic inheritance (Fara'id) questions "
        "based only on provided fiqh documents using RAG architecture."
    )
)

interface.launch()
