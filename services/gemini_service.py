from google import genai
from core.config import settings
import numpy as np
import faiss


client = genai.Client(api_key=settings.GEMINI_API_KEY)


def ask_ai(prompt: str):
    response = client.models.generate_content(
        model=settings.GEMINI_MODEL, contents=prompt
    )

    return response.text


documents = [
    "To track your Amazon order, log into your account, go to 'Your Orders,' and click 'Track Package' for real-time updates.",
    "Amazon's return policy allows most items to be returned within 30 days of delivery for a full refund, provided they are in new condition with original packaging and accessories.",
    "To return an Amazon order, initiate a return through 'Your Orders,' ship the item back, and receive a refund once processed.",
    "To contact Amazon customer service, use the 'Help' section on the website or app to chat, call, or email support.",
    "Amazon Prime members receive free two-day shipping, exclusive deals, and access to Prime Video and Music.",
    "If your Amazon package is delayed, check the estimated delivery date in 'Your Orders' or contact customer service for assistance.",
    "To cancel an Amazon order, go to 'Your Orders,' select the order, and click 'Cancel Items' if it hasn't shipped yet.",
    "To purchase an Amazon gift card, visit the Amazon website, navigate to 'Gift Cards,' select a design and amount, add to cart, and complete the purchase at checkout; the gift card can be redeemed for eligible products.",
    "To update your Amazon payment method, go to 'Your Account,' select 'Your Payments,' and add or edit your card details.",
    "To log into your Amazon account, go to the Amazon website or app, click 'Sign In,' and enter your email or phone number and password.",
]


doc_embeddings = []

for doc in documents:
    response = client.models.embed_content(model=settings.EMBEDDING_MODEL, contents=doc)

    doc_embeddings.append(response.embeddings[0].values)

doc_embeddings = np.array(doc_embeddings).astype("float32")

faiss.normalize_L2(doc_embeddings)
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(doc_embeddings)


def rag_answer(query: str, top_k: int = 1, threshold: float = 0.3):
    response = client.models.embed_content(
        model=settings.EMBEDDING_MODEL,
        contents=query,
    )

    query_embedding = np.array([response.embeddings[0].values]).astype("float32")

    faiss.normalize_L2(query_embedding)

    distances, indices = index.search(
        query_embedding,
        top_k,
    )

    similarity = distances[0][0]

    if similarity < threshold:
        return (
            None,
            "Sorry, I couldn't find a relevant document.",
        )

    retrieved_doc = documents[indices[0][0]]

    prompt = f"""

Answer ONLY based on the provided context.


Context:

{retrieved_doc}


Question:

{query}

Instruction:
- Be accurate
- Do not invent information
- Do not use bullet points or numbering
- Include all relevant details from context
"""

    answer = ask_ai(prompt)

    return retrieved_doc, answer


# for model in client.models.list():
#     print(model.name)
