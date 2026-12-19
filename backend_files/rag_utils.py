
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store.
# k defaults to 10 to match the retrieval depth selected during offline
# evaluation. The embedding model caps chunks at 128 tokens, so a wide policy
# table spans three or four chunks and a shallower retrieval returns fragments
# of an answer rather than the answer itself.
def retrieve(query: str, k: int = 10, vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]


# Define the generation function that prompts the LLM with retrieved context.
# This is the same prompt used in the offline evaluation, so the deployed
# service behaves like the system that was measured.
def generate(query, retrieved_chunks, model) -> str:

    prompt = f"""
    You are an assistant helping AuroraStay Hotels staff answer guest questions
    using the hotel's internal policy documents.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use only information explicitly supported by the retrieved policy information.
    2. Do not use outside knowledge or general assumptions about how hotels usually operate.
    3. Many policies are property-specific, and property codes abbreviate the city:
       ASH-ATL is Atlanta, ASH-BOS is Boston, ASH-CHI is Chicago, ASH-DEN is Denver,
       ASH-MIA is Miami. When the guest names a city or a property, use only the row
       for that property, matching the city to its code. If the retrieved context has
       no row for the property the guest named, say that you do not have that
       property's information. Never give another property's fee, time, or rule in
       its place, even when a similar row is present and even when only one property
       appears in the context.
    4. The retrieved context may contain fragments of tables without their header row.
       Infer a column's meaning only when the value itself makes it unambiguous, and
       say so if it does not.
    5. Include the conditions, exceptions, and limits that apply. A fee with a cap, a
       deadline with a local time zone, or a rule with a service-animal exception is
       incomplete without them.
    6. Answer the specific question asked and leave out unrelated policy detail.
    7. Keep the answer concise and in plain language a staff member can read to a guest.
    8. Do not invent fees, deadlines, amounts, room types, or property names.
    9. If the retrieved information is insufficient, say:
       "The available policy documents do not contain enough information to answer this question."
       If the retrieved information conflicts, state the conflict rather than choosing one side.

    Answer:
    """

    return model.invoke(prompt)


# Define the full RAG pipeline combining retrieval and generation.
# The defaults mirror the evaluated configuration: k=10, temperature 0.0 and
# top_p 1.0 for reproducible answers, and a 512-token ceiling, which is ample
# for a staff-facing answer of a few sentences.
def rag(
    query: str,
    k: int = 10,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model. Credentials come from the environment so the
    # API key is never written into the image or the repository.
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k, vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
