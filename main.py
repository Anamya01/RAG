from langchain_qdrant import QdrantVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from openai import OpenAI
import os 
load_dotenv()
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url=os.getenv("GROQ_BASE_URL")
)

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    task_type="retrieval_document"
)

vector_db = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    url="http://localhost:6333",
    collection_name="my_documents"
)

user_query = input("Ask something :")


search_results = vector_db.similarity_search(query=user_query)
context = "\n\n\n".join(
    [
        f"Page Content: {result.page_content}\n"
        f"Page Number: {result.metadata['page_label']}\n"
        f"File Location: {result.metadata['source']}"
        for result in search_results
    ]
)

SYSTEM_PROMPT = f'''
    You are an helpful assistant that excels in finding the relevent information using the given context and provide it
    to the user.

    CONTEXT:
    {context}
'''


repsonse = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role" : "system", "content" : SYSTEM_PROMPT},
                {"role" : "user", "content" : user_query}
            ]
    )

print(f"{repsonse}")