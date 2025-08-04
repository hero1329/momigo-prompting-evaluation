import os
from openai import OpenAI
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from llama_index.core import VectorStoreIndex
from llama_index.core import Settings
from llama_index.core.prompts import RichPromptTemplate
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.readers.github import GithubRepositoryReader, GithubClient

from dotenv import load_dotenv

from pydantic import BaseModel

load_dotenv()

Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")

client = OpenAI()
embedding_function = OpenAIEmbeddingFunction(
    api_key=os.getenv("OPENAI_API_KEY"), model_name="text-embedding-3-small"
)
# Định vị đường dẫn tuyệt đối đến file Markdown
current_dir = os.path.dirname(__file__)
prompt_path = os.path.join(current_dir, "data", "WELLCOME_PRENATAL.md")


# @workflow()
def query_rag(prompt_template: str, question: dict):
    """
    Tìm kiếm tài liệu liên quan và sinh câu trả lời dựa trên prompt_template đã format.
    - question: dict có 2 key: CHILD_AGE, USER_STAGE
    - prompt_template: có thể chứa {CHILD_AGE}, {USER_STAGE}
    """

    # Format prompt từ template
    formatted_prompt = prompt_template.format(
        CHILD_AGE=question.get("CHILD_AGE", ""),
        USER_STAGE=question.get("USER_STAGE", "")
    )

    response = client.chat.completions.create(
        model="gpt-4.1-nano",
        messages=[{"role": "user", "content": formatted_prompt}],
    )

    return response.choices[0].message.content

