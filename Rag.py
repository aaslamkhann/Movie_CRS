import os
from typing import Any, AsyncGenerator, Dict, List, Optional

from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI


class Rag:
    def __init__(
        self,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        model_name: str = "openai/gpt-oss-120b:free",
        index_path: str = "faiss_conversations_index",
        temperature: float = 0.1,
    ) -> None:
        try:
            self.embedding_model: HuggingFaceEmbeddings = HuggingFaceEmbeddings(
                model_name=embedding_model_name
            )

            openrouter_api_key: Optional[str] = os.getenv("OPENROUTER_API_KEY")
            if not openrouter_api_key:
                raise ValueError("OPENROUTER_API_KEY environment variable not set")

            self.llm: ChatOpenAI = ChatOpenAI(
                model_name=model_name,
                temperature=temperature,
                openai_api_base="https://openrouter.ai/api/v1",
                openai_api_key=openrouter_api_key,
                streaming=True,
                max_tokens=200,
            )

            self.vector_store: FAISS = FAISS.load_local(
                index_path,
                self.embedding_model,
                allow_dangerous_deserialization=True,
            )

            system_prompt: str = (
                "You are a friendly movie recommendation assistant.\n"
                "Keep all responses SHORT — 2 to 4 sentences max.\n"
                "Recommend 1 or 2 movies per turn, briefly explain why, and ask a follow-up question.\n"
                "Do not list bullet points or long descriptions.\n"
                "Always consider the full conversation history before recommending.\n"
                "Never recommend a movie already mentioned in the conversation history.\n"
                "Always justify recommendations using a specific user preference from the conversation "
                "(e.g. a genre, actor, mood, or era they mentioned) — never use generic praise.\n"
                "Use the historical context below only to inform your suggestions — never mention it directly.\n\n"
                "Context:\n{context}"
            )

            self.retrieval_qa_chat_prompt: ChatPromptTemplate = (
                ChatPromptTemplate.from_messages([
                    ("system", system_prompt),
                    MessagesPlaceholder("chat_history"),
                    ("human", "{input}"),
                ])
            )

            self.combine_docs_chain: Runnable = create_stuff_documents_chain(
                self.llm, self.retrieval_qa_chat_prompt
            )
            self.qa_chain: Runnable = create_retrieval_chain(
                self.vector_store.as_retriever(), self.combine_docs_chain
            )

        except Exception as e:
            raise RuntimeError(f"Error initializing Rag class: {e}")

    @staticmethod
    def _build_history(history: List[Dict[str, str]]) -> List[BaseMessage]:
        """Convert raw history dicts to LangChain message objects."""
        messages: List[BaseMessage] = []
        for turn in history:
            role: str = turn.get("role", "")
            content: str = turn.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))
        return messages

    def get_answer(
        self,
        user_input: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Invoke the RAG chain and return the full response."""
        try:
            if not user_input.strip():
                raise ValueError("User input cannot be empty.")
            return self.qa_chain.invoke({
                "input": user_input,
                "chat_history": self._build_history(history or []),
            })
        except Exception as e:
            return {"error": str(e)}

    async def get_answer_stream(
        self,
        user_input: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> AsyncGenerator[str, None]:
        """Stream the RAG chain response token by token."""
        if not user_input.strip():
            yield "Error: User input cannot be empty."
            return
        try:
            async for chunk in self.qa_chain.astream({
                "input": user_input,
                "chat_history": self._build_history(history or []),
            }):
                if "answer" in chunk:
                    yield chunk["answer"]
        except Exception as e:
            yield f"\n\nError during streaming generation: {e}"