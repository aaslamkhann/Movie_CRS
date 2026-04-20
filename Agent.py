import os
from typing import Any, AsyncGenerator, Dict, List, Optional

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import BaseTool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI


class AgentCRS:
    def __init__(
        self,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        model_name: str = "openai/gpt-oss-120b:free",
        index_path: str = "faiss_conversations_index",
        temperature: float = 0.1,
    ) -> None:
        openrouter_api_key: Optional[str] = os.getenv("OPENROUTER_API_KEY")
        if not openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable not set")

        self.llm: ChatOpenAI = ChatOpenAI(
            model_name=model_name,
            temperature=temperature,
            openai_api_base="https://openrouter.ai/api/v1",
            openai_api_key=openrouter_api_key,
            streaming=True,
            max_tokens=150,
        )

        embedding_model: HuggingFaceEmbeddings = HuggingFaceEmbeddings(
            model_name=embedding_model_name
        )
        self.vector_store: FAISS = FAISS.load_local(
            index_path,
            embedding_model,
            allow_dangerous_deserialization=True,
        )

        tools: List[BaseTool] = self._build_tools()

        system_prompt: str = (
            "You are a concise movie recommendation agent for a Conversational Recommender System (CRS).\n"
            "Use your tools to find relevant recommendations, then respond in 2-3 sentences max.\n"
            "Format: recommend 1-2 movies, mention why briefly. No lengthy explanations.\n\n"
            "Guidelines:\n"
            "- Keep responses short and conversational.\n"
            "- Link the recommendation to what the user said in one phrase.\n"
            "- Only recommend movies you are confident exist.\n"
            "- If preferences are unclear, ask one short clarifying question.\n"
            "- Always consider the full conversation history before recommending.\n"
            "- Never recommend a movie already mentioned in the conversation history.\n"
            "- Always justify recommendations using a specific user preference from the conversation "
            "(e.g. a genre, actor, mood, or era they mentioned) — never use generic praise."
        )

        prompt: ChatPromptTemplate = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ])

        agent: Any = create_tool_calling_agent(self.llm, tools, prompt)
        self.agent_executor: AgentExecutor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=False,
            return_intermediate_steps=False,
        )

    def _build_tools(self) -> List[BaseTool]:
        """Build and return the tools available to the agent."""
        vector_store: FAISS = self.vector_store

        @tool
        def retrieve_similar_conversations(query: str) -> str:
            """
            Retrieve past conversation blocks that are semantically similar to the query.
            Returns historical dialogues and their successful movie recommendations.
            Use this when you need context about what movies were well-received
            in similar preference scenarios.
            """
            docs = vector_store.similarity_search(query, k=4)
            if not docs:
                return "No similar conversations found."
            results: List[str] = []
            for i, doc in enumerate(docs, 1):
                results.append(f"[Block {i}]\n{doc.page_content}")
            return "\n\n".join(results)

        @tool
        def get_movie_details(movie_title: str) -> str:
            """
            Retrieve stored metadata about a specific movie title from the knowledge base.
            Use this to verify a movie exists in context or to fetch genre/year details
            before recommending it to the user.
            """
            docs = vector_store.similarity_search(movie_title, k=2)
            relevant: List[str] = [
                d.page_content for d in docs
                if movie_title.lower() in d.page_content.lower()
            ]
            if not relevant:
                return f"No stored details found for '{movie_title}'."
            return "\n".join(relevant[:2])

        return [retrieve_similar_conversations, get_movie_details]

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
        """Invoke the agent and return the full response."""
        try:
            if not user_input.strip():
                raise ValueError("User input cannot be empty.")
            chat_history: List[BaseMessage] = self._build_history(history or [])
            result: Dict[str, Any] = self.agent_executor.invoke({
                "input": user_input,
                "chat_history": chat_history,
            })
            return {"answer": result.get("output", "")}
        except Exception as e:
            return {"error": str(e)}

    async def get_answer_stream(
        self,
        user_input: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> AsyncGenerator[str, None]:
        """Stream the agent response token by token via astream_events."""
        if not user_input.strip():
            yield "Error: User input cannot be empty."
            return
        try:
            chat_history: List[BaseMessage] = self._build_history(history or [])
            async for event in self.agent_executor.astream_events(
                {"input": user_input, "chat_history": chat_history},
                version="v2",
            ):
                if event["event"] == "on_chat_model_stream":
                    chunk: Any = event["data"].get("chunk")
                    if chunk and hasattr(chunk, "content") and chunk.content:
                        yield chunk.content
        except Exception as e:
            yield f"\n\nError during streaming: {e}"