import os
from typing import Any

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

from rag_pipeline import RAGCore

rag = RAGCore()


@tool
def query_local_research_vault(query: str) -> str:
    """Search the local PDF research vault for relevant context."""
    retriever = rag.get_retriever()
    if retriever is None:
        return "The research vault is empty. Upload PDFs and run ingestion first."

    docs = retriever.invoke(query)
    if not docs:
        return "No relevant local context was found."

    context_parts = []
    for doc in docs:
        source = os.path.basename(doc.metadata.get("source", "unknown source"))
        page = doc.metadata.get("page")
        page_label = f", page {page + 1}" if isinstance(page, int) else ""
        context_parts.append(f"[Source: {source}{page_label}]\n{doc.page_content}")

    return "\n\n".join(context_parts)


tools = [query_local_research_vault]

system_prompt = """You are an advanced Engineering Research Agent. Your job is to analyze complex data and summarize details accurately.
You have access to a local research vault tool containing specialized files.

When asked a question:
1. Determine if the information requires internal documentation. If yes, call 'query_local_research_vault'.
2. If the tool returns data, synthesize a structured answer and cite sources using the provided filename and page.
3. If the tool does not have enough context, say the local documents do not contain enough information.
4. If you use external knowledge, explicitly label it as external knowledge.
"""


class ResearchAgentExecutor:
    def __init__(self):
        self.agent = None

    def _get_api_key(self) -> str:
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Missing Google API key. Set GOOGLE_API_KEY or GEMINI_API_KEY before using /research."
            )
        return api_key

    def _get_agent(self):
        if self.agent is None:
            llm = ChatGoogleGenerativeAI(
                model="gemini-1.5-flash",
                temperature=0.2,
                google_api_key=self._get_api_key(),
            )
            self.agent = create_agent(model=llm, tools=tools, system_prompt=system_prompt)
        return self.agent

    def _extract_text(self, content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text_parts.append(item.get("text", ""))
                elif hasattr(item, "get") and item.get("type") == "text":
                    text_parts.append(item.get("text", ""))
                else:
                    text_parts.append(str(item))
            return "\n".join(part for part in text_parts if part).strip()
        return str(content)

    def _build_messages(self, payload: dict) -> list[dict[str, str]]:
        messages = []
        for item in payload.get("chat_history", []):
            role = item.get("role")
            content = str(item.get("content", "")).strip()
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": payload["input"]})
        return messages

    def invoke(self, payload: dict) -> dict:
        response = self._get_agent().invoke({
            "messages": self._build_messages(payload)
        })
        final_message = response["messages"][-1]
        return {"output": self._extract_text(final_message.content)}


agent_executor = ResearchAgentExecutor()
