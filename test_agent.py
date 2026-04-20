import asyncio
import httpx

AGENT_URL = "http://localhost:8000/agent"



async def test_agent(user_input: str) -> None:
    payload = {"user_input": user_input, "history": []}
    async with httpx.AsyncClient(timeout=60) as client:
        async with client.stream("POST", AGENT_URL, json=payload) as response:
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    print(line[len("data: "):], end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(test_agent("I love sci-fi movies with time travel."))