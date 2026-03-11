import asyncio
from rag_eval.local_llm import get_local_llm
from langchain_core.messages import HumanMessage

async def test():
    llm = get_local_llm()
    print("Model loaded. Generating...")
    result = await llm.agenerate([[HumanMessage(content='Hello')]])
    print(result)

if __name__ == "__main__":
    asyncio.run(test())
