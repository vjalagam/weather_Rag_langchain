import os
import asyncio
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

llm = ChatOpenAI(
    model='deepseek-chat',
    openai_api_key=DEEPSEEK_API_KEY,
    openai_api_base='https://api.deepseek.com/v1',
    max_tokens=1024
)

async def test_llm():
    print("Testing DeepSeek LLM invocation...")
    msg = HumanMessage(content="Give me a weather report for Mooresville,US. Mention temperature and description. Include humidity.")
    try:
        response = llm.invoke([msg])
        print("✅ Success!")
        print(f"Response: {response.content}")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    asyncio.run(test_llm())
