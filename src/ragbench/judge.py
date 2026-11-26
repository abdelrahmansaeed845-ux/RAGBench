from dotenv import load_dotenv
from deepeval.models import DeepEvalBaseLLM
from langchain_groq import ChatGroq

load_dotenv()


class JudgeModel(DeepEvalBaseLLM):
    """Lets DeepEval use a Groq model as the judge."""

    def __init__(self, model_name: str, api_key: str = None):
        self.model_name = model_name

        self.llm = ChatGroq(
            model =  model_name, 
            temperature =  0, 
            max_retries =  2,
            api_key = api_key
        )

    def load_model(self):
        return self.llm

    def generate(self, prompt: str, schema=None) -> str:
        return self.llm.invoke(prompt).content

    async def a_generate(self, prompt: str, schema=None) -> str:
        response = await self.llm.ainvoke(prompt)
        return response.content

    def get_model_name(self) -> str:
        return self.model_name