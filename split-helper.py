from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import OllamaChat
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

class SplitConfig(BaseModel):
    chunk_size: int = Field(description="The size of each text chunk")
    chunk_overlap: int = Field(description="The overlap size between text chunks")

model = OllamaChat(model="gpt-oss:120b-cloud") # ChatGoogleGenerativeAI(model="gemini-2.5-flash")

parser = PydanticOutputParser(pydantic_object=SplitConfig)

prompt = PromptTemplate(
    template="""
    You are a helpful assistent that helps the system decide what is the best chunk_size and chunk_overlap
    for the given amount of text.
    
    # Text Size = {text_size}
    # Text Splitter: {splitter}
    # Format_Instructions : {format_instructions}
    """,
    input_variables=["text_size", "splitter"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()}
)

chain = prompt | model | parser

result = chain.invoke({"text_size": 4500, "splitter": "RecursiveCharacterTextSplitter"})

print(result.chunk_size, result.chunk_overlap)