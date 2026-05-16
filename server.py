from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

def assemble_context(documents):
    combined_text = "\n\n".join([doc.page_content for doc in documents])
    return combined_text

loader = PyPDFLoader("data/Introduction-to-Agents.pdf")

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

documents = loader.load_and_split(splitter)

embeddings = HuggingFaceEndpointEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

vector_store = FAISS.from_documents(documents, embeddings)

# result = vector_store.similarity_search("What is the main topic of the document?", k=2)

# print(result)

retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 10})

model = ChatOllama(model="gpt-oss:120b-cloud") #ChatGoogleGenerativeAI(model="gemini-2.5-flash")

parser = StrOutputParser()

prompt = PromptTemplate(
    template="""
    You are a useful AI assistant that helps people find information from the ebooks.
    Use the following context to answer the user query. If the context is not relevant to answer the query, politely say 
    that you don't know.
    
    # Context: {context}
    # Query: {query}
    """,
    input_variables=["context", "query"]
)

# input => retriever => context assembly => stringOutputParser => (merger) => output
# input => (merger) => model => output

retrieval_chain = RunnableParallel({
    "context": retriever | RunnableLambda(assemble_context) | parser,
    "query": RunnablePassthrough()
})

chain = retrieval_chain | prompt | model | parser

while True:
    query = input("Enter your query: ")
    if( query.lower() in ["exit", "quit"]):
        break
    
    result = chain.invoke(query)
    print("bot: ", result)