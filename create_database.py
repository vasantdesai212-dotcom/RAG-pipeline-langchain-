# load document 
# split into chunks 
# create embeddings 
# store into chroma 

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
load_dotenv()

data = PyPDFLoader("The Millionaire Fastlane.pdf")
docs = data.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000
)

chunks = splitter.split_documents(docs)


embedding_model = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    documents= chunks,
    embedding= embedding_model,
    persist_directory= "chroma__db",
    collection_name= "law_powers"
)

print("Database path:", vectorstore._persist_directory)
print("Collection:", vectorstore._collection.name)
print("Stored chunks:", vectorstore._collection.count())