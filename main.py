from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openrouter import ChatOpenRouter
from langchain_core.prompts import ChatPromptTemplate
from rich import print 
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

embedding_model = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma(
    persist_directory="chroma__db",
    embedding_function= embedding_model,
    collection_name= "law_powers"
)

retriever = vectorstore.as_retriever(
    search_type = "mmr",
    search_kwargs = {"k":6}
)

llm = ChatOpenRouter(model = "nvidia/nemotron-3.5-super-vl:free")

#prompt_template

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", """ 1. You are a book summarizer AI assistant.
        2. You would be provided with the context,
        3. all you have to do is look at the query and craft the output only based on the context.
        4. you are only supposed to give a polished answer,
        5. the user is not intrested to know what you did behind,
        6. your whole thought process must be hidden
        7. You are not allowed to touch anything outside the context,
        8. and you are not allowed to hallucinate, 
        9. and you are not allowed to give irrelevant answers. 
        10. You are not supposed to give blank answer
        11. answer must be easy to understand and explanatory
        12. explain in detail
          """
        ),
        ("human","context:{context}      question:{question}")
    ]
)

print("RAG system built")
print("type '0' to exit")
while True:
    query = input("you: ")
    if query.strip() == "0":
        break

    docs = retriever.invoke(query)

    context = "\n\n".join([doc.page_content for doc in docs])


    final_prompt = prompt.invoke({
        "context":context,
        "question": query
    })

    response = llm.invoke(final_prompt)

    parser = StrOutputParser()

    final_output = parser.parse(response.content)

    print(f"AI: {final_output}")
