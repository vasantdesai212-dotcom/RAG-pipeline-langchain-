"""
RAGAS Evaluation Script for the RAG Pipeline
Evaluates the main.py RAG pipeline using RAGAS metrics
"""

import os
import sys
from dotenv import load_dotenv
load_dotenv()

# Add the current directory to path to import from main
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    context_entity_recall,
    answer_similarity,
    answer_correctness,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from datasets import Dataset


def build_rag_pipeline():
    """Build the RAG pipeline using Groq with a model that has higher rate limits"""
    embedding_model = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

    vectorstore = Chroma(
        persist_directory="chroma__db",
        embedding_function=embedding_model,
        collection_name="law_powers"
    )

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 5}
    )

    # Use Groq with llama-3.3-70b-versatile which has higher rate limits
    llm = ChatGroq(model="qwen/qwen3.8-27b", temperature=0)

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful AI assistant.
          Use only the provided context to answer the questions.
          If the answer is not present in the context, say, "I could not find the answer in the document"."""),
        ("human", "context:{context}\n\nquestion:{question}")
    ])

    return retriever, llm, prompt


def run_rag_pipeline(retriever, llm, prompt, query):
    """Run a single query through the RAG pipeline"""
    docs = retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])

    final_prompt = prompt.invoke({
        "context": context,
        "question": query
    })

    response = llm.invoke(final_prompt)
    answer = response.content if hasattr(response, 'content') else str(response)

    # Extract retrieved contexts for RAGAS
    retrieved_contexts = [doc.page_content for doc in docs]

    return answer, retrieved_contexts


def main():
    print("Building RAG pipeline...")
    retriever, llm, prompt = build_rag_pipeline()
    print("RAG pipeline built successfully!")

    # Test questions relevant to "The 48 Laws of Power" (reduced to 4 to avoid rate limits)
    test_questions = [
        "According to the book, why should you never put too much trust in friends?",
        "What is the main idea behind Law 15: Crush your enemy totally?",
        "How does the book describe the importance of reputation?",
        "What does Law 28 mean by 'Enter action with boldness'?",
    ]

    # Ground truth answers (expected answers based on the book)
    ground_truth_answers = [
        "Friends can betray you more easily than enemies because they know your weaknesses. Former enemies can be more loyal since they have more to prove.",
        "Law 15: Crush your enemy totally. A partially crushed enemy will recover and seek revenge. Total destruction prevents future threats.",
        "Reputation is the cornerstone of power. Guard it with your life. A good reputation increases your presence and intimidates enemies.",
        "Law 28: Enter action with boldness. Timidity is dangerous. Boldness eliminates hesitation and creates momentum.",
    ]

    print(f"\nRunning {len(test_questions)} test queries through RAG pipeline...")

    answers = []
    retrieved_contexts_list = []

    for i, question in enumerate(test_questions):
        print(f"\nQuery {i+1}/{len(test_questions)}: {question[:60]}...")
        answer, contexts = run_rag_pipeline(retriever, llm, prompt, question)
        answers.append(answer)
        retrieved_contexts_list.append(contexts)
        print(f"Answer: {answer[:200]}...")
        print(f"Retrieved {len(contexts)} contexts")

    # Prepare dataset for RAGAS
    print("\nPreparing dataset for RAGAS evaluation...")

    data = {
        "question": test_questions,
        "answer": answers,
        "contexts": retrieved_contexts_list,
        "ground_truth": ground_truth_answers,
    }

    dataset = Dataset.from_dict(data)

    # Create a Groq LLM for RAGAS evaluation (using a model with higher rate limits)
    eval_llm = ChatGroq(model="qwen/qwen3.8-27b", temperature=0)
    ragas_llm = LangchainLLMWrapper(eval_llm)

    # Create HuggingFace embeddings for RAGAS (same as the RAG pipeline)
    eval_embeddings = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")
    ragas_embeddings = LangchainEmbeddingsWrapper(eval_embeddings)

    # Define metrics to evaluate with the Groq LLM (using fewer metrics to avoid rate limits)
    metrics = [
        faithfulness,
        answer_relevancy,
        context_recall,
    ]

    print("Running RAGAS evaluation with Groq LLM and HuggingFace embeddings...")
    results = evaluate(dataset, metrics=metrics, llm=ragas_llm, embeddings=ragas_embeddings)

    print("\n" + "="*60)
    print("RAGAS EVALUATION RESULTS")
    print("="*60)

    # Print results - EvaluationResult has a scores attribute
    print(results)

    print("\n" + "="*60)
    print("DETAILED RESULTS PER QUESTION")
    print("="*60)

    # Convert to pandas for detailed view
    df = results.to_pandas()
    print(df.to_string())

    # Also print summary scores
    print("\n" + "="*60)
    print("SUMMARY SCORES")
    print("="*60)
    # Get the mean scores for each metric
    for col in df.columns:
        if col not in ['question', 'answer', 'contexts', 'ground_truth']:
            try:
                mean_score = df[col].mean()
                print(f"{col}: {mean_score:.4f}")
            except:
                pass

    return results


if __name__ == "__main__":
    main()