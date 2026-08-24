import sys
import json
import time
import logging

from src.pipeline import ResearchMateRAG
from src.generation import LLMClient

# Suppress overly verbose logs during evaluation
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

def evaluate_rag():
    print("========================================")
    print("🤖 ResearchMate RAG Auto-Evaluator")
    print("========================================")
    
    rag = ResearchMateRAG(session_id="api_default")
    
    if rag.index.is_empty:
        print("ERROR: Your RAG index is empty.")
        print("Please upload some PDFs via the UI first (http://127.0.0.1:8000) before evaluating.")
        sys.exit(1)

    # I have added a mix of specific questions based on the PDFs you uploaded,
    # as well as a generic complex reasoning question to test its limitations.
    eval_queries = [
        "What is Aryan Sonkar's CGPA and which college does he attend?",
        "How does XGBoost handle out-of-core computation and what dataset was used?",
        "What is the core difference between an ANN and a Transformer architecture?",
    ]

    print(f"\nLoaded {len(eval_queries)} test queries. Using Groq llama-3.3-70b as the Judge...\n")
    
    scores = {"context_relevance": 0, "faithfulness": 0, "answer_relevance": 0}
    successful_evals = 0

    for idx, query in enumerate(eval_queries, 1):
        print(f"--- [Test {idx}/{len(eval_queries)}] ---")
        print(f"Query: '{query}'")
        
        # 1. Run the RAG pipeline
        result = rag.ask(query)
        
        # Structure the evidence for the Judge LLM
        evidence_text = "\n".join(
            [f"[Source {i}]: {ev.chunk.text}" for i, ev in enumerate(result.evidence, 1)]
        )

        if not result.evidence:
            print("   -> ❌ No evidence retrieved (Score: 0 for all metrics)\n")
            continue

        # 2. LLM-as-a-Judge Prompting
        judge_system = (
            "You are an impartial, strict automated evaluator for a RAG (Retrieval-Augmented Generation) system. "
            "You will be given a user Question, Retrieved Context (the evidence the AI found), and the Generated Answer. "
            "Grade the system from 1 to 10 on these three strict metrics:\n"
            "1. context_relevance: Does the Retrieved Context contain enough information to perfectly answer the question?\n"
            "2. faithfulness: Is the Generated Answer perfectly grounded in the Context? Score lower if it hallucinated or used outside knowledge.\n"
            "3. answer_relevance: Did the Generated Answer clearly and concisely answer the question asked?\n"
        )
        
        judge_user = (
            f"QUESTION: {query}\n\n"
            f"RETRIEVED CONTEXT:\n{evidence_text}\n\n"
            f"GENERATED ANSWER:\n{result.answer}\n\n"
            'Return ONLY valid JSON format exactly like this:\n'
            '{"context_relevance": 9, "faithfulness": 10, "answer_relevance": 9, "reasoning": "brief explanation..."}'
        )
        
        # Send to Groq
        evaluation = LLMClient.generate_json(judge_system, judge_user)
        
        if not evaluation:
            print("   -> ⚠️ Judge LLM failed to return valid JSON.\n")
            continue
            
        c_rel = evaluation.get("context_relevance", 0)
        f_rel = evaluation.get("faithfulness", 0)
        a_rel = evaluation.get("answer_relevance", 0)
        
        scores["context_relevance"] += c_rel
        scores["faithfulness"] += f_rel
        scores["answer_relevance"] += a_rel
        successful_evals += 1
        
        print(f"   Context Relevance: {c_rel}/10")
        print(f"   Faithfulness:      {f_rel}/10")
        print(f"   Answer Relevance:  {a_rel}/10")
        print(f"   Judge Reasoning:   {evaluation.get('reasoning', '')}\n")
        
        # Avoid hitting Groq's free-tier rate limit between judge calls
        if idx < len(eval_queries):
            time.sleep(8)

    # 3. Print Summary
    print("========================================")
    print("           FINAL BENCHMARK              ")
    print("========================================")
    if successful_evals > 0:
        print(f"Average Context Relevance:  {scores['context_relevance'] / successful_evals:.1f} / 10.0")
        print(f"Average Faithfulness:       {scores['faithfulness'] / successful_evals:.1f} / 10.0")
        print(f"Average Answer Relevance:   {scores['answer_relevance'] / successful_evals:.1f} / 10.0")
        
        total_avg = (scores['context_relevance'] + scores['faithfulness'] + scores['answer_relevance']) / (3 * successful_evals)
        print(f"\n🚀 OVERALL RAG SCORE: {total_avg:.1f} / 10.0")
    else:
        print("Evaluation failed. No successful judge responses were recorded.")

if __name__ == "__main__":
    evaluate_rag()
