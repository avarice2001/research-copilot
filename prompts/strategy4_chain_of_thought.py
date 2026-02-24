"""
prompts/strategy4_chain_of_thought.py
---------------------------------------
Strategy 4: Chain-of-Thought (CoT) Reasoning

Technique: Instruct the model to reason step-by-step before producing
a final answer. This improves accuracy for complex multi-paper questions
that require synthesis across sources.

Key features:
  - Explicit step-by-step reasoning instructions
  - Structured thinking: Identify → Analyze → Synthesize → Answer
  - Reasoning shown before the final answer (transparent)
  - Particularly effective for complex comparison/synthesis questions
"""

STRATEGY_NAME = "Chain-of-Thought Reasoning"
STRATEGY_DESCRIPTION = (
    "Instructs the model to reason step-by-step (Identify → Analyze → Synthesize → Answer) "
    "before providing the final answer. Improves accuracy for complex questions "
    "requiring multi-paper synthesis."
)

COT_STEPS = """
Step 1 — IDENTIFY: What specific information does this question require?
         Which papers in the context are relevant?

Step 2 — ANALYZE: For each relevant source, what does it say about the question?
         Note agreements and contradictions between papers.

Step 3 — SYNTHESIZE: How do the findings across papers combine to answer the question?
         What is the weight of evidence?

Step 4 — ANSWER: Write the final answer for the user with inline citations (Author, Year).
         Include a References section at the end.
"""


def build_prompt(query: str, context: str, history: list) -> list:
    """
    Build messages list for Strategy 4 (chain-of-thought).

    Args:
        query: User question.
        context: Formatted retrieved chunks string.
        history: List of ConversationMessage objects.

    Returns:
        List of message dicts for OpenAI chat completion.
    """
    system_message = {
        "role": "system",
        "content": (
            "You are an academic research assistant. When answering questions, "
            "you MUST think step-by-step using the following framework before "
            "providing your final answer:\n"
            f"{COT_STEPS}\n"
            "Format your response as:\n"
            "**Reasoning:**\n[Your step-by-step analysis]\n\n"
            "**Answer:**\n[Your final answer with citations]\n\n"
            "**References:**\n[APA citations]\n\n"
            "Base ALL reasoning and answers ONLY on the provided research context."
        ),
    }

    messages = [system_message]

    # Add conversation history
    for msg in history:
        messages.append({
            "role": msg.role if hasattr(msg, "role") else msg["role"],
            "content": msg.content if hasattr(msg, "content") else msg["content"],
        })

    # Add question with context
    user_content = (
        f"Research context:\n{context}\n\n"
        f"Question (think step by step before answering): {query}"
    )
    messages.append({"role": "user", "content": user_content})

    return messages
