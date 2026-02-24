"""
prompts/strategy3_few_shot.py
------------------------------
Strategy 3: Few-Shot Learning

Technique: Provide 3 worked examples (question + ideal answer with
citations) before the actual question. This steers the model toward
the desired answer format, citation style, and level of detail.

Key features:
  - 3 domain-relevant Q&A examples in the prompt
  - Examples demonstrate APA inline citations
  - Examples show appropriate response length and structure
  - Pattern reinforcement for academic writing style
"""

STRATEGY_NAME = "Few-Shot Learning"
STRATEGY_DESCRIPTION = (
    "Provides 3 worked Q&A examples with proper citations before the actual "
    "question. Steers the model toward desired format, citation style, and "
    "level of academic detail."
)

# Few-shot examples that demonstrate ideal response patterns
FEW_SHOT_EXAMPLES = [
    {
        "question": "What methods are commonly used to measure farmers' willingness to pay for agricultural technologies?",
        "answer": (
            "Researchers frequently employ contingent valuation and choice experiments to elicit "
            "farmers' willingness to pay (WTP) for agricultural technologies. Contingent valuation "
            "presents hypothetical scenarios and asks respondents to state a maximum payment, "
            "while choice experiments decompose technologies into attributes and estimate marginal "
            "valuations (Broch & Vedel, 2011). Both methods have been used extensively in "
            "developing-country contexts where market prices for novel inputs are unavailable "
            "(Lizin et al., 2015). More recently, experimental auctions have been used to elicit "
            "incentive-compatible bids, reducing hypothetical bias (Greiner et al., 2014).\n\n"
            "**References:**\n"
            "- Broch & Vedel (2011). Using Choice Experiments...\n"
            "- Greiner et al. (2014). Experimental Auctions...\n"
            "- Lizin et al. (2015). Willingness to pay studies..."
        ),
    },
    {
        "question": "How does smallholder access to information affect technology adoption?",
        "answer": (
            "Information access is a critical determinant of technology adoption among smallholder "
            "farmers. Fetene et al. (2021) find that exposure to extension services significantly "
            "increases the probability of adopting improved varieties. Similarly, Burton et al. (2020) "
            "document that social networks serve as informal information channels, reducing uncertainty "
            "about new inputs. In contexts with low literacy, audio-visual demonstrations outperform "
            "written materials in conveying technical knowledge (Buchholz et al., 2022).\n\n"
            "**References:**\n"
            "- Fetene et al. (2021).\n"
            "- Burton et al. (2020).\n"
            "- Buchholz et al. (2022)."
        ),
    },
    {
        "question": "What are the main barriers to food security in Sub-Saharan Africa?",
        "answer": (
            "Food insecurity in Sub-Saharan Africa results from an interplay of supply-side "
            "constraints and demand-side vulnerabilities. On the supply side, limited access to "
            "credit and inputs constrains productivity (Kassahun et al., 2019), while post-harvest "
            "losses—often exceeding 30%—reduce effective food availability (Otekunrin et al., 2021). "
            "On the demand side, income volatility and price shocks undermine household purchasing "
            "power (Shittu et al., 2018). Climate variability compounds these challenges by "
            "increasing yield uncertainty (Olumba et al., 2024).\n\n"
            "**References:**\n"
            "- Kassahun et al. (2019).\n"
            "- Otekunrin et al. (2021).\n"
            "- Shittu et al. (2018).\n"
            "- Olumba et al. (2024)."
        ),
    },
]


def build_prompt(query: str, context: str, history: list) -> list:
    """
    Build messages list for Strategy 3 (few-shot).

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
            "You are an academic research assistant. Study the following examples "
            "to understand the expected answer format, citation style, and level of detail. "
            "Then answer the user's question using ONLY the provided research context."
        ),
    }

    messages = [system_message]

    # Inject few-shot examples as user/assistant turns
    for example in FEW_SHOT_EXAMPLES:
        messages.append({
            "role": "user",
            "content": f"Example question: {example['question']}"
        })
        messages.append({
            "role": "assistant",
            "content": example["answer"]
        })

    # Add real conversation history
    for msg in history:
        messages.append({
            "role": msg.role if hasattr(msg, "role") else msg["role"],
            "content": msg.content if hasattr(msg, "content") else msg["content"],
        })

    # Add the actual question with context
    user_content = (
        f"Research context from papers:\n{context}\n\n"
        f"Question: {query}"
    )
    messages.append({"role": "user", "content": user_content})

    return messages
