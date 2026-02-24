"""
prompts/ — Four prompt engineering strategies for Research Copilot.

Each strategy module exposes:
    STRATEGY_NAME: str
    STRATEGY_DESCRIPTION: str
    build_prompt(query, context, history) -> list[dict]
"""

from prompts import (
    strategy1_clear_instructions,
    strategy2_json_output,
    strategy3_few_shot,
    strategy4_chain_of_thought,
)

STRATEGIES = {
    1: strategy1_clear_instructions,
    2: strategy2_json_output,
    3: strategy3_few_shot,
    4: strategy4_chain_of_thought,
}

STRATEGY_NAMES = {k: v.STRATEGY_NAME for k, v in STRATEGIES.items()}
STRATEGY_DESCRIPTIONS = {k: v.STRATEGY_DESCRIPTION for k, v in STRATEGIES.items()}
