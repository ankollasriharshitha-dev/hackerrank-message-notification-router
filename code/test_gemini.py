"""
test_gemini.py
--------------
Manual smoke test for GeminiClient.
"""

import json

from gemini_client import GeminiClient


def main() -> None:
    context = {
        "incoming_message": "Your Amazon order will arrive tomorrow.",
        "user_context": {
            "recent_orders": True,
        },
        "retrieved_history": [],
        "scam_analysis": {
            "risk_score": 0.1,
        },
    }

    try:
        client = GeminiClient()
        result = client.generate_routing_decision(context)
        print(json.dumps(result, indent=2))
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
