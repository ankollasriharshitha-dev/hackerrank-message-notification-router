"""
main.py
-------
Main controller for the Message Notification Router.

Loads every message from messages.csv, routes each one through the
NotificationReasoner, and writes the results to output/output.csv.
"""

from __future__ import annotations

from loader import DataLoader
from output_generator import OutputGenerator
from reasoner import NotificationReasoner

# Destination path for the final predictions CSV
_OUTPUT_PATH = "output/output.csv"


def main() -> None:
    """Run the end-to-end Message Notification Router pipeline."""
    print("Starting Message Notification Router...")

    try:
        loader = DataLoader()
        messages_df = loader.load_messages()

        reasoner = NotificationReasoner(loader)
        generator = OutputGenerator()

        predictions: list[dict] = []

        for _, row in messages_df.iterrows():
            message_dict = row.where(row.notna(), other=None).to_dict()

            try:
                result = reasoner.route_message(message_dict)
            except Exception as e:
                # Keep the pipeline running; record a safe fallback for this row
                result = {
                    "action": "notify",
                    "message_type": "unknown",
                    "reason": f"Routing error: {e}",
                    "confidence": 0.0,
                    "evidence_message_ids": [],
                }

            result["message_id"] = message_dict.get("message_id", "")
            predictions.append(result)

        print(f"Messages processed: {len(predictions)}")

        generator.save_predictions(predictions, _OUTPUT_PATH)

    except Exception as e:
        print(f"Fatal error: {e}")
        raise

    print("Done.")


if __name__ == "__main__":
    main()
