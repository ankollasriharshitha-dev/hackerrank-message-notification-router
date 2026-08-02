"""
gemini_client.py
----------------
GeminiClient for the Message Notification Router project.

Uses the official Google GenAI SDK (``google-genai``) to produce
structured routing decisions from a message context dictionary.
The API key is read from the ``GEMINI_API_KEY`` environment variable,
loaded via python-dotenv.
"""

from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MODEL_NAME = "gemini-2.5-flash"

_VALID_ACTIONS: frozenset[str] = frozenset({"notify", "digest", "mute"})
_VALID_MESSAGE_TYPES: frozenset[str] = frozenset(
    {
        "personal",
    "urgent",
    "event",
    "payment",
    "business_update",
    "promotion",
    "greeting",
    "forward",
    "spam",
    "scam",
    "unknown",
    }
)

_SYSTEM_INSTRUCTION = (
    "You are an expert notification routing assistant for a WhatsApp-style "
    "messaging platform. You decide how to deliver an incoming message to "
    "the recipient based on the context provided.\n\n"
    "You MUST respond with ONLY a single valid JSON object — no markdown, "
    "no code fences, no explanation, no trailing text.\n\n"
    "The JSON object must contain exactly these four keys:\n"
    '  "action"       : one of "notify", "digest", or "mute"\n'
    '  "message_type" : one of "personal", "group", "business_transactional",\n'
    '                   "business_promotional", "scam", "spam", or "unknown"\n'
    '  "reason"       : a concise English sentence explaining the decision\n'
    '  "confidence"   : a float between 0.0 and 1.0\n\n'
    "Do NOT include any key other than the four listed above."
)
_USER_PROMPT_TEMPLATE = """\
You are an intelligent WhatsApp Message Notification Router.

Your job is to decide whether the user should:

- notify
- digest
- mute

You must use ALL available information.

=========================
INCOMING MESSAGE
=========================
{incoming_message}

=========================
USER CONTEXT
=========================
{user_context}

=========================
SIMILAR HISTORICAL MESSAGES
=========================
{retrieved_history}

=========================
SCAM ANALYSIS
=========================
{scam_analysis}

Think carefully.

Consider:

- sender trust
- business verification
- notification fatigue
- user preferences
- historical behaviour
- scam signals
- urgency
- personalization
- quiet hours

Return ONLY valid JSON.

The JSON must contain:

{
  "action": "...",
  "message_type": "...",
  "reason": "...",
  "confidence": 0.0
}

Rules:

1. Reason must be between 20 and 35 words.

2. Explain WHY this action was chosen.

3. Mention the actual evidence used.

4. Never say:
   - "No suppression rules matched."
   - "Delivering notification."

5. Confidence must be realistic.

6. Do not include markdown.

7. Return JSON only.
"""


# ---------------------------------------------------------------------------
# GeminiClient
# ---------------------------------------------------------------------------

class GeminiClient:
    """Thin wrapper around the Google GenAI SDK for notification routing.

    Initialised once; each call to :meth:`generate_routing_decision` sends
    a fresh request and returns a validated Python dictionary.

    Parameters
    ----------
    model_name:
        Gemini model identifier.  Defaults to ``"gemini-2.5-flash"``.

    Raises
    ------
    ValueError
        If ``GEMINI_API_KEY`` is not found in the ``.env`` file or
        environment.
    """

    def __init__(self, model_name: str = _MODEL_NAME) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in .env file")

        self._client = genai.Client(api_key=api_key)
        self._model_name = model_name
        self._config = types.GenerateContentConfig(
            system_instruction=_SYSTEM_INSTRUCTION,
            temperature=0.0,
            response_mime_type="application/json",
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_routing_decision(
        self, context: dict[str, Any]
    ) -> dict[str, Any]:
        """Ask Gemini to produce a routing decision for an incoming message.

        Parameters
        ----------
        context:
            Dictionary with the following keys (all optional but
            recommended for best accuracy):

            * ``incoming_message`` – the raw message dict or text.
            * ``user_context`` – output of ``UserProfileEngine.build_context``.
            * ``retrieved_history`` – list of similar historical message dicts.
            * ``scam_analysis`` – output of ``ScamDetector.analyze``.

        Returns
        -------
        dict
            Validated dictionary with exactly the keys ``action``,
            ``message_type``, ``reason``, and ``confidence``.

        Raises
        ------
        RuntimeError
            If the API call fails or the response cannot be parsed and
            validated as the expected JSON structure.
        """
        prompt = self._build_prompt(context)

        try:
            response = self._client.models.generate_content(
                model=self._model_name,
                contents=prompt,
                config=self._config,
            )
        except Exception as exc:
            raise RuntimeError(f"Gemini API call failed: {exc}") from exc

        raw_text = self._extract_text(response)
        parsed = self._parse_json(raw_text)
        return self._validate(parsed)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_prompt(context: dict[str, Any]) -> str:
        """Render the user-turn prompt from the context dictionary.

        Parameters
        ----------
        context:
            Routing context dict (see :meth:`generate_routing_decision`).

        Returns
        -------
        str
            Fully rendered prompt string.
        """
        def _fmt(value: Any) -> str:
            try:
                return json.dumps(value, ensure_ascii=False, indent=2)
            except (TypeError, ValueError):
                return str(value)

        return _USER_PROMPT_TEMPLATE.format(
            incoming_message=_fmt(context.get("incoming_message", {})),
            user_context=_fmt(context.get("user_context", {})),
            retrieved_history=_fmt(context.get("retrieved_history", [])),
            scam_analysis=_fmt(context.get("scam_analysis", {})),
        )

    @staticmethod
    def _extract_text(response: Any) -> str:
        """Extract the raw text from a Gemini SDK response object.

        Parameters
        ----------
        response:
            Object returned by ``client.models.generate_content``.

        Returns
        -------
        str
            Raw response text.

        Raises
        ------
        RuntimeError
            If the response contains no usable text.
        """
        try:
            text = response.text
        except (AttributeError, ValueError) as exc:
            raise RuntimeError(
                f"Gemini returned an empty or blocked response: {exc}"
            ) from exc

        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Gemini returned an empty response body.")

        return text.strip()

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        """Parse *text* as a JSON object.

        Parameters
        ----------
        text:
            Raw string from the Gemini response.

        Returns
        -------
        dict[str, Any]
            Parsed JSON object.

        Raises
        ------
        RuntimeError
            If *text* is not valid JSON or does not parse to a dict.
        """
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Gemini response is not valid JSON: {exc}\nRaw text: {text!r}"
            ) from exc

        if not isinstance(parsed, dict):
            raise RuntimeError(
                f"Expected a JSON object, got {type(parsed).__name__}: {text!r}"
            )

        return parsed

    @staticmethod
    def _validate(parsed: dict[str, Any]) -> dict[str, Any]:
        """Validate and normalise the parsed routing decision.

        Missing required keys raise immediately.  An unrecognised
        ``message_type`` is coerced to ``"unknown"`` rather than
        failing.  ``confidence`` is clamped to [0.0, 1.0].  Extra
        keys are stripped so the returned dict matches the contract
        exactly.

        Parameters
        ----------
        parsed:
            Raw parsed dict from Gemini.

        Returns
        -------
        dict
            Cleaned dict with exactly ``action``, ``message_type``,
            ``reason``, and ``confidence``.

        Raises
        ------
        RuntimeError
            If a required key is missing or ``action`` is invalid.
        """
        required = {"action", "message_type", "reason", "confidence"}
        missing = required - parsed.keys()
        if missing:
            raise RuntimeError(
                f"Gemini response is missing required key(s): {missing}. "
                f"Full response: {parsed}"
            )

        action = str(parsed["action"]).strip().lower()
        if action not in _VALID_ACTIONS:
            raise RuntimeError(
                f"Invalid action '{action}'. "
                f"Expected one of {sorted(_VALID_ACTIONS)}."
            )

        message_type = str(parsed["message_type"]).strip().lower()
        if message_type not in _VALID_MESSAGE_TYPES:
            message_type = "unknown"

        try:
            confidence = float(parsed["confidence"])
            confidence = max(0.0, min(1.0, confidence))
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Invalid confidence value '{parsed['confidence']}': {exc}"
            ) from exc

        return {
            "action": action,
            "message_type": message_type,
            "reason": str(parsed.get("reason", "")).strip(),
            "confidence": round(confidence, 4),
        }
