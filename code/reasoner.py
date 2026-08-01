"""
reasoner.py
-----------
NotificationReasoner — central AI reasoning engine for the Message
Notification Router project.

Combines user personalisation, historical message retrieval, and
rule-based scam detection to decide how an incoming message should be
delivered to the user.

Gemini is used as the primary decision engine when available.  The
existing rule chain is retained as a deterministic fallback for when
the API key is absent, the call fails, or the response is invalid.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from loader import DataLoader
from gemini_client import GeminiClient
from personalization import UserProfileEngine
from retriever import MessageRetriever
from scam_detector import ScamDetector


# ---------------------------------------------------------------------------
# Routing constants
# ---------------------------------------------------------------------------

# Scam score above which the message is always muted
_SCAM_MUTE_THRESHOLD: float = 0.65

# Scam score above which the message is digested (not muted)
_SCAM_DIGEST_THRESHOLD: float = 0.35

# Forwarded count above which extra suspicion is applied
_HIGH_FORWARD_COUNT: int = 4

# Notification fatigue: dismiss rate above this triggers digest mode
_FATIGUE_DISMISS_RATE: float = 0.6

# Business categories that are treated as high-trust transactional senders
_TRANSACTIONAL_CATEGORIES: frozenset[str] = frozenset(
    {"bank", "ecommerce_delivery", "logistics", "telecom", "ride_booking"}
)

# Number of similar historical messages to retrieve for evidence
_TOP_K_SIMILAR: int = 5


# ---------------------------------------------------------------------------
# NotificationReasoner
# ---------------------------------------------------------------------------

class NotificationReasoner:
    """Central rule-based reasoning engine for notification routing.

    Initialises the three supporting engines once and reuses them across
    every call to :meth:`route_message`.

    Parameters
    ----------
    loader:
        Optional shared :class:`DataLoader`.  When *None* (default) each
        supporting engine creates its own loader pointing at the default
        dataset directory.
    """

    def __init__(self, loader: DataLoader | None = None) -> None:
        self._profile_engine = UserProfileEngine(loader)
        self._retriever = MessageRetriever(loader)
        self._scam_detector = ScamDetector()

        # Load business accounts once; used for trust lookups
        _ldr = loader if loader is not None else DataLoader()
        self._businesses: pd.DataFrame = _ldr.load_business_accounts()

        # Gemini client — None when the API key is not configured
        try:
            self._gemini: GeminiClient | None = GeminiClient()
        except (EnvironmentError, ValueError):
            self._gemini = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def route_message(self, message: dict[str, Any]) -> dict[str, Any]:
        """Decide how to route a single incoming message.

        Parameters
        ----------
        message:
            A dictionary representing one row from ``messages.csv``.
            Expected keys: ``message_id``, ``user_id``,
            ``conversation_type``, ``group_id``, ``business_id``,
            ``sender_user_id``, ``created_at``, ``message_text``,
            ``media_type``, ``media_id``, ``forwarded_count``.

        Returns
        -------
        dict
            Keys:

            * ``action`` – ``"notify"``, ``"digest"``, or ``"mute"``.
            * ``message_type`` – ``"personal"``, ``"group"``,
              ``"business_transactional"``, ``"business_promotional"``,
              ``"scam"``, or ``"spam"``.
            * ``reason`` – human-readable explanation of the decision.
            * ``confidence`` – float in [0.0, 1.0].
            * ``evidence_message_ids`` – list of similar historical
              message IDs that informed the decision.
        """
        ctx = self._build_context(message)
        incoming_text: str = ctx["text"]

        # --- rule-based decision (always computed; used as fallback) ---
        rule_result = self._apply_rules(ctx)
        rule_result["message_type"] = self.normalize_message_type(
            rule_result["message_type"], rule_result["reason"], incoming_text
        )

        # --- attempt Gemini override ---
        if self._gemini is not None:
            ai_context = {
                "incoming_message": ctx["message"],
                "user_context": ctx["user_context"],
                "retrieved_history": ctx["evidence_ids"],
                "scam_analysis": ctx["scam"],
                "rule_based_decision": {
                    "action": rule_result["action"],
                    "message_type": rule_result["message_type"],
                    "reason": rule_result["reason"],
                    "confidence": rule_result["confidence"],
                },
            }
            try:
                gemini_result = self._gemini.generate_routing_decision(ai_context)
                gemini_result["evidence_message_ids"] = rule_result["evidence_message_ids"]
                gemini_result["message_type"] = self.normalize_message_type(
                    gemini_result["message_type"], gemini_result["reason"], incoming_text
                )
                self._enforce_scam_mute(gemini_result)
                return gemini_result
            except Exception:
                pass  # fall through to rule-based result

        self._enforce_scam_mute(rule_result)
        return rule_result

    # ------------------------------------------------------------------
    # Context assembly
    # ------------------------------------------------------------------

    def _build_context(self, message: dict[str, Any]) -> dict[str, Any]:
        """Gather all signals for *message* into one context object.

        Parameters
        ----------
        message:
            Raw message dict from ``messages.csv``.

        Returns
        -------
        dict
            Structured context containing the original message, scam
            analysis, user profile, business trust data, similar
            historical messages, and derived convenience flags.
        """
        user_id: str = str(message.get("user_id", ""))
        text: str = str(message.get("message_text", "") or "")
        forwarded: int = int(message.get("forwarded_count", 0) or 0)
        conv_type: str = str(message.get("conversation_type", "") or "")
        business_id: str = str(message.get("business_id", "") or "")
        group_id: str = str(message.get("group_id", "") or "")

        # --- scam analysis ---
        scam_result = self._scam_detector.analyze(text, forwarded_count=forwarded)

        # --- user context ---
        user_context = self._profile_engine.build_context(user_id)

        # --- business trust ---
        business_trust = self._get_business_trust(business_id)

        # --- historical similarity ---
        similar_df = self._retriever.find_similar_messages(user_id, text, top_k=_TOP_K_SIMILAR)
        evidence_ids: list[str] = (
            similar_df["message_id"].astype(str).tolist()
            if not similar_df.empty and "message_id" in similar_df.columns
            else []
        )

        # --- group mute flag ---
        group_muted = self._is_group_muted(user_context, group_id)

        # --- user fatigue flag ---
        fatigue = user_context["notification_load"]["fatigue_score"]
        is_fatigued = fatigue >= _FATIGUE_DISMISS_RATE

        return {
            "message": message,
            "user_id": user_id,
            "text": text,
            "forwarded_count": forwarded,
            "conversation_type": conv_type,
            "business_id": business_id,
            "group_id": group_id,
            "scam": scam_result,
            "user_context": user_context,
            "business_trust": business_trust,
            "evidence_ids": evidence_ids,
            "group_muted": group_muted,
            "is_fatigued": is_fatigued,
            "fatigue_score": fatigue,
        }

    # ------------------------------------------------------------------
    # Rule chain
    # ------------------------------------------------------------------

    def _apply_rules(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Apply the rule chain to the assembled context.

        Rules are evaluated in priority order.  The first rule that
        matches determines the final decision; lower-priority rules are
        not evaluated.

        Parameters
        ----------
        ctx:
            Context object produced by :meth:`_build_context`.

        Returns
        -------
        dict
            Routing decision with ``action``, ``message_type``,
            ``reason``, ``confidence``, and ``evidence_message_ids``.
        """
        rules = [
            self._rule_high_scam,
            self._rule_suspicious_forward,
            self._rule_medium_scam,
            self._rule_personal_message,
            self._rule_transactional_business,
            self._rule_group_muted,
            self._rule_promotional_opted_out,
            self._rule_promotional_no_engagement,
            self._rule_fatigued_user,
            self._rule_default,
        ]

        for rule in rules:
            result = rule(ctx)
            if result is not None:
                result["evidence_message_ids"] = ctx["evidence_ids"]
                result["confidence"] = round(
                    max(0.0, min(1.0, result.get("confidence", 0.5))), 4
                )
                return result

        # Unreachable — _rule_default always fires — but satisfies type checker
        return self._fallback(ctx)

    # ------------------------------------------------------------------
    # Individual rules
    # ------------------------------------------------------------------

    def _rule_high_scam(self, ctx: dict[str, Any]) -> dict[str, Any] | None:
        """Mute when the scam detector reports high risk."""
        if ctx["scam"]["risk_level"] == "high":
            rules = ctx["scam"]["matched_rules"]
            return {
                "action": "mute",
                "message_type": ctx["scam"]["message_type"],
                "reason": (
                    f"High scam risk detected (score={ctx['scam']['risk_score']:.2f}). "
                    f"Triggered rules: {', '.join(rules)}."
                ),
                "confidence": 0.5 + ctx["scam"]["risk_score"] * 0.5,
            }
        return None

    def _rule_suspicious_forward(self, ctx: dict[str, Any]) -> dict[str, Any] | None:
        """Mute when a heavily forwarded message also has scam signals."""
        if (
            ctx["forwarded_count"] >= _HIGH_FORWARD_COUNT
            and ctx["scam"]["matched_rules"]
        ):
            return {
                "action": "mute",
                "message_type": "spam",
                "reason": (
                    f"Message forwarded {ctx['forwarded_count']} times with "
                    f"scam signals present: {', '.join(ctx['scam']['matched_rules'])}."
                ),
                "confidence": 0.80,
            }
        return None

    def _rule_medium_scam(self, ctx: dict[str, Any]) -> dict[str, Any] | None:
        """Digest (hold for review) when the scam score is medium."""
        if ctx["scam"]["risk_level"] == "medium":
            return {
                "action": "digest",
                "message_type": ctx["scam"]["message_type"],
                "reason": (
                    f"Medium scam risk (score={ctx['scam']['risk_score']:.2f}). "
                    f"Holding for digest. Rules: {', '.join(ctx['scam']['matched_rules'])}."
                ),
                "confidence": 0.4 + ctx["scam"]["risk_score"] * 0.4,
            }
        return None

    def _rule_personal_message(self, ctx: dict[str, Any]) -> dict[str, Any] | None:
        """Notify immediately for personal (one-to-one) messages."""
        if ctx["conversation_type"] == "personal":
            return {
                "action": "notify",
                "message_type": "personal",
                "reason": "Personal message from a known contact. No scam signals.",
                "confidence": 0.92,
            }
        return None

    def _rule_transactional_business(
        self, ctx: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Notify for verified, trusted transactional business messages."""
        bt = ctx["business_trust"]
        if (
            ctx["conversation_type"] == "business"
            and bt.get("verified")
            and bt.get("category") in _TRANSACTIONAL_CATEGORIES
            and bt.get("domain_match")
        ):
            # Check user has an active relationship with this business
            relationship = self._get_user_business_relationship(
                ctx["user_context"], ctx["business_id"]
            )
            if relationship and _is_active_relationship(relationship):
                return {
                    "action": "notify",
                    "message_type": "business_transactional",
                    "reason": (
                        f"Verified {bt.get('category')} business "
                        f"({bt.get('display_name')}) with matching domain and "
                        f"active user relationship "
                        f"({relationship.get('why_user_knows_account', '')})."
                    ),
                    "confidence": 0.88,
                }
        return None

    def _rule_group_muted(self, ctx: dict[str, Any]) -> dict[str, Any] | None:
        """Deliver silently (digest) when the user has muted the group."""
        if ctx["conversation_type"] == "group" and ctx["group_muted"]:
            return {
                "action": "digest",
                "message_type": "group",
                "reason": (
                    f"User has muted group '{ctx['group_id']}'. "
                    "Delivering silently."
                ),
                "confidence": 0.95,
            }
        return None

    def _rule_promotional_opted_out(
        self, ctx: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Suppress notification when user has opted out of promotions."""
        if ctx["conversation_type"] != "business":
            return None
        relationship = self._get_user_business_relationship(
            ctx["user_context"], ctx["business_id"]
        )
        if relationship and not relationship.get("allows_promotions", True):
            opted_out_at = relationship.get("promotions_opted_out_at")
            if opted_out_at:
                return {
                    "action": "digest",
                    "message_type": "business_promotional",
                    "reason": (
                        f"User opted out of promotions from "
                        f"'{ctx['business_id']}' on {opted_out_at}."
                    ),
                    "confidence": 0.90,
                }
        return None

    def _rule_promotional_no_engagement(
        self, ctx: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Digest promotions when the user has never engaged with this business."""
        if ctx["conversation_type"] != "business":
            return None
        relationship = self._get_user_business_relationship(
            ctx["user_context"], ctx["business_id"]
        )
        # No prior relationship at all → treat as cold outreach
        if relationship is None:
            return {
                "action": "digest",
                "message_type": "business_promotional",
                "reason": (
                    f"No prior interaction history with '{ctx['business_id']}'. "
                    "Routing to digest to avoid cold-spam notifications."
                ),
                "confidence": 0.72,
            }
        # Known but low engagement: high dismiss rate
        dismiss_rate = relationship.get("dismiss_rate", 0.0) or 0.0
        opened = relationship.get("messages_opened_30d", 0) or 0
        if dismiss_rate > 0.7 and opened == 0:
            return {
                "action": "digest",
                "message_type": "business_promotional",
                "reason": (
                    f"User has never opened a message from "
                    f"'{ctx['business_id']}' and dismisses "
                    f"{dismiss_rate:.0%} of them."
                ),
                "confidence": 0.75,
            }
        return None

    def _rule_fatigued_user(self, ctx: dict[str, Any]) -> dict[str, Any] | None:
        """Digest non-critical messages when the user is notification-fatigued."""
        if ctx["is_fatigued"] and ctx["conversation_type"] != "personal":
            return {
                "action": "digest",
                "message_type": ctx["conversation_type"],
                "reason": (
                    f"User notification fatigue detected "
                    f"(dismiss rate={ctx['fatigue_score']:.0%}). "
                    "Non-personal message routed to digest."
                ),
                "confidence": 0.65,
            }
        return None

    def _rule_default(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Fallback: notify when no other rule has matched."""
        return {
            "action": "notify",
            "message_type": ctx["conversation_type"] or "unknown",
            "reason": "No suppression rules matched. Delivering notification.",
            "confidence": 0.60,
        }

    # ------------------------------------------------------------------
    # Normalisation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _enforce_scam_mute(result: dict[str, Any]) -> None:
        """Force action to ``"mute"`` when message_type is ``"scam"`` and
        confidence is at or above 0.90.

        Mutates *result* in place.
        """
        if result.get("message_type") == "scam" and result.get("confidence", 0.0) >= 0.90:
            result["action"] = "mute"

    @staticmethod
    def normalize_message_type(
        message_type: str, reason: str, message_text: str
    ) -> str:
        """Normalise *message_type* to one of the allowed output values.

        Parameters
        ----------
        message_type:
            Raw message type string from the rule chain or Gemini.
        reason:
            Routing reason string used as supplementary signal.
        message_text:
            Original incoming message text used as supplementary signal.

        Returns
        -------
        str
            One of: ``personal``, ``urgent``, ``event``, ``payment``,
            ``business_update``, ``promotion``, ``greeting``, ``forward``,
            ``spam``, ``scam``, or ``unknown``.
        """
        _ALLOWED: frozenset[str] = frozenset({
            "personal", "urgent", "event", "payment", "business_update",
            "promotion", "greeting", "forward", "spam", "scam", "unknown",
        })

        mt = (message_type or "").strip().lower()
        combined = f"{reason} {message_text}".lower()

        # Already a valid normalised value — return immediately
        if mt in _ALLOWED:
            return mt

        # business_transactional → payment or business_update
        if mt == "business_transactional":
            _PAYMENT_KEYWORDS = (
                "payment", "bank", "order", "invoice", "transaction",
                "recharge", "ride", "booking", "delivery",
            )
            if any(kw in combined for kw in _PAYMENT_KEYWORDS):
                return "payment"
            return "business_update"

        # business_promotional → promotion
        if mt == "business_promotional":
            return "promotion"

        # business (bare) → business_update
        if mt == "business":
            return "business_update"

        # group → infer from content
        if mt == "group":
            if any(kw in combined for kw in ("meeting", "event", "schedule", "invitation")):
                return "event"
            if any(kw in combined for kw in ("wishes", "congratulations", "happy birthday", "festival")):
                return "greeting"
            if any(kw in combined for kw in ("emergency", "immediately", "today", "deadline", "urgent")):
                return "urgent"
            return "unknown"

        # Everything else → unknown
        return "unknown"

    # ------------------------------------------------------------------
    # Lookup helpers
    # ------------------------------------------------------------------

    def _get_business_trust(self, business_id: str) -> dict[str, Any]:
        """Return trust metadata for *business_id* from ``business_accounts.csv``.

        Parameters
        ----------
        business_id:
            Business identifier to look up.

        Returns
        -------
        dict
            Keys: ``found``, ``verified``, ``category``, ``display_name``,
            ``domain_match``, ``account_age_days``,
            ``user_reports_30d``.  All values are ``None`` / ``False``
            when the business is not found.
        """
        if not business_id:
            return _empty_business_trust()

        rows = self._businesses[self._businesses["business_id"] == business_id]
        if rows.empty:
            return _empty_business_trust()

        row = rows.iloc[0]
        official = str(row.get("official_domain", "") or "").strip().lower()
        used = str(row.get("domain_used_by_sender", "") or "").strip().lower()

        return {
            "found": True,
            "verified": bool(int(row.get("verified", 0) or 0)),
            "category": row.get("category"),
            "display_name": row.get("display_name"),
            "domain_match": official == used and bool(official),
            "account_age_days": int(row.get("account_age_days", 0) or 0),
            "user_reports_30d": int(row.get("user_reports_30d", 0) or 0),
        }

    @staticmethod
    def _get_user_business_relationship(
        user_context: dict[str, Any], business_id: str
    ) -> dict[str, Any] | None:
        """Return the per-business entry from the user context, or None.

        Parameters
        ----------
        user_context:
            Output of :meth:`UserProfileEngine.build_context`.
        business_id:
            Business identifier to search for.

        Returns
        -------
        dict | None
            The matching per-business dict, or ``None`` if not found.
        """
        businesses: list[dict[str, Any]] = (
            user_context.get("business_preferences", {}).get("businesses", [])
        )
        for entry in businesses:
            if entry.get("business_id") == business_id:
                return entry
        return None

    @staticmethod
    def _is_group_muted(
        user_context: dict[str, Any], group_id: str
    ) -> bool:
        """Return True if the user has muted *group_id*.

        Parameters
        ----------
        user_context:
            Output of :meth:`UserProfileEngine.build_context`.
        group_id:
            Group identifier to check.
        """
        muted: list[str] = (
            user_context.get("group_preferences", {}).get("muted_groups", [])
        )
        return group_id in muted

    # ------------------------------------------------------------------
    # Fallback
    # ------------------------------------------------------------------

    @staticmethod
    def _fallback(ctx: dict[str, Any]) -> dict[str, Any]:
        """Emergency fallback — should never be reached in practice."""
        return {
            "action": "notify",
            "message_type": "unknown",
            "reason": "Fallback route applied.",
            "confidence": 0.50,
            "evidence_message_ids": ctx.get("evidence_ids", []),
        }


# ---------------------------------------------------------------------------
# Module-level pure helpers
# ---------------------------------------------------------------------------

def _empty_business_trust() -> dict[str, Any]:
    """Return an empty business trust dict for unknown/missing businesses."""
    return {
        "found": False,
        "verified": False,
        "category": None,
        "display_name": None,
        "domain_match": False,
        "account_age_days": 0,
        "user_reports_30d": 0,
    }


def _is_active_relationship(relationship: dict[str, Any]) -> bool:
    """Return True if the user-business relationship is active.

    A relationship is considered active when the user has at least one
    interaction in the last 180 days and the context implies an ongoing
    commitment (account, subscription, recent delivery, appointment).

    Parameters
    ----------
    relationship:
        Per-business dict from :meth:`UserProfileEngine.get_business_preferences`.
    """
    active_reasons: frozenset[str] = frozenset(
        {
            "active_bank_account",
            "active_sale_subscription",
            "recent_grocery_delivery",
            "upcoming_clinic_appointment",
            "active_insurance_policy",
            "active_mobile_plan",
        }
    )
    activity = int(relationship.get("activity_count_180d", 0) or 0)
    reason = str(relationship.get("why_user_knows_account", "") or "")
    return activity > 0 and reason in active_reasons
