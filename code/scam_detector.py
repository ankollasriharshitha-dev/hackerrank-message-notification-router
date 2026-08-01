"""
scam_detector.py
----------------
Rule-based ScamDetector for the Message Notification Router project.

Analyses incoming message text using a set of independent, composable
signal detectors.  Each detector returns a weight that contributes to
the overall risk score.  No external APIs or LLMs are used.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse


# ---------------------------------------------------------------------------
# Constants — all thresholds in one place, never scattered across methods
# ---------------------------------------------------------------------------

# Risk score boundaries
_THRESHOLD_HIGH: float = 0.65
_THRESHOLD_MEDIUM: float = 0.35

# Per-signal weight contributions (all values 0.0 – 1.0)
_W_OTP_SCAM: float = 0.30
_W_BANK_KYC: float = 0.30
_W_FAKE_PAYMENT: float = 0.25
_W_LOTTERY: float = 0.25
_W_CRYPTO: float = 0.25
_W_URGENT_MONEY: float = 0.25
_W_PHISHING_KEYWORD: float = 0.20
_W_SUSPICIOUS_URL: float = 0.20
_W_FAKE_DELIVERY: float = 0.20
_W_HIGH_FORWARD: float = 0.20   # applied per forwarded-count tier

# Forwarded count tiers
_FORWARD_TIER_HIGH: int = 10   # weight = _W_HIGH_FORWARD
_FORWARD_TIER_MED: int = 4     # weight = _W_HIGH_FORWARD * 0.5

# URL shortener hostnames (lowercase)
_SHORTENER_HOSTS: frozenset[str] = frozenset(
    {
        "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "rb.gy",
        "short.io", "is.gd", "buff.ly", "tiny.cc", "cutt.ly", "bl.ink",
    }
)

# ---------------------------------------------------------------------------
# Compiled regex patterns
# ---------------------------------------------------------------------------

_RE_URL = re.compile(r"https?://[^\s]+", re.IGNORECASE)

_RE_OTP = re.compile(
    r"\b(otp|one.?time.?pass(word)?|verification.?code|auth(entication)?.?code"
    r"|enter.?code|confirm.?otp|share.?otp|never.?share.?otp)\b",
    re.IGNORECASE,
)

_RE_BANK_KYC = re.compile(
    r"\b(kyc|know.?your.?customer|pan.?card|aadhaar|aadhar|card.?number"
    r"|cvv|pin|bank.?account|account.?number|ifsc|update.?kyc"
    r"|kyc.?pending|kyc.?incomplete|verify.?account|re.?verify)\b",
    re.IGNORECASE,
)

_RE_FAKE_PAYMENT = re.compile(
    r"\b(pay.?now|payment.?link|click.?to.?pay|complete.?payment"
    r"|pending.?charge|reattempt.?fee|re.?attempt.?charge|small.?fee"
    r"|release.?package|clear.?dues|outstanding.?amount|pay.?immediately"
    r"|service.?will.?stop|service.?suspended)\b",
    re.IGNORECASE,
)

_RE_LOTTERY = re.compile(
    r"\b(congratulations|you.?have.?won|lucky.?winner|prize.?money"
    r"|lottery|claim.?reward|selected.?for|cash.?prize|gift.?card"
    r"|free.?iphone|free.?gift|redeem.?now|you.?are.?selected)\b",
    re.IGNORECASE,
)

_RE_CRYPTO = re.compile(
    r"\b(bitcoin|crypto|ethereum|invest.?now|guaranteed.?return"
    r"|double.?your.?money|crypto.?wallet|defi|nft.?drop"
    r"|passive.?income|trading.?signal|profit.?guaranteed)\b",
    re.IGNORECASE,
)

_RE_URGENT_MONEY = re.compile(
    r"\b(urgent|emergency|immediately|act.?now|expires.?today"
    r"|last.?chance|final.?notice|account.?blocked|account.?suspended"
    r"|send.?money|wire.?transfer|money.?transfer|transfer.?now"
    r"|help.?needed|stranded|stuck|accident|hospital)\b",
    re.IGNORECASE,
)

_RE_PHISHING = re.compile(
    r"\b(verify.?identity|confirm.?details|update.?information"
    r"|login.?to.?verify|click.?below|tap.?below|tap.?here"
    r"|follow.?link|complete.?verification|secure.?your.?account"
    r"|unusual.?activity|suspicious.?login|blocked.?due.?to)\b",
    re.IGNORECASE,
)

_RE_FAKE_DELIVERY = re.compile(
    r"\b(delivery.?failed|package.?held|parcel.?returned|missed.?delivery"
    r"|reattempt.?delivery|customs.?fee|release.?parcel|delivery.?charge"
    r"|courier.?fee|shipment.?on.?hold|tracking.?link)\b",
    re.IGNORECASE,
)

# Suspicious domain patterns: legit brand name squished with extra tokens
_RE_SUSPICIOUS_DOMAIN = re.compile(
    r"(?:amazon|paytm|hdfc|icici|sbi|flipkart|google|apple|microsoft|paypal"
    r"|netflix|whatsapp|telegram)[a-z0-9\-]*\."
    r"(?!(?:com|in|co\.in|net|org|io)\b)[a-z]{2,}",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# ScamDetector
# ---------------------------------------------------------------------------

class ScamDetector:
    """Rule-based scam and spam detector for WhatsApp-style messages.

    All detection logic lives in small, independent helper methods.  Each
    helper returns a ``(weight, rule_name)`` pair when its pattern fires,
    or ``(0.0, None)`` when it does not.  :meth:`analyze` aggregates all
    helpers and derives a final risk score, level, and recommended action.
    """

    # ------------------------------------------------------------------
    # Private signal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _check_otp_scam(text: str) -> tuple[float, str | None]:
        """Detect OTP-harvesting language.

        Returns
        -------
        tuple[float, str | None]
            Weight and rule label, or ``(0.0, None)`` if not triggered.
        """
        if _RE_OTP.search(text):
            return _W_OTP_SCAM, "otp_scam"
        return 0.0, None

    @staticmethod
    def _check_bank_kyc(text: str) -> tuple[float, str | None]:
        """Detect bank/KYC credential harvesting language."""
        if _RE_BANK_KYC.search(text):
            return _W_BANK_KYC, "bank_kyc_scam"
        return 0.0, None

    @staticmethod
    def _check_fake_payment(text: str) -> tuple[float, str | None]:
        """Detect fake payment request language."""
        if _RE_FAKE_PAYMENT.search(text):
            return _W_FAKE_PAYMENT, "fake_payment_request"
        return 0.0, None

    @staticmethod
    def _check_lottery(text: str) -> tuple[float, str | None]:
        """Detect lottery / prize scam language."""
        if _RE_LOTTERY.search(text):
            return _W_LOTTERY, "lottery_prize_scam"
        return 0.0, None

    @staticmethod
    def _check_crypto(text: str) -> tuple[float, str | None]:
        """Detect crypto / investment scam language."""
        if _RE_CRYPTO.search(text):
            return _W_CRYPTO, "crypto_investment_scam"
        return 0.0, None

    @staticmethod
    def _check_urgent_money(text: str) -> tuple[float, str | None]:
        """Detect urgent money request language."""
        if _RE_URGENT_MONEY.search(text):
            return _W_URGENT_MONEY, "urgent_money_request"
        return 0.0, None

    @staticmethod
    def _check_phishing_keywords(text: str) -> tuple[float, str | None]:
        """Detect generic phishing / credential-verification language."""
        if _RE_PHISHING.search(text):
            return _W_PHISHING_KEYWORD, "phishing_keywords"
        return 0.0, None

    @staticmethod
    def _check_fake_delivery(text: str) -> tuple[float, str | None]:
        """Detect fake delivery / parcel-fee scam language."""
        if _RE_FAKE_DELIVERY.search(text):
            return _W_FAKE_DELIVERY, "fake_delivery_link"
        return 0.0, None

    @staticmethod
    def _check_suspicious_urls(text: str) -> tuple[float, str | None]:
        """Detect URL shorteners and lookalike brand domains.

        A URL shortener adds uncertainty about the real destination.
        A lookalike domain (e.g. ``amazonpay-delivery.in``) is a strong
        phishing signal.

        Returns
        -------
        tuple[float, str | None]
            Combined weight and rule label, or ``(0.0, None)``.
        """
        urls = _RE_URL.findall(text)
        weight = 0.0

        for raw_url in urls:
            try:
                host = urlparse(raw_url).hostname or ""
            except ValueError:
                host = ""

            host_lower = host.lower()

            if host_lower in _SHORTENER_HOSTS:
                weight = max(weight, _W_SUSPICIOUS_URL * 0.6)

            if _RE_SUSPICIOUS_DOMAIN.search(host_lower):
                weight = max(weight, _W_SUSPICIOUS_URL)

        # Also scan bare text (no protocol) for lookalike domains
        if _RE_SUSPICIOUS_DOMAIN.search(text):
            weight = max(weight, _W_SUSPICIOUS_URL)

        if weight > 0:
            return weight, "suspicious_url"
        return 0.0, None

    @staticmethod
    def _check_forwarded_count(forwarded_count: int) -> tuple[float, str | None]:
        """Apply a weight penalty for heavily forwarded messages.

        Parameters
        ----------
        forwarded_count:
            Number of times the message has been forwarded.

        Returns
        -------
        tuple[float, str | None]
            Weight and rule label proportional to the forward tier.
        """
        if forwarded_count >= _FORWARD_TIER_HIGH:
            return _W_HIGH_FORWARD, "high_forward_count"
        if forwarded_count >= _FORWARD_TIER_MED:
            return _W_HIGH_FORWARD * 0.5, "medium_forward_count"
        return 0.0, None

    # ------------------------------------------------------------------
    # Score derivation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_risk_score(signal_weights: list[float]) -> float:
        """Combine individual signal weights into a single risk score.

        The score is the complement of the product of complements, which
        means each additional signal pushes the score closer to 1.0
        without ever reaching it from a single non-max signal.  The
        result is clamped to [0.0, 1.0].

        Parameters
        ----------
        signal_weights:
            List of per-signal weight values in (0.0, 1.0].

        Returns
        -------
        float
            Aggregated risk score in [0.0, 1.0].
        """
        if not signal_weights:
            return 0.0
        complement = 1.0
        for w in signal_weights:
            complement *= 1.0 - min(w, 1.0)
        return round(min(1.0 - complement, 1.0), 4)

    @staticmethod
    def _risk_level(score: float) -> str:
        """Map a numeric risk score to a human-readable level.

        Parameters
        ----------
        score:
            Aggregated risk score in [0.0, 1.0].

        Returns
        -------
        str
            ``"high"``, ``"medium"``, or ``"low"``.
        """
        if score >= _THRESHOLD_HIGH:
            return "high"
        if score >= _THRESHOLD_MEDIUM:
            return "medium"
        return "low"

    @staticmethod
    def _message_type(matched_rules: list[str]) -> str:
        """Classify message type based on which rules fired.

        Parameters
        ----------
        matched_rules:
            Rule labels returned by all signal helpers that triggered.

        Returns
        -------
        str
            ``"scam"``, ``"spam"``, or ``"unknown"``.
        """
        scam_rules = {
            "otp_scam",
            "bank_kyc_scam",
            "fake_payment_request",
            "lottery_prize_scam",
            "crypto_investment_scam",
            "urgent_money_request",
            "fake_delivery_link",
            "suspicious_url",
        }
        spam_rules = {
            "phishing_keywords",
            "medium_forward_count",
            "high_forward_count",
        }
        rule_set = set(matched_rules)
        if rule_set & scam_rules:
            return "scam"
        if rule_set & spam_rules:
            return "spam"
        return "unknown"

    @staticmethod
    def _recommended_action(risk_level: str) -> str:
        """Return the recommended notification action for a given risk level.

        Parameters
        ----------
        risk_level:
            ``"high"``, ``"medium"``, or ``"low"``.

        Returns
        -------
        str
            ``"mute"`` for high risk, ``"digest"`` for medium,
            ``"notify"`` for low.
        """
        mapping = {"high": "mute", "medium": "digest", "low": "notify"}
        return mapping.get(risk_level, "notify")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(
        self,
        message_text: str,
        forwarded_count: int = 0,
    ) -> dict[str, Any]:
        """Analyse a message for scam and spam signals.

        Runs all signal helpers against *message_text* and aggregates
        their outputs into a structured result dictionary.

        Parameters
        ----------
        message_text:
            The raw text of the incoming message.
        forwarded_count:
            Number of times the message has been forwarded before
            reaching this user.  Defaults to ``0``.

        Returns
        -------
        dict
            Keys:

            * ``risk_score`` – float in [0.0, 1.0].
            * ``risk_level`` – ``"low"``, ``"medium"``, or ``"high"``.
            * ``message_type`` – ``"scam"``, ``"spam"``, or ``"unknown"``.
            * ``matched_rules`` – list of rule labels that fired.
            * ``recommended_action`` – ``"notify"``, ``"digest"``,
              or ``"mute"``.
        """
        text = message_text if isinstance(message_text, str) else ""

        # Run every signal helper
        checkers = [
            self._check_otp_scam(text),
            self._check_bank_kyc(text),
            self._check_fake_payment(text),
            self._check_lottery(text),
            self._check_crypto(text),
            self._check_urgent_money(text),
            self._check_phishing_keywords(text),
            self._check_fake_delivery(text),
            self._check_suspicious_urls(text),
            self._check_forwarded_count(forwarded_count),
        ]

        signal_weights: list[float] = []
        matched_rules: list[str] = []

        for weight, rule in checkers:
            if weight > 0 and rule is not None:
                signal_weights.append(weight)
                matched_rules.append(rule)

        risk_score = self._compute_risk_score(signal_weights)
        level = self._risk_level(risk_score)

        return {
            "risk_score": risk_score,
            "risk_level": level,
            "message_type": self._message_type(matched_rules),
            "matched_rules": matched_rules,
            "recommended_action": self._recommended_action(level),
        }
