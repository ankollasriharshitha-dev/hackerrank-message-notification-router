"""
personalization.py
------------------
UserProfileEngine for the Message Notification Router project.

Builds a rich, structured user profile from five source datasets and
exposes it as a single context dictionary ready for the AI reasoning
engine.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from loader import DataLoader


class UserProfileEngine:
    """Builds personalised user profiles for notification routing.

    All five source datasets are loaded once at construction time and
    held in memory.  Every public method returns either a typed dict or
    a plain value derived from those in-memory frames.

    Parameters
    ----------
    loader:
        A pre-configured :class:`DataLoader` instance.  When *None*
        (default) a new one is created with the default dataset directory.
    """

    def __init__(self, loader: DataLoader | None = None) -> None:
        self._loader: DataLoader = loader if loader is not None else DataLoader()
        self._users: pd.DataFrame = self._loader.load_users()
        self._group_members: pd.DataFrame = self._loader.load_group_members()
        self._user_business: pd.DataFrame = self._loader.load_user_business_history()
        self._daily_summary: pd.DataFrame = self._loader.load_daily_notification_summary()
        self._message_events: pd.DataFrame = self._loader.load_message_events()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _user_row(self, user_id: str) -> pd.Series | None:
        """Return the single ``users.csv`` row for *user_id*, or None."""
        rows = self._users[self._users["user_id"] == user_id]
        return rows.iloc[0] if not rows.empty else None

    def _safe_ratio(self, numerator: float, denominator: float) -> float:
        """Return *numerator* / *denominator*, or 0.0 when denominator is zero."""
        return round(numerator / denominator, 4) if denominator > 0 else 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_user_profile(self, user_id: str) -> dict[str, Any]:
        """Return core user information and engagement statistics.

        Parameters
        ----------
        user_id:
            Target user identifier (e.g. ``"u_001"``).

        Returns
        -------
        dict
            Keys:

            * ``user_id`` – the requested identifier.
            * ``found`` – ``True`` if the user exists in the dataset.
            * ``do_not_disturb_window`` – quiet-hours string or ``None``.
            * ``quiet_hours_start`` – extracted start time string or ``None``.
            * ``quiet_hours_end`` – extracted end time string or ``None``.
            * ``messages_opened_30d`` – int.
            * ``messages_replied_30d`` – int.
            * ``notifications_dismissed_30d`` – int.
            * ``messages_reported_30d`` – int.
            * ``open_rate_30d`` – ratio of opens to (opens + dismissed).
            * ``reply_rate_30d`` – ratio of replies to opens.
            * ``report_rate_30d`` – ratio of reports to opens.
        """
        row = self._user_row(user_id)
        if row is None:
            return {"user_id": user_id, "found": False}

        dnd: str | None = row.get("do_not_disturb_window") or None
        quiet_start: str | None = None
        quiet_end: str | None = None
        if isinstance(dnd, str) and "-" in dnd:
            parts = dnd.split("-", 1)
            quiet_start, quiet_end = parts[0].strip(), parts[1].strip()

        opened: int = int(row.get("messages_opened_30d", 0) or 0)
        replied: int = int(row.get("messages_replied_30d", 0) or 0)
        dismissed: int = int(row.get("notifications_dismissed_30d", 0) or 0)
        reported: int = int(row.get("messages_reported_30d", 0) or 0)

        return {
            "user_id": user_id,
            "found": True,
            "do_not_disturb_window": dnd,
            "quiet_hours_start": quiet_start,
            "quiet_hours_end": quiet_end,
            "messages_opened_30d": opened,
            "messages_replied_30d": replied,
            "notifications_dismissed_30d": dismissed,
            "messages_reported_30d": reported,
            "open_rate_30d": self._safe_ratio(opened, opened + dismissed),
            "reply_rate_30d": self._safe_ratio(replied, opened),
            "report_rate_30d": self._safe_ratio(reported, opened),
        }

    def get_group_preferences(self, user_id: str) -> dict[str, Any]:
        """Return the user's per-group membership and engagement data.

        Parameters
        ----------
        user_id:
            Target user identifier.

        Returns
        -------
        dict
            Keys:

            * ``user_id`` – the requested identifier.
            * ``total_groups`` – number of groups the user belongs to.
            * ``muted_groups`` – list of group IDs the user has muted.
            * ``muted_count`` – number of muted groups.
            * ``groups`` – list of per-group dicts containing:
              ``group_id``, ``role``, ``joined_at``, ``messages_sent_30d``,
              ``messages_read_30d``, ``replies_sent_30d``,
              ``notifications_dismissed_30d``, ``group_muted_by_user``,
              ``read_rate``, ``reply_rate``.
            * ``overall_read_rate`` – aggregate read / sent ratio across
              all groups.
            * ``overall_reply_rate`` – aggregate reply / read ratio across
              all groups.
        """
        rows = self._group_members[self._group_members["user_id"] == user_id].copy()

        if rows.empty:
            return {
                "user_id": user_id,
                "total_groups": 0,
                "muted_groups": [],
                "muted_count": 0,
                "groups": [],
                "overall_read_rate": 0.0,
                "overall_reply_rate": 0.0,
            }

        groups: list[dict[str, Any]] = []
        for _, r in rows.iterrows():
            sent: int = int(r.get("messages_sent_30d", 0) or 0)
            read: int = int(r.get("messages_read_30d", 0) or 0)
            replies: int = int(r.get("replies_sent_30d", 0) or 0)
            groups.append(
                {
                    "group_id": r["group_id"],
                    "role": r.get("role", "member"),
                    "joined_at": r.get("joined_at"),
                    "messages_sent_30d": sent,
                    "messages_read_30d": read,
                    "replies_sent_30d": replies,
                    "notifications_dismissed_30d": int(
                        r.get("notifications_dismissed_30d", 0) or 0
                    ),
                    "group_muted_by_user": bool(int(r.get("group_muted_by_user", 0) or 0)),
                    "read_rate": self._safe_ratio(read, sent) if sent > 0 else None,
                    "reply_rate": self._safe_ratio(replies, read) if read > 0 else None,
                }
            )

        muted = [g["group_id"] for g in groups if g["group_muted_by_user"]]
        total_sent = sum(g["messages_sent_30d"] for g in groups)
        total_read = sum(g["messages_read_30d"] for g in groups)
        total_replies = sum(g["replies_sent_30d"] for g in groups)

        return {
            "user_id": user_id,
            "total_groups": len(groups),
            "muted_groups": muted,
            "muted_count": len(muted),
            "groups": groups,
            "overall_read_rate": self._safe_ratio(total_read, total_sent),
            "overall_reply_rate": self._safe_ratio(total_replies, total_read),
        }

    def get_business_preferences(self, user_id: str) -> dict[str, Any]:
        """Return the user's per-business interaction history and consent.

        Parameters
        ----------
        user_id:
            Target user identifier.

        Returns
        -------
        dict
            Keys:

            * ``user_id`` – the requested identifier.
            * ``total_businesses`` – number of businesses interacted with.
            * ``opted_in_businesses`` – list of business IDs where
              ``allows_promotions = 1``.
            * ``opted_out_businesses`` – list of business IDs where
              promotions were explicitly opted out.
            * ``businesses`` – list of per-business dicts containing:
              ``business_id``, ``why_user_knows_account``,
              ``last_activity_at``, ``allows_promotions``,
              ``promotions_opted_out_at``, ``activity_count_180d``,
              ``messages_opened_30d``, ``messages_dismissed_30d``,
              ``messages_replied_30d``, ``last_reply_at``,
              ``open_rate``, ``dismiss_rate``.
        """
        rows = self._user_business[
            self._user_business["user_id"] == user_id
        ].copy()

        if rows.empty:
            return {
                "user_id": user_id,
                "total_businesses": 0,
                "opted_in_businesses": [],
                "opted_out_businesses": [],
                "businesses": [],
            }

        businesses: list[dict[str, Any]] = []
        for _, r in rows.iterrows():
            opened: int = int(r.get("messages_opened_30d", 0) or 0)
            dismissed: int = int(r.get("messages_dismissed_30d", 0) or 0)
            total_msgs = opened + dismissed
            businesses.append(
                {
                    "business_id": r["business_id"],
                    "why_user_knows_account": r.get("why_user_knows_account"),
                    "last_activity_at": r.get("last_activity_at"),
                    "allows_promotions": bool(int(r.get("allows_promotions", 0) or 0)),
                    "promotions_opted_out_at": r.get("promotions_opted_out_at") or None,
                    "activity_count_180d": int(r.get("activity_count_180d", 0) or 0),
                    "messages_opened_30d": opened,
                    "messages_dismissed_30d": dismissed,
                    "messages_replied_30d": int(r.get("messages_replied_30d", 0) or 0),
                    "last_reply_at": r.get("last_reply_at") or None,
                    "open_rate": self._safe_ratio(opened, total_msgs),
                    "dismiss_rate": self._safe_ratio(dismissed, total_msgs),
                }
            )

        opted_in = [b["business_id"] for b in businesses if b["allows_promotions"]]
        opted_out = [
            b["business_id"]
            for b in businesses
            if b["promotions_opted_out_at"] is not None
        ]

        return {
            "user_id": user_id,
            "total_businesses": len(businesses),
            "opted_in_businesses": opted_in,
            "opted_out_businesses": opted_out,
            "businesses": businesses,
        }

    def get_notification_load(self, user_id: str) -> dict[str, Any]:
        """Return notification volume and fatigue metrics for the user.

        Fatigue score is computed as the dismiss rate from
        ``daily_notification_summary.csv`` scaled to [0, 1], where
        ``1.0`` means every notification was dismissed.

        Parameters
        ----------
        user_id:
            Target user identifier.

        Returns
        -------
        dict
            Keys:

            * ``user_id`` – the requested identifier.
            * ``days_on_record`` – number of days in the summary.
            * ``total_notifications_sent`` – cumulative notifications sent.
            * ``total_notifications_dismissed`` – cumulative dismissals.
            * ``avg_daily_notifications`` – mean per-day notification count.
            * ``avg_daily_dismissed`` – mean per-day dismissal count.
            * ``dismiss_rate`` – overall ratio of dismissed to sent.
            * ``fatigue_score`` – same as ``dismiss_rate`` (0–1 scale).
            * ``is_fatigued`` – ``True`` when ``fatigue_score >= 0.5``.
            * ``message_events_summary`` – sub-dict with aggregate event
              counts from ``message_events.csv`` for this user:
              ``total_events``, ``total_opened``, ``total_replied``,
              ``total_dismissed``, ``total_muted``, ``total_reported``,
              ``avg_reaction_time_minutes``.
        """
        # Daily summary slice
        daily = self._daily_summary[
            self._daily_summary["user_id"] == user_id
        ].copy()

        days = len(daily)
        if days == 0:
            total_sent = total_dismissed = 0
            avg_sent = avg_dismissed = dismiss_rate = 0.0
        else:
            total_sent = int(daily["notifications_sent"].fillna(0).sum())
            total_dismissed = int(daily["notifications_dismissed"].fillna(0).sum())
            avg_sent = round(daily["notifications_sent"].fillna(0).mean(), 4)
            avg_dismissed = round(daily["notifications_dismissed"].fillna(0).mean(), 4)
            dismiss_rate = self._safe_ratio(total_dismissed, total_sent)

        fatigue_score = dismiss_rate
        is_fatigued = fatigue_score >= 0.5

        # Message events slice
        events = self._message_events[
            self._message_events["user_id"] == user_id
        ].copy()

        if events.empty:
            events_summary: dict[str, Any] = {
                "total_events": 0,
                "total_opened": 0,
                "total_replied": 0,
                "total_dismissed": 0,
                "total_muted": 0,
                "total_reported": 0,
                "avg_reaction_time_minutes": None,
            }
        else:
            events_summary = {
                "total_events": len(events),
                "total_opened": int(events["message_opened"].fillna(0).sum()),
                "total_replied": int(events["message_replied"].fillna(0).sum()),
                "total_dismissed": int(events["notification_dismissed"].fillna(0).sum()),
                "total_muted": int(events["muted_after_message"].fillna(0).sum()),
                "total_reported": int(events["message_reported"].fillna(0).sum()),
                "avg_reaction_time_minutes": round(
                    events["reaction_time_minutes"].fillna(0).mean(), 4
                ),
            }

        return {
            "user_id": user_id,
            "days_on_record": days,
            "total_notifications_sent": total_sent,
            "total_notifications_dismissed": total_dismissed,
            "avg_daily_notifications": avg_sent,
            "avg_daily_dismissed": avg_dismissed,
            "dismiss_rate": dismiss_rate,
            "fatigue_score": fatigue_score,
            "is_fatigued": is_fatigued,
            "message_events_summary": events_summary,
        }

    def build_context(self, user_id: str) -> dict[str, Any]:
        """Assemble a complete user context dictionary for the AI engine.

        Combines the outputs of all four profile methods into a single
        flat-structured dict.  The ``user_id`` key appears at the top
        level; each subsection is nested under its own key.

        Parameters
        ----------
        user_id:
            Target user identifier.

        Returns
        -------
        dict
            Keys:

            * ``user_id``
            * ``profile`` – output of :meth:`get_user_profile`.
            * ``group_preferences`` – output of :meth:`get_group_preferences`.
            * ``business_preferences`` – output of :meth:`get_business_preferences`.
            * ``notification_load`` – output of :meth:`get_notification_load`.
        """
        return {
            "user_id": user_id,
            "profile": self.get_user_profile(user_id),
            "group_preferences": self.get_group_preferences(user_id),
            "business_preferences": self.get_business_preferences(user_id),
            "notification_load": self.get_notification_load(user_id),
        }
