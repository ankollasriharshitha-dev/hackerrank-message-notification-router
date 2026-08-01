"""
retriever.py
------------
MessageRetriever for the Message Notification Router project.

Loads historical messages and their user-event outcomes, then provides
methods to retrieve per-user history and to find historical messages that
are lexically similar to an incoming message text.
"""

import re

import pandas as pd

from loader import DataLoader


class MessageRetriever:
    """Retrieves and matches historical messages for routing decisions.

    On construction the class eagerly loads ``message_history.csv`` and
    ``message_events.csv`` via :class:`DataLoader` and merges them on
    ``message_id``.  All subsequent queries operate on the in-memory
    merged dataframe, so the files are read only once.

    Parameters
    ----------
    loader:
        A pre-configured :class:`DataLoader` instance.  When *None*
        (default) a new one is created with the default dataset directory.
    """

    def __init__(self, loader: DataLoader | None = None) -> None:
        self._loader = loader if loader is not None else DataLoader()
        self._history: pd.DataFrame = self._build_history()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_history(self) -> pd.DataFrame:
        """Load and merge message history with message events.

        Returns
        -------
        pd.DataFrame
            Merged dataframe keyed on ``message_id``.  Rows in
            ``message_history`` that have no matching event record are
            retained (left join) with NaN values for event columns.
        """
        history = self._loader.load_message_history()
        events = self._loader.load_message_events()

        # Normalise the join key to avoid silent mismatches on whitespace.
        history["message_id"] = history["message_id"].astype(str).str.strip()
        events["message_id"] = events["message_id"].astype(str).str.strip()

        # Left-join so that history rows without an event record are kept.
        merged = history.merge(
            events,
            on="message_id",
            how="left",
            suffixes=("", "_event"),
        )

        # Resolve the user_id column: prefer the one from history.
        # After the merge a second user_id_event column may appear if
        # both sides carried a user_id; drop it to keep the frame clean.
        if "user_id_event" in merged.columns:
            merged.drop(columns=["user_id_event"], inplace=True)

        # Ensure message_text is always a string so string operations
        # never raise on NaN values.
        merged["message_text"] = (
            merged["message_text"].fillna("").astype(str)
        )

        return merged.reset_index(drop=True)

    @staticmethod
    def _tokenise(text: str) -> set[str]:
        """Return the set of lowercase word tokens from *text*.

        Parameters
        ----------
        text:
            Raw input string.

        Returns
        -------
        set[str]
            Unique lowercase word tokens; empty set for blank input.
        """
        return set(re.findall(r"[a-z0-9]+", text.lower()))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_history(self) -> pd.DataFrame:
        """Return the full merged historical dataframe.

        Returns
        -------
        pd.DataFrame
            All historical messages joined with their event records.
        """
        return self._history.copy()

    def get_user_history(self, user_id: str) -> pd.DataFrame:
        """Return historical messages for a specific user.

        Parameters
        ----------
        user_id:
            The user identifier to filter on (e.g. ``"u_001"``).

        Returns
        -------
        pd.DataFrame
            Subset of the history dataframe for *user_id*.  Empty if the
            user has no historical messages.
        """
        mask = self._history["user_id"].astype(str) == str(user_id).strip()
        return self._history.loc[mask].copy().reset_index(drop=True)

    def find_similar_messages(
        self,
        user_id: str,
        incoming_text: str,
        top_k: int = 5,
    ) -> pd.DataFrame:
        """Find historical messages similar to *incoming_text* for a user.

        Similarity is measured by token-overlap: the number of lowercase
        word tokens shared between *incoming_text* and each historical
        ``message_text``.  Only messages belonging to *user_id* are
        considered.  Results are returned in descending order of overlap
        score; rows with zero overlap are excluded.

        Parameters
        ----------
        user_id:
            The recipient user to scope the search to.
        incoming_text:
            The text of the new incoming message.
        top_k:
            Maximum number of results to return.  Defaults to ``5``.

        Returns
        -------
        pd.DataFrame
            Up to *top_k* historical rows ranked by similarity, with an
            additional ``similarity_score`` column (int) reflecting the
            number of shared tokens.  Returns an empty dataframe if
            *incoming_text* is blank or no matches are found.
        """
        incoming_text = incoming_text.strip() if isinstance(incoming_text, str) else ""
        if not incoming_text:
            return pd.DataFrame()

        user_df = self.get_user_history(user_id)
        if user_df.empty:
            return pd.DataFrame()

        incoming_tokens = self._tokenise(incoming_text)

        scores: list[int] = [
            len(incoming_tokens & self._tokenise(text))
            for text in user_df["message_text"]
        ]

        user_df = user_df.copy()
        user_df["similarity_score"] = scores

        result = (
            user_df[user_df["similarity_score"] > 0]
            .sort_values("similarity_score", ascending=False)
            .head(top_k)
            .reset_index(drop=True)
        )

        return result
