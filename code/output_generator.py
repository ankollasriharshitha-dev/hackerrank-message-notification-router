"""
output_generator.py
-------------------
OutputGenerator for the Message Notification Router project.

Converts a list of routing prediction dictionaries into the final
``output.csv`` required by the HackerRank challenge.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


# Exact column order required by the challenge
_REQUIRED_COLUMNS: list[str] = [
    "message_id",
    "action",
    "message_type",
    "reason",
    "confidence",
    "evidence_message_ids",
]


class OutputGenerator:
    """Serialises routing predictions to the challenge output CSV.

    Example
    -------
    >>> gen = OutputGenerator()
    >>> gen.save_predictions(predictions, "dataset/output.csv")
    Output saved successfully!
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save_predictions(
        self,
        predictions: list[dict[str, Any]],
        output_path: str | Path,
    ) -> None:
        """Convert *predictions* to a CSV file at *output_path*.

        Parameters
        ----------
        predictions:
            List of routing decision dictionaries.  Each dict must
            contain the keys ``message_id``, ``action``,
            ``message_type``, ``reason``, ``confidence``, and
            ``evidence_message_ids``.
        output_path:
            Destination file path.  Parent directories are created
            automatically if they do not exist.

        Raises
        ------
        ValueError
            If any required column is missing from the predictions.
        """
        df = self._to_dataframe(predictions)
        self._validate_columns(df)
        df = self._format_evidence(df)
        df = df[_REQUIRED_COLUMNS]
        self._write_csv(df, Path(output_path))
        print("Output saved successfully!")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_dataframe(predictions: list[dict[str, Any]]) -> pd.DataFrame:
        """Convert the predictions list to a raw DataFrame.

        Parameters
        ----------
        predictions:
            List of prediction dicts.

        Returns
        -------
        pd.DataFrame
            Unvalidated DataFrame with one row per prediction.
        """
        return pd.DataFrame(predictions)

    @staticmethod
    def _validate_columns(df: pd.DataFrame) -> None:
        """Assert that every required column is present in *df*.

        Parameters
        ----------
        df:
            DataFrame to validate.

        Raises
        ------
        ValueError
            Lists all missing columns in a single message.
        """
        missing = [col for col in _REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(
                f"Predictions are missing required column(s): {missing}. "
                f"Expected columns: {_REQUIRED_COLUMNS}."
            )

    @staticmethod
    def _format_evidence(df: pd.DataFrame) -> pd.DataFrame:
        """Normalise the ``evidence_message_ids`` column.

        * A non-empty list is joined into a semicolon-separated string.
        * An empty list, ``None``, or any falsy value becomes ``"none"``.

        Parameters
        ----------
        df:
            DataFrame containing the raw ``evidence_message_ids`` column.

        Returns
        -------
        pd.DataFrame
            DataFrame with ``evidence_message_ids`` as plain strings.
        """
        def _serialise(value: Any) -> str:
            if isinstance(value, list):
                filtered = [str(v) for v in value if v is not None and str(v).strip()]
                return ";".join(filtered) if filtered else "none"
            if value is None or (isinstance(value, float) and pd.isna(value)):
                return "none"
            text = str(value).strip()
            return text if text else "none"

        df = df.copy()
        df["evidence_message_ids"] = df["evidence_message_ids"].apply(_serialise)
        return df

    @staticmethod
    def _write_csv(df: pd.DataFrame, path: Path) -> None:
        """Write *df* to *path* as a UTF-8 CSV without the row index.

        Parameters
        ----------
        df:
            Fully validated and formatted DataFrame.
        path:
            Destination file path.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, encoding="utf-8")
