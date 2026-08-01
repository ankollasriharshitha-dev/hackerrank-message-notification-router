"""
loader.py
---------
DataLoader for the Message Notification Router project.

Automatically locates the project's ``dataset/`` folder and exposes a
typed, reusable interface for loading every CSV dataset with pandas.
"""

from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _dataset_dir() -> Path:
    """Resolve the ``dataset/`` directory relative to this file.

    Layout assumed::

        <project_root>/
            code/
                loader.py   ← this file
            dataset/
                *.csv

    Returns
    -------
    Path
        Absolute path to the ``dataset/`` directory.
    """
    return Path(__file__).parent.parent / "dataset"


# ---------------------------------------------------------------------------
# DataLoader
# ---------------------------------------------------------------------------

class DataLoader:
    """Centralised loader for all CSV datasets in the project.

    Parameters
    ----------
    dataset_dir:
        Explicit path to the dataset directory.  When *None* (default)
        the directory is resolved automatically relative to this file.
    """

    def __init__(self, dataset_dir: Path | None = None) -> None:
        self._dataset_dir: Path = (
            Path(dataset_dir) if dataset_dir is not None else _dataset_dir()
        )

    # ------------------------------------------------------------------
    # Core helper
    # ------------------------------------------------------------------

    def load_csv(self, filename: str) -> pd.DataFrame:
        """Load a CSV file from the dataset directory.

        Parameters
        ----------
        filename:
            Name of the CSV file, e.g. ``"messages.csv"``.

        Returns
        -------
        pd.DataFrame
            Parsed contents of the CSV file.

        Raises
        ------
        FileNotFoundError
            If *filename* does not exist inside the dataset directory.
        """
        path: Path = self._dataset_dir / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"Dataset file not found: '{path}'. "
                f"Expected it inside '{self._dataset_dir}'."
            )
        return pd.read_csv(path)

    # ------------------------------------------------------------------
    # Per-dataset methods
    # ------------------------------------------------------------------

    def load_messages(self) -> pd.DataFrame:
        """Load ``messages.csv``.

        Returns
        -------
        pd.DataFrame
            All rows from the messages dataset.
        """
        return self.load_csv("messages.csv")

    def load_users(self) -> pd.DataFrame:
        """Load ``users.csv``.

        Returns
        -------
        pd.DataFrame
            All rows from the users dataset.
        """
        return self.load_csv("users.csv")

    def load_groups(self) -> pd.DataFrame:
        """Load ``groups.csv``.

        Returns
        -------
        pd.DataFrame
            All rows from the groups dataset.
        """
        return self.load_csv("groups.csv")

    def load_group_members(self) -> pd.DataFrame:
        """Load ``group_members.csv``.

        Returns
        -------
        pd.DataFrame
            All rows from the group members dataset.
        """
        return self.load_csv("group_members.csv")

    def load_business_accounts(self) -> pd.DataFrame:
        """Load ``business_accounts.csv``.

        Returns
        -------
        pd.DataFrame
            All rows from the business accounts dataset.
        """
        return self.load_csv("business_accounts.csv")

    def load_user_business_history(self) -> pd.DataFrame:
        """Load ``user_business_history.csv``.

        Returns
        -------
        pd.DataFrame
            All rows from the user–business interaction history dataset.
        """
        return self.load_csv("user_business_history.csv")

    def load_message_history(self) -> pd.DataFrame:
        """Load ``message_history.csv``.

        Returns
        -------
        pd.DataFrame
            All rows from the message history dataset.
        """
        return self.load_csv("message_history.csv")

    def load_message_events(self) -> pd.DataFrame:
        """Load ``message_events.csv``.

        Returns
        -------
        pd.DataFrame
            All rows from the message events dataset.
        """
        return self.load_csv("message_events.csv")

    def load_images(self) -> pd.DataFrame:
        """Load ``images.csv``.

        Returns
        -------
        pd.DataFrame
            All rows from the images dataset.
        """
        return self.load_csv("images.csv")

    def load_voice_notes(self) -> pd.DataFrame:
        """Load ``voice_notes.csv``.

        Returns
        -------
        pd.DataFrame
            All rows from the voice notes dataset.
        """
        return self.load_csv("voice_notes.csv")

    def load_daily_notification_summary(self) -> pd.DataFrame:
        """Load ``daily_notification_summary.csv``.

        Returns
        -------
        pd.DataFrame
            All rows from the daily notification summary dataset.
        """
        return self.load_csv("daily_notification_summary.csv")
