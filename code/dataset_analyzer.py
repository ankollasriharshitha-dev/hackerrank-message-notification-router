from loader import DataLoader


DATASETS = [
    ("messages.csv",                  "load_messages"),
    ("users.csv",                     "load_users"),
    ("groups.csv",                    "load_groups"),
    ("group_members.csv",             "load_group_members"),
    ("business_accounts.csv",         "load_business_accounts"),
    ("user_business_history.csv",     "load_user_business_history"),
    ("message_history.csv",           "load_message_history"),
    ("message_events.csv",            "load_message_events"),
    ("images.csv",                    "load_images"),
    ("voice_notes.csv",               "load_voice_notes"),
    ("daily_notification_summary.csv","load_daily_notification_summary"),
]

DIVIDER = "-" * 40


def analyze_dataset(filename: str, method_name: str, loader: DataLoader) -> None:
    """Load and print a summary for a single CSV dataset.

    Parameters
    ----------
    filename:
        CSV filename (used only for display).
    method_name:
        Name of the DataLoader method to call.
    loader:
        Shared DataLoader instance.
    """
    print(DIVIDER)
    print(filename)
    print(DIVIDER)

    try:
        df = getattr(loader, method_name)()
    except Exception as e:
        print(f"Could not load file: {e}\n")
        return

    print(f"Rows            : {df.shape[0]}")
    print(f"Columns         : {df.shape[1]}")

    print("\nColumn names:")
    for col in df.columns:
        print(f"  {col}")

    print("\nData types:")
    for col, dtype in df.dtypes.items():
        print(f"  {col}: {dtype}")

    print("\nMissing values per column:")
    missing = df.isnull().sum()
    for col, count in missing.items():
        print(f"  {col}: {count}")

    print("\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))
    print()


def main() -> None:
    loader = DataLoader()
    for filename, method_name in DATASETS:
        analyze_dataset(filename, method_name, loader)


if __name__ == "__main__":
    main()
