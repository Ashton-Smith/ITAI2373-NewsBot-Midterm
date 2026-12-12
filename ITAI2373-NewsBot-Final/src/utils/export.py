import json

def export_report(report, path):
    """Write analysis results to JSON."""
    with open(path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, default=str)
