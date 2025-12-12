import pandas as pd

# --- Load CSV files ---
test_csv = "test.csv"
submission_csv = "submission.csv"

test_df = pd.read_csv(test_csv)
submission_df = pd.read_csv(submission_csv)

# --- Extract sample_ids ---
test_ids = set(test_df["sample_id"])
submission_ids = set(submission_df["sample_id"])

# --- Find missing and extra IDs ---
missing_in_submission = test_ids - submission_ids
extra_in_submission = submission_ids - test_ids

# --- Report ---
print(f"Total sample_ids in test.csv: {len(test_ids)}")
print(f"Total sample_ids in submission.csv: {len(submission_ids)}")
print(f"Missing in submission.csv: {len(missing_in_submission)}")
print(f"Extra in submission.csv: {len(extra_in_submission)}")

if missing_in_submission:
    print("\nList of missing sample_ids:")
    for sid in sorted(missing_in_submission):
        print(sid)
else:
    print("\nAll test sample_ids are present in submission.csv ✅")
