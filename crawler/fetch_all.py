import subprocess
import sys

files = [
    "crawler/fetch_academic_calendar.py",
    "crawler/fetch_health_insurance.py",
    "crawler/fetch_international_students.py",
    "crawler/fetch_parking.py",
    "crawler/fetch_tuition.py"
]

# Run each crawler in order and stop if one fails.
for file in files:
    print(f"\nRunning {file}...")
    subprocess.run([sys.executable, file], check=True)

print("\nAll crawlers finished!")