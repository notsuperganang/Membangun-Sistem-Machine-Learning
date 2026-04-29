import json
import sys
import requests


def main():
    url = "http://localhost:8080/invocations"
    # MLflow pyfunc expects either dataframe_split or dataframe_records when the model has named columns
    payload = {
        "dataframe_split": {
            "columns": [
                "Age",
                "Sex",
                "RestingBP",
                "Cholesterol",
                "FastingBS",
                "MaxHR",
                "ExerciseAngina",
                "Oldpeak",
                "ST_Slope",
                "ChestPainType_ASY",
                "ChestPainType_ATA",
                "ChestPainType_NAP",
                "ChestPainType_TA",
                "RestingECG_LVH",
                "RestingECG_Normal",
                "RestingECG_ST",
            ],
            "data": [
                [0.5, 1, 0.4, -0.3, 1, -0.2, 1, 0.4, 1, 0, 1, 0, 0, 0, 0, 1]
            ],
        }
    }
    if len(sys.argv) > 1:
        url = sys.argv[1]
    print(f"POST {url}")
    r = requests.post(
        url,
        headers={"Content-Type": "application/json"},
        data=json.dumps(payload),
        timeout=10,
    )
    print(r.status_code, r.text)


if __name__ == "__main__":
    main()
