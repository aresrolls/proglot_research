import requests
import json


BASE_URL = "http://localhost:1235"

def main():
    # Query parameter expected by run_diet_workflow(user_id: str, user_details: DietRequest)
    params = {
        "user_id": "test-user-123"
    }

    # Body must match proglot_backend.app.ai.schemas.DietRequest
    # Replace this with the real fields of DietRequest from your backend.
    payload = {
        "items": [
            {
            "items": [
                {
                "items": [
                    "string"
                ],
                "date": "string"
                }
            ],
            "date": "string"
            }
        ],
        "diet": "keto",
        "allergies": "mustard seed",
        "goal": "weight loss",
        "weight": 80,
        "age": 25,
        "sex": "male"
        }

    resp = requests.post(f"{BASE_URL}/main", params=params, json=payload)
    print("Status:", resp.status_code)

    try:
        data = resp.json()
        print(json.dumps(data, indent=2, ensure_ascii=False))
    except Exception:
        print("Raw response:")
        print(resp.text)

if __name__ == "__main__":
    main()
