"""Step 4: AWS Lambda entry point.

Called through a Lambda function URL. Accepts either:
  POST with JSON body  {"text": "your message"}
  GET  with query      ?text=your+message
Returns JSON: {"label": "spam" | "ham", "spam_probability": 0.0-1.0}
"""
import base64
import json

from predict import predict  # loads the model once, at cold start


def _response(status, body):
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body),
    }


def handler(event, context):
    try:
        text = (event.get("queryStringParameters") or {}).get("text")

        if text is None and event.get("body"):
            raw = event["body"]
            if event.get("isBase64Encoded"):
                raw = base64.b64decode(raw).decode("utf-8")
            text = json.loads(raw).get("text")
    except (ValueError, AttributeError):
        return _response(400, {"error": 'body must be JSON like {"text": "..."}'})

    try:
        return _response(200, predict(text))
    except ValueError as e:
        return _response(400, {"error": str(e)})
