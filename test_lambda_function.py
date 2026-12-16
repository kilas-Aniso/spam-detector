"""Tests for the Lambda handler, using events shaped like a function URL request."""
import base64
import json

from lambda_function import handler


def call(event):
    response = handler(event, None)
    return response["statusCode"], json.loads(response["body"])


def test_post_json_body():
    status, body = call({"body": json.dumps({"text": "WIN a FREE prize! Call 09061701461 now"})})
    assert status == 200
    assert body["label"] == "spam"


def test_post_base64_body():
    raw = json.dumps({"text": "See you at lunch tomorrow"}).encode()
    status, body = call({"body": base64.b64encode(raw).decode(), "isBase64Encoded": True})
    assert status == 200
    assert body["label"] == "ham"


def test_get_query_string():
    status, body = call({"queryStringParameters": {"text": "See you at lunch tomorrow"}})
    assert status == 200
    assert body["label"] == "ham"


def test_missing_text_is_400():
    status, body = call({})
    assert status == 400
    assert "error" in body


def test_invalid_json_is_400():
    status, body = call({"body": "not json"})
    assert status == 400
