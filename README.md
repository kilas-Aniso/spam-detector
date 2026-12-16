# SMS Spam Detector: scikit-learn on AWS Lambda

A small machine-learning service that classifies text messages as **spam** or **ham** (not spam).
It's trained with scikit-learn, packaged as a Docker container, and deployed to **AWS Lambda** with a public **function URL**.

**Live demo:** https://whedrlntae3ijmrjq6x3eeoapm0whwlh.lambda-url.us-east-1.on.aws/

```bash
curl -X POST https://whedrlntae3ijmrjq6x3eeoapm0whwlh.lambda-url.us-east-1.on.aws/ \
  -H 'content-type: application/json' \
  -d '{"text": "WINNER! Claim your FREE prize now, call 09061701461"}'
# {"label": "spam", "spam_probability": 0.915}
```

Or in a browser: [`?text=Can you pick up milk on the way home?`](https://whedrlntae3ijmrjq6x3eeoapm0whwlh.lambda-url.us-east-1.on.aws/?text=Can+you+pick+up+milk+on+the+way+home%3F)

> The first request after a quiet period takes ~10 s (Lambda cold start: container starts and the model loads). After that, responses take ~0.15 s.

## Architecture

```
            HTTPS (GET ?text=... or POST {"text": ...})
client ───────────────────────────────────────────────▶ Lambda function URL
                                                              │
                                                              ▼
                                          AWS Lambda (container image, 1024 MB)
                                          lambda_function.handler
                                                  │
                                                  ▼
                                          predict.py ── model.joblib
                                          (TF-IDF + Naive Bayes, loaded once per cold start)

Image stored in Amazon ECR · logs in CloudWatch · region us-east-1
```

## Model

| | |
|---|---|
| Dataset | [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection): 5,574 labelled SMS messages (86.6% ham, 13.4% spam) |
| Features | TF-IDF word weights |
| Classifier | Multinomial Naive Bayes |
| Split | 80% train / 20% test, stratified (`random_state=42`) |

Results on the 1,115-message test set:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| spam | **1.000** | **0.718** | 0.836 |
| ham | 0.958 | 1.000 | 0.979 |

Accuracy: 0.962. Confusion matrix: 966 ham all correct; 107 of 149 spam caught, 42 missed, **0 false alarms**.

**Trade-off:** the model is conservative. It never flagged a real message as spam (perfect precision), but it misses about 28% of spam (recall 0.72). Because the classes are imbalanced, accuracy alone is misleading: a model that always answers "ham" would score 86.6% accuracy while catching no spam. That's why precision and recall are the headline metrics.

## Project structure

| File | Purpose |
|---|---|
| `explore.py` | Loads the dataset and prints a summary (class balance, lengths, examples) |
| `train.py` | Trains the model, prints precision/recall, saves `model.joblib` |
| `predict.py` | `predict(text)` → `{"label", "spam_probability"}`; validates input |
| `lambda_function.py` | Lambda handler: parses function URL events (GET, POST, base64 bodies), returns JSON with 200/400 |
| `test_predict.py`, `test_lambda_function.py` | 13 pytest tests |
| `Dockerfile` | Builds on the AWS Lambda Python 3.13 base image |
| `requirements.txt` | Pinned runtime versions (must match the versions used for training) |

## Run locally

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt

# Download the dataset
mkdir -p data && curl -sSL -o data/sms.zip \
  https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip
unzip -o data/sms.zip -d data

.venv/bin/python explore.py     # look at the data
.venv/bin/python train.py       # train, evaluate, save model.joblib
.venv/bin/pytest -v             # run the tests
.venv/bin/python predict.py "You won a free cruise! Call now"
```

## Test the container locally

The AWS base image includes the Lambda Runtime Interface Emulator:

```bash
docker build --provenance=false -t spam-detector .
docker run --rm -p 9000:8080 spam-detector
# in another terminal:
curl -s http://localhost:9000/2015-03-31/functions/function/invocations \
  -d '{"body": "{\"text\": \"Free prize! Call now\"}"}'
```

## Deploy to AWS

Replace `<ACCOUNT_ID>` with your AWS account ID.

```bash
REGION=us-east-1
REG=<ACCOUNT_ID>.dkr.ecr.$REGION.amazonaws.com

# 1. Push the image to ECR
aws ecr create-repository --region $REGION --repository-name spam-detector
aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin $REG
docker tag spam-detector:latest $REG/spam-detector:latest
docker push $REG/spam-detector:latest

# 2. IAM role that only allows writing logs
aws iam create-role --role-name spam-detector-lambda-role --assume-role-policy-document \
  '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
aws iam attach-role-policy --role-name spam-detector-lambda-role \
  --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole

# 3. Lambda function from the image
aws lambda create-function --region $REGION --function-name spam-detector \
  --package-type Image --code ImageUri=$REG/spam-detector:latest \
  --role arn:aws:iam::<ACCOUNT_ID>:role/spam-detector-lambda-role \
  --memory-size 1024 --timeout 30

# 4. Public function URL
aws lambda create-function-url-config --region $REGION --function-name spam-detector --auth-type NONE
aws lambda add-permission --region $REGION --function-name spam-detector --statement-id public-url \
  --action lambda:InvokeFunctionUrl --principal '*' --function-url-auth-type NONE
aws lambda add-permission --region $REGION --function-name spam-detector --statement-id public-url-invoke \
  --action lambda:InvokeFunction --principal '*' --invoked-via-function-url
```

To ship a new model: retrain, rebuild, push, then
`aws lambda update-function-code --function-name spam-detector --image-uri $REG/spam-detector:latest`.

### Lessons learned
- **Pin library versions.** A model saved with one scikit-learn version may not load in another, so the container installs exactly the versions used for training.
- **Load the model once, at import time.** Lambda reuses warm containers, so only the cold start pays the loading cost.
- **Build with `--provenance=false`.** Recent Docker versions add attestation manifests by default, which Lambda can reject.

## Possible improvements
- Raise spam recall: tune Naive Bayes `alpha`, try Logistic Regression, or lower the decision threshold.
- Add a CI workflow (GitHub Actions) to run the tests on every push.
- Define the infrastructure as code (AWS SAM, CDK or Terraform).
