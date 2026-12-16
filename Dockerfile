# AWS's official Lambda base image for Python. It includes the Lambda
# runtime and a local emulator for testing.
FROM public.ecr.aws/lambda/python:3.13

COPY requirements.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt

COPY model.joblib predict.py lambda_function.py ${LAMBDA_TASK_ROOT}/

# "file.function" that Lambda calls for each request
CMD ["lambda_function.handler"]
