# TraceLoop AWS deployment runbook

Status as of 2026-08-29: **dry-run only**. No AWS account is attached yet and the
AWS Compute Grant has not been received, so this follows the Free Tier path in
`us-east-1`. Nothing here claims a live cloud OpenCV deployment until the account
owner pushes the Graviton worker image and deploys the stack.

## 1. What is real today

- `src/worker_app.py` imports real OpenCV 5 (`cv2`) and runs `InspectionAgent`
  over synthetic fixture frames. This is the meaningful OpenCV component; it runs
  locally (`python -m worker_app --mode fault`) and inside `Dockerfile.graviton`.
- `template.yaml` is a SAM skeleton: encrypted S3 bucket with 14-day expiry,
  pay-per-request DynamoDB table, SQS queue, an API Gateway + Lambda ingester, and
  an SQS worker trigger.
- `src/aws_lambda/worker.py` is a thin parser. In the lightweight zip Lambda it
  cannot import `worker_app` and returns `engine=opencv5-graviton-pending`. This is
  a deliberate placeholder: the heavy OpenCV step runs from the arm64 image, not
  the zip.

Do not describe the zip Lambda as "running OpenCV on AWS". The honest boundary:
zip ingest = wired routing; Graviton worker image = the actual OpenCV execution.

## 2. Prerequisites

- AWS account with billing enabled (Free Tier is sufficient for the demo envelope).
- AWS CLI and AWS SAM CLI installed and signed in (`aws sso login`, or scoped keys).
- Docker Desktop with BuildKit (present) for local arm64 image builds.
- AWS ECR repository created in step 4 and the worker image pushed.
- Region pinned to `us-east-1`; SAM config uses that value.

## 3. Environment variables

    STACK_NAME=traceloop
    STAGE=dev
    REGION=us-east-1
    ACCOUNT_ID=<12-digit account id>
    IMAGE_TAG=latest
    REPOSITORY=traceloop-worker

## 4. Deploy sequence

    # 1. Build the arm64 Graviton worker locally (no AWS needed for this step).
    ./scripts/deploy.sh build-image

    # 2. Push to ECR (this authenticates Docker with the account).
    ACCOUNT_ID=123456789012 ./scripts/deploy.sh push-image

    # 3. Package + deploy the SAM stack (zip ingest + image worker).
    ./scripts/deploy.sh deploy

PowerShell equivalent: `.\scripts\deploy.ps1 -Command build-image`, then
`-Command push-image -AccountId 123456789012`, then `-Command deploy`.

## 5. IAM (least privilege)

Let SAM create the inline policies from `template.yaml` on first deploy. For a
manual/CI role, grant only:

- S3: `PutObject`/`GetObject` on the evidence bucket.
- DynamoDB: `PutItem`/`GetItem` on the trace table.
- SQS: `SendMessage`/`ReceiveMessage`/`DeleteMessage` on the queue.
- Logs: CloudWatch Logs write for the two functions.
- ECR: `BatchGetImage`/`GetDownloadUrlForLayer` from the worker repository.

No AdministratorAccess policy is required for the demo.

## 6. Verify

    ./scripts/deploy.sh verify

    # POST an example envelope once the API URL is printed in the stack outputs.
    curl.exe -X POST https://<api-id>.execute-api.us-east-1.amazonaws.com/Prod/evidence -H "content-type: application/json" -d "@work/repo/examples/observation.json"

    # Local OpenCV path sanity check (always available, no cloud needed).
    python -m worker_app --mode fault

Expected cloud path: ingest -> SQS -> arm64 worker. Once the image worker is
deployed, the worker result reports `engine=opencv5` (not
`opencv5-graviton-pending`). Until then the pending string is expected and honest.

## 7. Cost control (Free Tier)

- S3 and DynamoDB are the main metered services; the demo envelope is tiny.
- The 14-day S3 lifecycle deletes demo evidence automatically.
- Set a low-spend AWS Budgets alarm (e.g. 1 USD) before deploying.
- Tear down when not demoing: `./scripts/deploy.sh clean`.

## 8. Rollback / teardown

`./scripts/deploy.sh clean` runs `sam delete` (destructive). To revert a bad code
change, redeploy the previous image tag.

## 9. Human action checklist (must be done by the account owner)

1. Create or select an AWS account and sign in to the CLI.
2. Set `ACCOUNT_ID` and push the worker image.
3. Confirm the low-spend budget alarm.
4. Run `deploy` and paste the returned API URL into the demo.
